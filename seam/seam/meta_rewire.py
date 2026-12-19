"""Learning which meta features a token switches on (docs/ARCHITECTURE.md
section 10; the training recipe uses it with --meta-tenure).

The embedding's membership table (token v -> up to R meta features with
positive learned values, seam/embedding.py::build_learned_tables) is an
edge table like the gate, but the usual rewiring evidence does not exist
for it: a meta the token does not have is absent from the layer-0 stream,
and an absent feature has no gradient. What does exist is the gradient at
the places the meta's OWN connections lead to. r_t = dLoss / d(readout
input at t) ([d_u], dense, at every position) is the main one.

EVIDENCE, per (token v, meta a), summed over the occurrences of v
(cfg.meta_src names the sources; the default is "acs"):
  a  <r_t, s_a>, s_a the +-1 readout code of meta a: what switching a on
     at t would do to the loss through a's own code.
  c  window co-activity (exact, no model). Where the attention copy
     (a, h) is among layer 0's positional proposals at t', it has a real
     gradient delta = dLoss / du_t'(a, h); u is a plain sum over the
     window, so every token w at t' - s gets W_pos[h, s] * delta for a.
  s  gradient alignment with the members: the cosine between the token's
     centred sum of r_t and the summed vectors of the tokens that have
     the meta (each scaled by 1/sqrt(count + 1)). Not a gradient of the
     membership itself: it asks whether the token and the members want
     the readout input moved the same way, which is what sharing a
     feature does.
  b  (built, NOT used) the next S positions through layer 0's positional
     heads and the head copies' codes:
     sum_h sum_s W_pos[h, s] <r_{t+s}, s_(a,h)>.
  t  (built, NOT used) the cosine of s on the per-token sum of
     W_U[x_{t+1}] instead of r_t.
  q  (experimental, not the recipe) source s on the gradients of the NEXT
     meta_q_win positions: Q[v] = sum_{t: x_t = v} sum_{s=1..W} r_{t+s},
     the cosine of its centred value with the members' sum. Source s
     groups tokens by what should follow them; q groups tokens by what
     later predictions still want when the token is in their recent
     context, which is what a feature copied forward by attention can
     serve. It is path b without the head copies' readout codes.
a, b, c are [V, M] tables (a and b are projected on the codes per
position: GEMMs in bf16; the readout input's gradient is fp32 and a true
fp32 GEMM cost 5% of the step). s and t keep a [V, d_u] sum per token.

SCORES (MetaRewire._combine). Every source is centred (what every token
would get is a bias, not a membership) and standardized WITHIN the
token's row over the M metas: almost every meta is unrelated to a given
token, so the row is the null distribution (median, 16-84% half-width).
The largest of 2048 unrelated scores is ~3.5 whatever the token's count.
a, b, c are first added with scales kappa fitted by non-negative least
squares to the TRUE gradient of the members' values; s (and t) are
standardized alone; the z are averaged with weight 1/sqrt(n).

THE CHECK (every cfg.meta_every steps from meta_start, between steps):
  * per token the best non-member is ADMITTED at a score >= meta_z0: into
    a free slot, or (row full, score >= meta_zswap) in place of the
    member whose true gradient most wants it gone. meta_admit per token,
    meta_cap new members per meta, meta_size_cap members per meta; a
    per-token coin thins admissions along the swap anneal (half cosine to
    0 at meta_end of the FULL schedule, like the other tables);
  * RETENTION is on the true gradient: a member is removed when its
    accumulated gradient, relative to the token's other memberships, says
    "smaller" at z >= meta_zdrop (sum over steps / root of the sum of
    squares; the stream is RMS-normalized, so a token's gradients only
    order its entries: the row mean takes out "all metas against the own
    feature"), or when its value reached 0 (values are clamped at 0). The
    values themselves move too slowly to carry retention in a short run
    (lr 1.4e-3 against ~0.4);
  * a new member enters at meta_e0 x the token's own value and is
    protected for meta_grace steps; the token's evidence restarts, so its
    next admission is scored after the model has adapted to this one.
So the estimate only decides what to TRY.
The above is the SIGNIFICANCE RULE (cfg.meta_keep = 0).

THE SWAP TEST ON MEMBERSHIPS (cfg.meta_tenure with meta_keep = 16 and
embed_meta_k = 18, the recipe: the second-order swap test of the other
tables applied to memberships; docs/ARCHITECTURE.md 10.4). Per
membership G = the sum of
its value's per-occurrence gradients (W x gtrue) and F = the sum of
their squares (gocc2, a backward hook on the gathered values in
model.embed; the swap test's ev / ev2), both decayed by meta_decay per
check. A member is ON TRIAL (the swap test's shadow) or TENURED (its
live edge; self.ten):
  * a nominee (score >= meta_z0) enters a free slot on trial at meta_e0,
    or, in a full row, the slot of the weakest trial member past its
    grace with zg = -G / sqrt(F) < 1; never a tenured member's slot;
  * a trial member past its grace with zg >= meta_t0 is a candidate; the
    row's best one by gain = (|G| v + |G| d - F d^2 / 2) / n (d = w* - v
    >= 0, w* = clamp(v - G / F, 0, max(v, row mean))) is PROMOTED if the
    row has < meta_keep tenured members or its gain exceeds the smallest
    tenured saliency v^2 F / 2n, which then leaves; it is installed at
    w* (moments and sums restart);
  * a trial member with zg <= -meta_t0 is removed (not with
    cfg.meta_remove off); any member at value 0 is removed.
cfg.meta_keep > 0 WITHOUT meta_tenure is the WORTH RULE:
no trial status; rows over meta_keep ripe members lose their lowest
worth() (below).

Every rank must hold the same tables (rank identity, bench/rank_check.py): the evidence is
summed across ranks (all_reduce), rank 0 decides and broadcasts the new
supports and values (MasterAdamW.poke writes the fp32 master too and
zeroes the changed slots' moments); no rank-local float feeds a decision.
The evidence tables go into the checkpoint (state() / load_state()).

MEASURED (8 layers, 2 GPUs, 5e8 tokens):
  * the estimator's own test (cfg.meta_hide: every token's strongest
    GPT-2-fitted membership removed, nothing rewired; rank of the hidden
    one among ~2032 non-members, chance top-16 = 0.008), at step 304:
    a 0.119, s 0.097 (0.127 at step 150: the residual fades), t 0.127, c
    0.035, b 0.020, all combined 0.193 (top-64 0.324);
  * the kappa fit explains ~0.2-0.3 of the members' true gradient after
    step 100 (0.7 in the first 30 steps), nearly all of it source a.
  * loss (val; floor = this layout with no memberships, flat-fixed =
    memberships fitted to GPT-2 and never changed):
    24 layers, 4 GPUs, step 900: floor 4.0549, learned 3.9785,
    flat-fixed 3.9167, the recipe 3.9074; at 1e9 learned 3.7946,
    flat-fixed 3.7287; 2673 vs 2625 ms/step.
    8 layers, 2 GPUs: step 900 floor 4.1576 / learned 4.0846 /
    flat-fixed 4.0115; at 2e9 3.8262 / 3.7698 / 3.7328 (the learned run
    closes 50% of the floor -> flat-fixed distance at step 900, 60% at
    2e9); seed 1339 at 5e8: floor 4.1663, learned 4.1041.
    Variants of sources, thresholds and caps end within 0.03 of each
    other at 8 layers (inside the seed spread): not ranked.
  * the fit's R^2 drops to ~0 for 5-8 checks after an odd batch (steps
    336-368 of every run): a few rows with a huge true gradient dominate
    the weighted R^2. The scales barely move and the row-wise scores do
    not depend on it; it is not a rewiring fault.

MEASURED, ROUND 2 (same seed, rerun noise 0.003 at
8 layers / 0.002 at 24, so 0.005 is a real difference on one seed):
  * estimator test at step 304 with q: q alone 0.367 top-16 (top-1
    0.159; 0.60 for tokens seen >= 1000x, 0.24 for < 100x), all sources
    0.356, everything without q 0.170.
  * 8 layers, 5e8: floor 4.1320, flat-fixed 3.9981, acs (the
    significance rule) 4.0661, + q window 32 4.0583, + q window 128
    4.0530, + the gradual rule (meta_zswap_out 2, meta_fade 0.5) 4.0548, acq
    4.0619, q ALONE 4.0842 (it knows who is alike, not what the meta
    predicts now).
  * a finished run's table held fixed from step 0 ends where the run
    that learned it ended (acs 4.0729 vs 4.0661; q128 4.0548 vs 4.0530):
    arrival time and churn cost nothing; class quality is the gap.
  * the gradual rule alone: same loss (4.0684 vs 4.0661; 24 layers
    3.7768 vs 3.7777) with 2% of the hard removals of large values.
    Checks that removed members of a token holding 3.95% of all
    positions left no mark on the loss.
  * longer evidence memory (meta_decay 0.97 + meta_restart off, with
    q): 4.0488 / 4.0484 (each alone is at the noise); with q
    window 256: 4.0467. Not run at 24 layers.
  * 24 layers, 1e9: acs 3.7777 (rerun of the 3.7946 run, which met a
    gradient-spike event at step 1850), with q 3.7863 and 3.7777 (same
    seed): ahead of acs by 0.004-0.010 until an event (step 1759 /
    1307; gnorm ~1e3 in wq_g / gadj of layers 0-5), and a creeping
    blocks.0.gamma_mlp gradient (gnorm 0.5-2.7 late against 0.2-0.4).
    3 of 3 runs with q met an event (the third with a per-tensor clip at 4,
    which cost 0.011 and prevented nothing); 1 of 3 without. NOT
    UNDERSTOOD; the significance rule stays the option's default.
  * THE SUDDEN LOSS RISES ARE GRADIENT-SPIKE EVENTS, not membership
    changes: one occurred with memberships fixed; reruns pass the same
    steps; see train.py --spike-report.

MEASURED, ROUND 3:
  * THE DELETION CHECK (train.py --meta-ablate-at; 8 layers, step 400,
    groups of 4000 members, val loss on 16 fixed batches, null 2.5e-6):
    worth() deciles are monotone in the measured cost and the right
    size (ratio ~1 for deciles 6-8, top decile under-predicted 2.4x);
    the 4000 lowest-worth members cost -0.0001..-0.0002 (free), the
    significance rule's first removals +0.0002..+0.0005, random +0.002..
    +0.003. meta_curv stays 1. FRESH members (step 600): predicted
    +0.00025, measured -0.00009; the value sits in members > 256 steps
    old.
  * 24 layers, 1e9, seed 1338, no source q: TENURE 3.7752, no
    gradient-spike event (gnorm 0.13-0.32 after step 300), against the
    significance rule's 3.7777 / 3.7768 and flat-fixed 3.7287 / 3.7289;
    2.67 s/step. End: 802k members, 163k tenured. To step 1312:
    promoted 122,007, removed at -t0 419,004, weak trials replaced by a
    nominee 512,272, tenured-for-trial swaps 86 (rows rarely reach 16
    tenured within 1e9). 8 layers 5e8: 4.0721 (significance rule 4.0661
    / 4.0624), with one single-step gnorm 1.6e3 at step 230.
  * the worth rule ties the significance rule: 8L 4.0652
    (4.0661); with q 4.0497 / 4.0487 (q with longer memory 4.0488).
  * source q at 24 layers with the worth rule (two runs): events
    at 973, 1339 and 1283; with the earlier ones 5 of 5 q runs at 24
    layers. Source q is ABANDONED (too finicky to risk at scale).

NEGATIVE RESULTS, ROUND 3:
  * tenure WITHOUT evidence removals (cfg.meta_remove off; the member
    is left to the optimizer / a nominee): 24L
    seed 1338 3.7834 with an event at step 1829 (gamma_mlp, gnorm 2.96;
    3.7839 at 1900 against 3.7759), seed 1339 single-step gnorm 2.7e3
    at step 386 (blocks.0.wq_g, embed_values) and 2.4e3 at 1272 (gadj /
    wq_g of layers 0-3) followed by a stall (3.9132 -> 3.9110 over
    1200-1300) and a gamma_mlp gradient of 0.8 median from 1500.
    Removal on evidence stays on.
  * tenure that evicts EVERY weak trial member at once (first version):
    the table starves (24L: ~18.8k evicted and ~18.9k admitted per
    check, 108k members against ~250k; val at step 300 = the floor).
  * a zeroth-order trial (train.py --meta-whatif-at on fixed GPT-2
    memberships with the strongest hidden: switch a
    candidate on at 20% of its token's occurrences in 64 val batches,
    ON minus OFF loss at the same positions; hidden / random / best-
    scored candidates): at entry value 0.4 x own +0.051 / +0.077 /
    +0.097, at 0.2 +0.010 / +0.018 / +0.023, at 0.1 +0.0013 / +0.0040
    / +0.0039, at 0.05 -0.0002 / +0.0006 / +0.0003; switching an
    existing member OFF +0.0198. A known-good candidate beats a random
    one 49-57% of the time (the gradient score: 71-83%). Every
    candidate hurts on entry (cost ~quadratic in the entry value); the
    immediate effect does not separate good from bad. Do not build.
  * worth-weighted meta directions (cfg.meta_wsum) only measured with
    q: 8L 4.0395 (0.5) / 4.0388 (1.0) against 4.0497; without q and
    with evidence memory -0.021 at step 300 (stopped; a lead).
  * the worth of a FRESH member extrapolated to 0 through F over-prices
    it (above): hence tenure's first-order reading of a trial.

NEGATIVE RESULTS (do not rebuild without a new reason):
  * meta_deflate (score a token's similarity on what its memberships
    leave unexplained, matching-pursuit style): halves the redundancy
    between a token's metas (pair Jaccard 0.0201 -> 0.0112; GPT-2 fit
    0.0094) and the loss does not improve (4.0562 at 0.5, 4.0622 at 1.0,
    4.0702 with eager thresholds, against 4.0548); it cuts q's
    estimator top-16 from 0.367 to 0.214.
  * 32 slots per token: 4.0721 (acs), 4.0575 (acsq) against 4.0661 /
    4.0583 with 16. Eager thresholds with q (z0 3.5, admit 2, cap 128):
    4.0672 against 4.0583.
  * "removals on very frequent tokens cause the loss jumps": not
    supported (above).
  * source b: at chance in the test above, r2_b = 0.00 on the members'
    true gradient, and 3% of the step. Dropped.
  * source t: flat at ~0.12 from step 100 and already 0.10 at step 48 (a
    random W_U gives it: it is successor-count similarity), but its row
    scores are not N(0,1)-like (median row maximum 69), so thresholds do
    nothing; a run on c + t from step 32 was level with NO memberships
    at step 300. It is also not a gradient of the loss.
  * admissions from the first steps: every token's early error looks like
    the commonest tokens'; half the vocabulary passed the threshold for a
    few hub metas (one at 3,253 members by step 24). Hence meta_start
    and meta_cap.
  * a noise model for the scores (sum of |r|^2): a frequent token's mean
    gradient is a consistent vector on which ANY random code has a
    projection that per-occurrence noise calls significant. Hence the
    row-wise standardization.
  * candidates carried at value exactly 0 in the empty layer-0 slots,
    scored by the backward pass's gradient there (toy model, reference
    path): the gradient exists but is ~3% of a member's and
    under-predicts the effect of a small positive value ~100x; at zero a
    feature holds no slot. Small positive probes lose every top-k.
  * per-token gradient sums [V, 4096] and [8, V, 4096] projected at the
    check (the first implementation): 13% of the step with every source.
  * a small entry value with a higher learning rate on the values
    (--meta-e0 0.15 --embed-lr-mult 8): no early dip against the floor,
    same end (4.0761 at 8 layers, 5e8). --embed-lr-mult 8 alone on the
    floor: nothing.

cfg.meta_hide > 0 is the estimator's own test described above.
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist


def _ddp() -> bool:
    return dist.is_available() and dist.is_initialized()


def _rank() -> int:
    return dist.get_rank() if _ddp() else 0


def nnls_small(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor):
    """Weighted least squares y ~ X k with k >= 0, a handful of columns:
    solve, drop the most negative coefficient, repeat. Returns (k, R^2)."""
    n = X.shape[1]
    Xw = X.double() * w.double()[:, None]
    A = Xw.t() @ X.double()
    b = Xw.t() @ y.double()
    live = [i for i in range(n) if float(A[i, i]) > 0]
    k = torch.zeros(n, dtype=torch.float64, device=X.device)
    while live:
        ix = torch.tensor(live, device=X.device)
        Al = A[ix][:, ix]
        Al = Al + 1e-9 * torch.diag(Al.diagonal())
        try:
            sol = torch.linalg.solve(Al, b[ix])
        except RuntimeError:
            break
        if bool((sol >= 0).all()) and bool(torch.isfinite(sol).all()):
            k[ix] = sol
            break
        if not bool(torch.isfinite(sol).all()):
            break
        live.pop(int(sol.argmin()))
    yy = float((w.double() * y.double() ** 2).sum())
    res = yy - 2 * float(k @ b) + float(k @ A @ k)
    r2 = 1.0 - res / yy if yy > 0 else 0.0
    return k.float(), r2


class MetaRewire:
    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg
        sup = model.embed_supports
        self.V, self.E = sup.shape
        self.M = int(model.meta_ids.numel())
        self.d = cfg.unembed_d_eff
        self.H = cfg.attn_heads
        self.S = cfg.pos_window
        self.src = set(cfg.meta_src)
        self.observe = cfg.meta_hide > 0
        # the worth rule (and the deletion check) need the curvature sums
        self.want_occ = cfg.meta_keep > 0 or cfg.meta_ablate_at > 0
        self.kappa = torch.tensor([1.0, 0.25, 1.0])
        self.kappa_fit = False
        self.total_steps = 0          # set by the training loop
        self.active = True
        self._ready = False
        self._tok = None
        self._z = {}
        self._nz = 0
        self.last = {}
        # corpus share of every token (set by the training loop from the
        # data file; the same on every rank) and the last check's changes
        # on the commonest tokens, for the change log
        self.freq = None
        self.last_changes = []

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------
    def _alloc(self, dev):
        V, M = self.V, self.M
        f = dict(dtype=torch.float32, device=dev)
        # [V, M] sums per source (flat, for index_add), occurrences per token
        self.GA = torch.zeros(V * M, **f)
        self.cnt = torch.zeros(V, **f)
        if "b" in self.src:
            self.GB = torch.zeros(V * M, **f)
        if "c" in self.src:
            self.GC = torch.zeros(V * M, **f)
        if "s" in self.src:
            # per-token sum of the readout input's gradient [V, d]
            self.RS = torch.zeros(V, self.d, **f)
        if "t" in self.src:
            # per-token sum of the output-matrix rows of the next tokens
            self.YT = torch.zeros(V, self.d, **f)
        if "q" in self.src:
            # per-token sum of the readout input's gradient at the NEXT
            # meta_q_win positions: what later predictions still want
            # when this token is in their recent context
            self.RQ = torch.zeros(V, self.d, **f)
        self.gtrue = torch.zeros(V, self.E, **f)
        self.gtrue2 = torch.zeros(V, self.E, **f)
        self.birth = torch.full((V, self.E), -10 ** 9, dtype=torch.int64,
                                device=dev)
        if self.want_occ:
            # per slot: the sum of squared per-OCCURRENCE gradients (rank-
            # local between checks, like the evidence sums) and the
            # decayed number of steps both gradient sums cover
            self.gocc2 = torch.zeros(V, self.E, **f)
            self.gage = torch.zeros(V, self.E, **f)
            # tenure mode: which members have passed the swap test (the
            # deciding rank's own state, like the evidence sums)
            self.ten = torch.zeros(V, self.E, dtype=torch.bool, device=dev)
        mids = self.model.meta_ids.to(dev).long()
        moc = torch.full((self.cfg.m_core,), -1, dtype=torch.int64, device=dev)
        moc[mids] = torch.arange(M, device=dev)
        self.meta_of_core = moc
        self._code = {}
        if self.want_occ:
            self.ten = self.midx() >= 0      # the members a run starts with
        self._ready = True

    # evidence sums: global on rank 0 after a check, rank-local in between
    _EVIDENCE = ("GA", "cnt", "GB", "GC", "RS", "YT", "RQ", "gocc2", "ten")
    # identical on every rank (from the cross-rank mean gradient / the check)
    _SHARED = ("gtrue", "gtrue2", "birth", "gage")

    # what one step's backward adds to (not `ten` / `birth`: checks only)
    _STEP_SUMS = ("GA", "cnt", "GB", "GC", "RS", "YT", "RQ", "gocc2",
                  "gtrue", "gtrue2", "gage")

    @torch.no_grad()
    def snapshot(self):
        """Before a step's first backward, when train.py may discard the
        step (--skip-gnorm-x): keep a copy of every sum the step's
        backward adds to, so that `rollback` can take a discarded step out
        of them again. Every rank copies its own sums; the decision to
        discard is rank-identical (train.py), so the ranks stay in step.
        WHY: the sums are of gradients and squared gradients with a decay
        of meta_decay per check. One step whose gradient is 1e3-1e4 times
        the usual one stays the largest term of them for ~100 checks
        (measured, 24L seed 1340, a single-step gnorm of 885 at step 990:
        the fit of source a against the members' gradient read r2 = 0 for
        the next 9 checks and was back at half its value only ~500 steps
        later). With the rollback (24L seed
        1341, a gnorm of 1.56e3 discarded at step 314) the same fit read
        0.054 at the check before and 0.047 at the check after."""
        if self._ready:
            self._snap = {k: getattr(self, k).clone()
                          for k in self._STEP_SUMS if hasattr(self, k)}

    @torch.no_grad()
    def rollback(self):
        """Drop the step since `snapshot` from the sums (train.py's skip
        branch)."""
        for k, v in (getattr(self, "_snap", None) or {}).items():
            getattr(self, k).copy_(v)

    def state(self):
        """For the checkpoint, which rank 0 writes: its evidence sums, the
        members' true-gradient sums, the admission steps, the fitted scales
        and the micro-batch counter of the source subsampling. Exact replay
        needs the checkpoint step to be a check step (a multiple of
        meta_every; the checkpoint is written after the check): then the
        other ranks' sums are zero. At any other step their evidence since
        the last check (at most meta_every - 1 steps) is not in the file."""
        if not self._ready:
            return None
        sd = {k: getattr(self, k).cpu()
              for k in self._EVIDENCE + self._SHARED if hasattr(self, k)}
        sd["kappa"] = self.kappa.cpu()
        sd["kappa_fit"] = self.kappa_fit
        sd["calls"] = getattr(self, "_calls", -1)
        return sd

    def load_state(self, sd):
        """Resume: rank 0 takes the evidence sums, every other rank starts
        them at zero (the next all_reduce would otherwise count rank 0's
        sums once per rank); the shared tensors go to every rank."""
        if not self._ready:
            self._alloc(self.model.embed_supports.device)
        for k in self._EVIDENCE + self._SHARED:
            if k not in sd or not hasattr(self, k):
                continue
            if k in self._EVIDENCE and _rank() != 0:
                continue
            getattr(self, k).copy_(sd[k].to(getattr(self, k).device))
        self.kappa = sd["kappa"].clone()
        self.kappa_fit = bool(sd["kappa_fit"])
        self._calls = int(sd["calls"])

    def _codes(self, dev, dtype=torch.float32):
        """(+-1 readout codes of the M metas [M, d], of their H head
        copies [H, M, d]) in `dtype` (+-1 is exact in bf16)."""
        if dtype not in self._code:
            from seam import hash as seam_hash
            cfg = self.cfg
            mids = self.model.meta_ids.to(dev).long()
            Mx = self.model.hash_M
            pa = seam_hash.signs(Mx, mids).to(dtype)
            pb = None
            if "b" in self.src:
                mh = cfg.m_head or cfg.m_core
                vm = getattr(self.model.blocks[0], "head_vmap", None)
                slot = (mids[None, :] if vm is None
                        else vm.to(dev).long()[:, mids])   # heads.build_vmap
                hid = (cfg.m_core + torch.arange(self.H, device=dev)[:, None]
                       * mh + slot)
                pb = seam_hash.signs(Mx, hid).to(dtype)
            self._code[dtype] = (pa, pb)
        return self._code[dtype]

    def midx(self):
        """[V, E] meta index of each support slot, -1 for the token's own
        slot and for empty slots."""
        sup = self.model.embed_supports.long()
        m = self.meta_of_core[sup.clamp_min(0)]
        m = torch.where(sup >= 0, m, torch.full_like(m, -1))
        m[:, 0] = -1
        return m

    def due(self, step: int) -> bool:
        cfg = self.cfg
        if not self.active or step <= 0 or step % cfg.meta_every:
            return False
        if self.observe:
            return True
        return step >= cfg.meta_start and self.allowance(step) > 0

    def allowance(self, step: int) -> float:
        fz = self.cfg.meta_freeze_at
        if fz and step >= fz:
            return 0.0          # frozen: no check, no evidence collected
        end = self.cfg.meta_end * max(self.total_steps, 1)
        if step >= end:
            return 0.0
        return 0.5 * (1.0 + math.cos(math.pi * step / end))

    def tapping(self, step: int) -> bool:
        """Evidence is collected while a check can still use it."""
        if not self.active:
            return False
        if self.observe:
            return True
        # evidence from 4 checks before the first one
        return (step >= self.cfg.meta_start - 4 * self.cfg.meta_every
                and self.allowance(step) > 0)

    # ------------------------------------------------------------------
    # taps (called from the forward pass; the hooks run in the backward)
    # ------------------------------------------------------------------
    def begin(self, tokens: torch.Tensor, n_chunks: int, targets=None):
        if not self._ready:
            self._alloc(tokens.device)
        self._tok = tokens
        self._tgt = targets
        self._z = {}
        self._nz = n_chunks
        # sources B and C may run on every n-th micro-batch only
        self._calls = getattr(self, "_calls", -1) + 1
        self._do_b = "b" in self.src and \
            self._calls % max(1, self.cfg.meta_b_every) == 0
        self._do_c = "c" in self.src and \
            self._calls % max(1, self.cfg.meta_c_every) == 0

    def z_hook(self, t0: int):
        def hook(g):
            self._z[t0] = g.detach()
            if len(self._z) == self._nz:
                self._acc_r()
        return hook

    def tap_pos(self, p_ids: torch.Tensor, p_val: torch.Tensor):
        if not self._do_c or not p_val.requires_grad:
            return
        ids = p_ids.detach()
        tok = self._tok

        def hook(g):
            self._acc_c(ids, g.detach(), tok)
        p_val.register_hook(hook)

    def _scale(self) -> float:
        # the backward sees mean loss / accum: per-token gradients
        return float(getattr(self.model, "_tok_scale", 1.0))

    @torch.no_grad()
    def _acc_r(self):
        """Sources A and B, projected on the meta codes per position (GEMMs
        in the gradient's own dtype) and summed per token:
          A[t, a] = <r_t, s_a>
          B[t, a] = sum_h sum_{s=1..S} W_pos[h, s-1] <r_{t+s}, s_(a,h)>
        (per head: project the sequence on that head's codes, then apply
        the banded [T, T] matrix of the positional weights)."""
        tok = self._tok
        B, T = tok.shape
        d, H, S, M = self.d, self.H, self.S, self.M
        r = torch.cat([self._z[k] for k in sorted(self._z)], 1)   # [B, T, d]
        self._z = {}
        r = r * self._scale()
        if "s" in self.src:
            self.RS.index_add_(0, tok.reshape(-1), r.reshape(-1, d).float())
        if "q" in self.src:
            # L_t = sum_{s=1..W} r_{t+s} (inside the sequence), by a
            # running sum along T
            W = max(1, self.cfg.meta_q_win)
            cs = torch.cumsum(r.float(), 1)
            hi = (torch.arange(T, device=r.device) + W).clamp_max(T - 1)
            self.RQ.index_add_(0, tok.reshape(-1),
                               (cs[:, hi] - cs).reshape(-1, d))
            del cs
        if "t" in self.src and self._tgt is not None:
            wu = self.model.w_u.detach()
            self.YT.index_add_(0, tok.reshape(-1),
                               wu[self._tgt.reshape(-1)].float())
        if r.is_cuda and r.dtype == torch.float32:
            # the readout input is fp32 even in a bf16 model, and a true
            # fp32 GEMM of [B*T, d] x [d, M] cost ~12 ms per micro-batch
            # (5% of the step, measured); in bf16 it is ~0.3 ms and the
            # codes are exactly +-1
            r = r.to(torch.bfloat16)
        tf = tok.reshape(-1)
        phiA, phiB = self._codes(r.device, r.dtype)
        self.cnt.index_add_(0, tf, torch.ones_like(tf, dtype=torch.float32))
        qa = torch.matmul(r, phiA.t())                            # [B, T, M]
        self.GA.view(self.V, M).index_add_(0, tf, qa.reshape(-1, M).float())
        del qa
        if not self._do_b:
            return
        w = self.model.blocks[0].w_pos.detach().to(r.dtype)       # [H, S]
        ar = torch.arange(T, device=r.device)
        off = ar[None, :] - ar[:, None] - 1                       # u - t - 1
        ok = (off >= 0) & (off < S)
        band = w[:, off.clamp(0, S - 1)] * ok.to(r.dtype)         # [H, T, T]
        P = torch.zeros(B, T, M, dtype=torch.float32, device=r.device)
        for h in range(H):
            q = torch.matmul(r, phiB[h].t())                      # [B, T, M]
            P += torch.matmul(band[h], q).float()
        self.GB.view(self.V, M).index_add_(0, tf, P.reshape(-1, M))

    @torch.no_grad()
    def _acc_c(self, pid, g, tok):
        cfg = self.cfg
        mc = cfg.m_core
        mh = cfg.m_head or mc
        B, T = tok.shape
        S, M = self.S, self.M
        pid = pid.long()
        core = (pid - mc).clamp_min(0) % mh
        vm = getattr(self.model.blocks[0], "head_vmap", None)
        if vm is None:
            a = self.meta_of_core[core]
        else:
            # under a value map (heads.build_vmap) a slot names a meta
            # when exactly one category id maps there in its head (a
            # category sharing its slot with a token or a free feature
            # keeps it: their co-activity is the collision's noise)
            mos = self.__dict__.get("_meta_of_slot")
            if mos is None or mos.device != pid.device:
                from seam.heads import vmap_inverse
                inv = vmap_inverse(vm.to(pid.device), mh,
                                   self.meta_of_core.to(pid.device))
                one = (inv[..., 0] >= 0) & ((inv[..., 1:] < 0).all(-1)
                                            if inv.shape[-1] > 1 else True)
                mos = torch.where(one, inv[..., 0],
                                  torch.full_like(inv[..., 0], -1))
                self.__dict__["_meta_of_slot"] = mos
            hd = ((pid - mc).clamp_min(0) // mh).clamp(0, self.H - 1)
            a = mos[hd, core]
        valid = (pid >= mc) & (a >= 0) & (g != 0)
        bi, ti, ki = valid.nonzero(as_tuple=True)
        if bi.numel() == 0:
            return
        head = ((pid[bi, ti, ki] - mc) // mh).clamp(0, self.H - 1)
        delta = g[bi, ti, ki].float() * self._scale()             # [n]
        w = self.model.blocks[0].w_pos.detach().float()           # [H, S]
        s = torch.arange(1, S + 1, device=tok.device)             # offsets
        src_t = ti[:, None] - s[None, :]                          # [n, S]
        okw = src_t >= 0
        tw = tok[bi[:, None].expand(-1, S), src_t.clamp_min(0)]   # [n, S]
        contrib = (w[head] * delta[:, None]) * okw
        flat = (tw * M + a[bi, ti, ki][:, None]).reshape(-1)
        contrib = contrib.reshape(-1)
        self.GC.index_add_(0, flat, contrib)

    @torch.no_grad()
    def note_grad(self):
        """After a step's backward passes (the gradient is the cross-rank
        mean by then): the members' true gradient."""
        g = self.model.embed_values.grad
        if g is None or not self._ready:
            return
        g = g.float() * self._scale()
        self.gtrue += g
        self.gtrue2 += g.square()
        if self.want_occ:
            self.gage += 1.0

    @torch.no_grad()
    def _acc_occ(self, lag, g):
        """Backward hook on the gathered values [B, T, E] (model.embed):
        g = d loss / d (the value of slot e at this occurrence). Its
        square, summed per (token, slot), is the curvature the worth rule
        uses: the same empirical-Fisher stand-in as the swap test's ev2
        (per-token gradient contributions, squared)."""
        if not self._ready or not self.want_occ:
            return
        E = self.E
        g2 = (g.detach().float() * self._scale()).square()
        slot = torch.arange(E, device=lag.device)
        self.gocc2.view(-1).index_add_(
            0, (lag.long() * E + slot).reshape(-1), g2.reshape(-1))

    def worth(self, val):
        """THE WORTH OF A MEMBERSHIP (cfg.meta_keep > 0; the swap test's
        quadratic model, seam/swap_test.py, on a membership's value).
        With G = the sum of the value's per-occurrence gradients over the
        evidence window (summed token loss; W x gtrue, gtrue being the
        cross-rank mean) and F = the sum of their squares (gocc2), the
        loss as a function of the value w near its current value v is
            L(w) = L(v) + G (w - v) + F (w - v)^2 / 2.
        Its best value is w* = v - G / F, clamped to [0, max(v, wbar)]
        (wbar = the token's mean member value: as in the swap test the
        unbounded Newton jump is not trusted), and
            worth = L(0) - L(w*)  >= 0
        is what the model says deleting the membership costs against
        keeping it at its best value. For a member at rest (G = 0) this is
        the swap test's saliency v^2 F / 2; for a member that has just
        entered at an arbitrary value it is the swap test's gain. So one
        number prices incumbents and newcomers alike. Returned per step
        and per token of the batch (nats of mean loss): (worth [V, E],
        w* [V, E], G [V, E], F [V, E])."""
        W = dist.get_world_size() if _ddp() else 1
        G = self.gtrue * W
        F = self.gocc2 * self.cfg.meta_curv
        v = val.float()
        mem = self.midx() >= 0
        nm = mem.sum(1, keepdim=True).clamp_min(1)
        wbar = (v * mem).sum(1, keepdim=True) / nm
        cap = torch.maximum(v, wbar)
        wst = torch.where(F > 0, v - G / F.clamp_min(1e-30), v)
        wst = torch.minimum(wst.clamp_min(0), cap)
        d = wst - v
        w = (-G * v + 0.5 * F * v * v) - (G * d + 0.5 * F * d * d)
        n_tok = W * self._scale()
        w = w / self.gage.clamp_min(1.0) / n_tok
        return w.clamp_min(0), wst, G, F

    # ------------------------------------------------------------------
    # the check
    # ------------------------------------------------------------------
    def _tables(self):
        t = [self.GA, self.cnt]
        if "b" in self.src:
            t.append(self.GB)
        if "c" in self.src:
            t.append(self.GC)
        if "s" in self.src:
            t.append(self.RS)
        if "t" in self.src:
            t.append(self.YT)
        if "q" in self.src:
            t.append(self.RQ)
        return t

    @torch.no_grad()
    def check(self, step: int, opt=None) -> dict:
        if not self._ready or not self.due(step):
            return {}
        model = self.model
        if _ddp():
            for t in self._tables():
                dist.all_reduce(t, dist.ReduceOp.SUM)
            if self.want_occ:
                dist.all_reduce(self.gocc2, dist.ReduceOp.SUM)
        sup = model.embed_supports
        val = model.embed_values.detach().float().clone()
        changed = torch.zeros_like(sup, dtype=torch.bool)
        faded = torch.zeros_like(sup, dtype=torch.bool)
        stats = {}
        if _rank() == 0:
            self._faded = faded
            new_sup, val, changed, stats = self._decide(step, sup, val)
            faded = self._faded
            sup.copy_(new_sup)
        if _ddp():
            dist.broadcast(sup, 0)
            dist.broadcast(val, 0)
            ch = (changed.to(torch.uint8) + 2 * faded.to(torch.uint8))
            dist.broadcast(ch, 0)
            changed = (ch & 1).bool()
            faded = (ch & 2).bool()
        if not self.observe:
            # a faded member keeps its slot: new value, moments and
            # gradient sums restarted, meta_grace steps of rest
            reset = changed | faded
            if opt is not None:
                opt.poke(model.embed_values, val, reset)
            else:
                model.embed_values.data.copy_(val)
            self.birth[reset] = step
            self.gtrue[reset] = 0
            self.gtrue2[reset] = 0
            if self.want_occ:
                self.gocc2[reset] = 0
                self.gage[reset] = 0
        # the tables: rank 0 keeps the (decayed) global sums, the others
        # restart, so the next all_reduce adds only new evidence
        keep = self.cfg.meta_decay if _rank() == 0 else 0.0
        rows = changed.any(1)
        for t in self._tables():
            t.mul_(keep)
        if rows.any() and _rank() == 0 and self.cfg.meta_restart:
            if "t" not in self.src:
                self.cnt[rows] = 0
            for t in self._tables():
                if t is not self.cnt and t is not getattr(self, "YT", None):
                    # (source t does not depend on the memberships)
                    t.view(self.V, -1)[rows] = 0
        self.gtrue.mul_(self.cfg.meta_decay)
        self.gtrue2.mul_(self.cfg.meta_decay)
        if self.want_occ:
            # rank 0 keeps the (decayed) global sum, the others restart
            self.gocc2.mul_(keep)
            self.gage.mul_(self.cfg.meta_decay)
        self.last = stats
        if _rank() == 0 and sup.is_cuda:
            # the check's [V, M] and [V, d] temporaries would otherwise stay
            # in torch's cache on the deciding rank (164 GB of 183 held at
            # 24 layers, against ~110 GB on the other ranks)
            torch.cuda.empty_cache()
        return stats

    def _components(self, dev, midx):
        """Per source: (G [V, M], G centred), negative = joining helps.
        Centring removes what every token would get ("everyone wants meta
        a" is a bias, not a membership): its count-proportional share for
        the gradient sums a, b, c; the mean over tokens for s.

        Source s (GRADIENT ALIGNMENT WITH THE MEMBERS): the cosine between
        the token's centred gradient sum at the readout input, R'[v], and
        the summed R' of the meta's current members (each scaled by
        1/sqrt(count + 1), so a member counts by its evidence without the
        commonest one drowning the rest). Reading: a shared feature moves
        the readout input of all its members along one direction, so it
        pays for tokens whose loss wants the readout input moved the same
        way; equivalently, a gradient step taken for the meta's members
        would also lower the loss after v. Unlike source a this does not
        go through the meta's own readout code, which is one of ~130
        superposed codes per position in a 4096-wide readout and a weak
        probe (estimator test)."""
        V, M = self.V, self.M
        frac = self.cnt / self.cnt.sum().clamp_min(1.0)
        out = {}
        for nm, t in (("a", self.GA), ("b", getattr(self, "GB", None)),
                      ("c", getattr(self, "GC", None))):
            if nm in self.src and t is not None:
                G = t.view(V, M)
                out[nm] = (G, G - frac[:, None] * G.sum(0)[None, :])
        for nm, tab in (("s", getattr(self, "RS", None)),
                        ("t", getattr(self, "YT", None)),
                        ("q", getattr(self, "RQ", None))):
            if nm not in self.src or tab is None:
                continue
            Rc = tab - frac[:, None] * tab.sum(0)[None, :]
            U = Rc / (self.cnt + 1.0).sqrt()[:, None]
            rows, cols = (midx >= 0).nonzero(as_tuple=True)
            C = torch.zeros(M, self.d, device=dev)
            wt = getattr(self, "_wt", None)
            if wt is not None:
                # WORTH-WEIGHTED DIRECTIONS (cfg.meta_wsum): the deletion
                # check finds half of the members worth nothing; they
                # should not say what the meta is. A meta without any
                # proven member keeps the plain sum.
                wm = wt[rows, cols]
                tot = torch.zeros(M, device=dev).index_add_(
                    0, midx[rows, cols], wm)
                wm = torch.where(tot[midx[rows, cols]] > 0, wm,
                                 torch.ones_like(wm))
                C.index_add_(0, midx[rows, cols], U[rows] * wm[:, None])
            else:
                C.index_add_(0, midx[rows, cols], U[rows])
            C = C / C.norm(dim=1, keepdim=True).clamp_min(1e-30)
            Un = U / U.norm(dim=1, keepdim=True).clamp_min(1e-30)
            G = Un @ C.t()
            if self.cfg.meta_deflate > 0 and nm != "t":
                G = self._deflate(G, C, midx)
            G = -G
            seen = self.cnt >= self.cfg.meta_min_cnt
            mean = G[seen].mean(0) if bool(seen.any()) else G.mean(0)
            out[nm] = (G, G - mean[None, :])
        return out

    def _deflate(self, G, C, midx):
        """MATCHING-PURSUIT RESIDUAL for a similarity source. G[v, b] =
        cos(u_v, C_b). A token that resembles meta a's members resembles
        the members of every meta LIKE a, so plain similarity fills a row
        with near-copies (measured: two metas of one token overlap twice
        as much as in the GPT-2 fit, and the membership matrix has ~950
        effective dimensions against 1635). Score instead what the token's
        CURRENT metas do not already explain: project u_v on the
        directions of its members S (ridge least squares, coefficients
        c = (K_SS + lambda I)^-1 g_S with K = C C^T the meta-to-meta
        cosines) and score the residual,
            G'[v, b] = G[v, b] - sum_{a in S} c_a K[a, b]
                     = <u_v - sum_a c_a C_a, C_b>.
        One [V, M] x [M, M] product per check. cfg.meta_deflate scales
        the subtraction (1 = the full residual)."""
        V, M = G.shape
        mem = midx >= 0
        S = midx.clamp_min(0)
        K = C @ C.t()
        gS = G.gather(1, S) * mem
        KSS = K[S[:, :, None], S[:, None, :]] * (mem[:, :, None]
                                                 & mem[:, None, :])
        E = S.shape[1]
        eye = torch.eye(E, device=G.device, dtype=G.dtype)
        # rows/cols of absent slots become identity: their c is 0
        KSS = KSS + eye * (~mem)[:, :, None].to(G.dtype) + 0.1 * eye
        c = torch.linalg.solve(KSS, gS.unsqueeze(-1)).squeeze(-1) * mem
        Cc = torch.zeros(V, M, device=G.device, dtype=G.dtype)
        Cc.scatter_add_(1, S, c)
        return G - self.cfg.meta_deflate * (Cc @ K)

    def _fit(self, comp, midx, val, step, st):
        """kappa: weighted NNLS of the members' true gradient on the three
        (uncentred) sources."""
        cfg = self.cfg
        age = step - self.birth
        fit = (midx >= 0) & (age >= cfg.meta_grace) & (val > 0)
        rows, cols = fit.nonzero(as_tuple=True)
        if rows.numel() < 64:
            return
        a = midx[rows, cols]
        vn = val.square().sum(1).sqrt()
        y = self.gtrue[rows, cols] * vn[rows]
        X = torch.stack([comp[k][0][rows, a] if k in comp
                         else torch.zeros_like(y) for k in "abc"], 1)
        w = 1.0 / self.cnt[rows].clamp_min(1.0)
        k, r2 = nnls_small(X, y, w)
        for i, nm in enumerate("abc"):
            if nm in comp:
                st[f"meta/r2_{nm}"] = nnls_small(X[:, i:i + 1], y, w)[1]
        st["meta/r2"] = r2
        st["meta/fit_n"] = int(rows.numel())
        if r2 > 0 and float(k.sum()) > 0:
            k = k.cpu()
            self.kappa = k if not self.kappa_fit else \
                0.5 * self.kappa + 0.5 * k
            self.kappa_fit = True

    @staticmethod
    def _rowz(num):
        """[V, M] -> the same standardized WITHIN each token's row over the
        M metas, sign flipped (positive = joining would help): almost every
        meta is unrelated to a given token, so the row itself is the null
        distribution (median and the 16%-84% half-width, robust to the few
        related ones). This is where having only M = 2048 targets pays: no
        noise model is needed, and a frequent token's consistent mean
        gradient (which makes any random code look significant against
        per-occurrence noise) is in the row's width."""
        M = num.shape[1]
        srt = num.sort(1).values
        med = srt[:, M // 2]
        half = (srt[:, int(0.8413 * M)] - srt[:, int(0.1587 * M)]) / 2
        # a row that is mostly exact zeros (source c alone): its rms
        rms = num.square().mean(1).sqrt()
        sig = torch.maximum(half, 0.05 * rms).clamp_min(1e-30)
        return -(num - med[:, None]) / sig[:, None]

    def _combine(self, comp, kap, centred=True, use="abcstq"):
        """The score [V, M]. The gradient estimates a, b, c are added with
        their fitted scales and row-standardized; source s is
        row-standardized on its own; the two z are averaged with weight
        1/sqrt(2) each when both are present."""
        zs = []
        num = 0.0
        for i, nm in enumerate("abc"):
            k = float(kap[i])
            if nm in comp and nm in use and k > 0:
                num = num + k * comp[nm][1 if centred else 0]
        if not isinstance(num, float):
            zs.append(self._rowz(num))
        for nm in "stq":
            if nm in comp and nm in use:
                zs.append(self._rowz(comp[nm][1 if centred else 0]))
        if not zs:
            raise RuntimeError("no evidence source has a positive scale")
        return sum(zs) / math.sqrt(float(len(zs)))

    def _scores(self, sup, val, step):
        """score [V, M] (positive = joining would help; members and
        tokens seen too rarely at -1e9), the members' meta index [V, E],
        statistics, and the components."""
        cfg = self.cfg
        midx = self.midx()
        self._wt = None
        if cfg.meta_wsum > 0 and self.want_occ:
            wn = self.worth(val)[0]
            mem = midx >= 0
            if cfg.meta_tenure:
                # ... and only by members that passed the swap test
                mem = mem & self.ten
            mean = wn[mem & (wn > 0)].mean() if bool(
                (mem & (wn > 0)).any()) else wn.new_tensor(1.0)
            self._wt = torch.where(
                mem, (wn / mean.clamp_min(1e-30)).pow(cfg.meta_wsum),
                torch.zeros_like(wn))
        comp = self._components(sup.device, midx)
        self._wt = None
        st = {}
        self._fit(comp, midx, val, step, st)
        kap = self.kappa.clone()
        if not self.kappa_fit:
            kap = torch.tensor([1.0, 0.05, 0.0])
        for i, nm in enumerate("abc"):
            if nm not in comp:
                kap[i] = 0.0
        if float(kap.sum()) <= 0 and any(nm in comp for nm in "abc"):
            kap = torch.tensor([1.0 if nm in comp else 0.0 for nm in "abc"])
        for i, nm in enumerate("abc"):
            st[f"meta/kappa_{nm}"] = float(kap[i])
        z = self._combine(comp, kap)
        self._mask(z, midx)
        return z, midx, st, comp

    def _mask(self, z, midx):
        z[self.cnt < self.cfg.meta_min_cnt] = -1e9
        r_, c_ = (midx >= 0).nonzero(as_tuple=True)
        z[r_, midx[r_, c_]] = -1e9
        return z

    def _decide(self, step, sup, val):
        cfg = self.cfg
        V, E, M = self.V, self.E, self.M
        dev = sup.device
        sup = sup.clone()
        changed = torch.zeros(V, E, dtype=torch.bool, device=dev)
        z, midx, st, comp = self._scores(sup, val, step)
        mids = self.model.meta_ids.to(dev)
        if self.observe:
            # where does each scoring rank the hidden memberships?
            hid = self.hidden                       # [V, n_hide] meta idx
            ok = (hid >= 0) & (self.cnt[:, None] >= cfg.meta_min_cnt)
            c = self.cnt[:, None].expand(V, hid.shape[1])[ok]
            one = {"a": [1.0, 0, 0], "b": [0, 1.0, 0], "c": [0, 0, 1.0],
                   "s": [0, 0, 0], "t": [0, 0, 0], "q": [0, 0, 0]}
            var = {"all": z}
            for nm in comp:
                var[nm] = self._mask(self._combine(comp, one[nm], use=nm),
                                     midx)
            if "s" in comp and "t" in comp:
                var["st"] = self._mask(self._combine(
                    comp, one["s"], use="st"), midx)
            if "s" in comp and "q" in comp:
                var["sq"] = self._mask(self._combine(
                    comp, one["s"], use="sq"), midx)
            if "q" in comp:
                # everything but q: what q adds to the combination
                var["noq"] = self._mask(self._combine(
                    comp, self.kappa.tolist() if self.kappa_fit
                    else [1.0, 0.05, 0.0], use="abcst"), midx)
            st["meta/hid_n"] = int(ok.sum())
            for nm, zz in var.items():
                zh = zz.gather(1, hid.clamp_min(0))
                rank = (zz[:, None, :] > zh[:, :, None]).sum(-1)[ok].float()
                if not rank.numel():
                    continue
                st[f"meta/hid_{nm}_med"] = float(rank.median())
                for k in (1, 16, 64):
                    st[f"meta/hid_{nm}_top{k}"] = float(
                        (rank < k).float().mean())
                st[f"meta/hid_{nm}_zmed"] = float(zh[ok].median())
                # by how often the token occurred in the evidence window
                for lo, hi in ((0, 100), (100, 1000), (1000, 10 ** 12)):
                    sel = (c >= lo) & (c < hi)
                    if sel.any():
                        st[f"meta/hid_{nm}_top16_c{lo}"] = float(
                            (rank[sel] < 16).float().mean())
            for lo, hi in ((0, 100), (100, 1000), (1000, 10 ** 12)):
                st[f"meta/hid_n_c{lo}"] = int(((c >= lo) & (c < hi)).sum())
            return sup, val, changed, st
        age = step - self.birth
        prom = None
        if cfg.meta_keep > 0 and cfg.meta_tenure:
            # ---- TENURE: THE SWAP TEST ON MEMBERSHIPS (seam/swap_test.py)
            # live edge <-> tenured member; shadow <-> member on trial.
            # The one difference: a shadow is measured at weight 0 without
            # touching the model, a meta at value 0 is absent and has no
            # usable gradient, so the trial runs at the entry value. Its
            # evidence is therefore read FIRST-ORDER: the gradient sum G
            # at the trial value (convexity makes |G| v a lower bound on
            # what the member already saves) plus what the quadratic model
            # says growing it to its best value w* still gains, curvature
            # counted only as a cost. Extrapolating a fresh member down to
            # 0 through F instead over-prices it (deletion check at step
            # 600: predicted +0.00025 per 4000, measured -0.00009: the
            # squared gradients of a feature nothing relies on yet are
            # noise, not curvature).
            mem = midx >= 0
            ten = self.ten & mem
            trial = mem & ~ten
            _, wst, G, F = self.worth(val)
            W_ = dist.get_world_size() if _ddp() else 1
            norm = self.gage.clamp_min(1.0) * (W_ * self._scale())
            v = val.float()
            zg = -G / F.clamp_min(1e-30).sqrt()        # > 0: "larger"
            ripe = trial & (age >= cfg.meta_grace) & (F > 0)
            d = (wst - v).clamp_min(0)
            gain = torch.where(G < 0, -G * v - G * d - 0.5 * F * d * d,
                               torch.zeros_like(G)) / norm
            sal = 0.5 * F * v * v / norm
            cand = ripe & (zg >= cfg.meta_t0)
            gbest, cbest = torch.where(
                cand, gain, torch.full_like(gain, float("-inf"))).max(1)
            elig = ten & (F > 0) & (age >= cfg.meta_grace)
            smin, cmin = torch.where(
                elig, sal, torch.full_like(sal, float("inf"))).min(1)
            room = ten.sum(1) < cfg.meta_keep
            has = torch.isfinite(gbest)
            promote = has & (room | (torch.isfinite(smin) & (gbest > smin)))
            out = promote & ~room
            rows_p = promote.nonzero().flatten()
            prom = torch.zeros_like(mem)
            prom[rows_p, cbest[rows_p]] = True
            gone = torch.zeros_like(mem)
            rows_o = out.nonzero().flatten()
            gone[rows_o, cmin[rows_o]] = True
            # A trial member leaves on its own only if its gradient says
            # "smaller" at t0 standard errors. One whose evidence is merely
            # weak (z < 1) stays until a nominee needs its slot (below, at
            # the admissions), as the swap test replaces a weak shadow BY A
            # NOMINEE. (Evicting every weak trial member at once, the first
            # version, starved the table: 24L, steps 144-264: ~18.8k
            # evicted and ~18.9k admitted per check, memberships stuck at
            # 108k against ~250k under the significance rule.)
            weak = ripe & (zg <= -cfg.meta_t0)
            if not cfg.meta_remove:
                # no removal on evidence: the member stays until it is
                # replaced (the optimizer shrinks an unwanted value, and
                # the weakest trial member is the first a nominee replaces)
                weak = torch.zeros_like(weak)
            tweak = ripe & (zg < 1.0) & ~weak
            st["meta/promoted"] = int(prom.sum())
            st["meta/swapped_out"] = int(gone.sum())
            st["meta/weak"] = int(weak.sum())
            st["meta/tenured"] = int((ten & ~gone).sum() + prom.sum())
            st["meta/on_trial"] = int((trial & ~prom & ~weak).sum())
            st["meta/ripe"] = int(ripe.sum())
            if ripe.any():
                st["meta/zg_med"] = float(zg[ripe].median())
            # install at the quadratic model's best value
            val[prom] = wst[prom]
            zt = torch.where(mem, zg, torch.full_like(zg, -1e9))
            old = mem & (age >= cfg.meta_grace)
            fade = torch.zeros_like(mem)
            self._faded = prom          # value poked, moments and sums restart
            st["meta/fade"] = 0
            dead = old & (val <= 0) & ~prom
            drop = gone | weak
            st["meta/drop"] = int((drop & ~dead).sum())
            dead = dead | drop
        elif cfg.meta_keep > 0:
            # ---- retention, THE WORTH RULE (self.worth) ----
            mem = midx >= 0
            old = mem & (age >= cfg.meta_grace)
            wn, wst, G, F = self.worth(val)
            ev = old & (F > 0)
            # a member whose best value is zero, significantly
            drop = ev & (wst <= 0) & (G > cfg.meta_t0 * F.sqrt())
            # a row over its capacity: the lowest worth goes, newcomers
            # that have finished their trial and incumbents alike
            excess = ((old & ~drop).sum(1) - cfg.meta_keep).clamp_min(0)
            cand = ev & ~drop
            wv = torch.where(cand, wn, torch.full_like(wn, float("inf")))
            rank = wv.argsort(dim=1, stable=True).argsort(dim=1)
            prune = cand & (rank < excess[:, None])
            fresh = age < cfg.meta_grace + cfg.meta_every
            st["meta/prune"] = int(prune.sum())
            st["meta/prune_new"] = int((prune & fresh).sum())
            st["meta/trial_won"] = int((old & fresh & ~prune & ~drop
                                        & (excess > 0)[:, None]).sum())
            st["meta/on_trial"] = int((mem & ~old).sum())
            st["meta/over_cap"] = int((excess > 0).sum())
            if ev.any():
                st["meta/worth_med"] = float(wn[ev].median())
                st["meta/wst0"] = float((wst[ev] <= 0).float().mean())
            # (for the change log: the price in place of the old rule's z)
            zt = torch.where(old, wn * 1e6, torch.full_like(wn, -1e9))
            drop = drop | prune
            fade = torch.zeros_like(old)
            self._faded = fade
            st["meta/fade"] = 0
            dead = old & (val <= 0)
            st["meta/drop"] = int((drop & ~dead).sum())
            dead = dead | drop
        else:
            # ---- retention: the members' TRUE gradient ----
            # zt > 0: the loss keeps asking for this value to shrink, more than
            # for the token's other memberships (the stream is RMS-normalized,
            # so a token's gradients only say which entries should be larger
            # RELATIVE to the others: sum_j val_j g_j = 0; the row mean takes
            # out "all of this token's metas against its own feature").
            mem = midx >= 0
            old = mem & (age >= cfg.meta_grace)
            n_old = old.sum(1, keepdim=True).clamp_min(1)
            gmean = (self.gtrue * old).sum(1, keepdim=True) / n_old
            zt = (self.gtrue - gmean) / (self.gtrue2 + 1e-30).sqrt()
            zt = torch.where(old & (n_old > 1), zt, torch.full_like(zt, -1e9))
            st["meta/zt_p90"] = float(zt[old].clamp_min(-50).quantile(0.9)) \
                if old.any() else 0.0
            drop = old & (zt >= cfg.meta_zdrop) if cfg.meta_zdrop > 0 \
                else torch.zeros_like(old)
            # GRADUAL REMOVAL (cfg.meta_fade > 0): the gradient's verdict is a
            # significance, not a size of effect, and deleting a member is a
            # discrete change at every position of the token. A member that
            # is still large is scaled down by meta_fade instead, rests for
            # meta_grace steps with its gradient sums restarted, and is only
            # removed once it is below meta_fade_floor x the token's own value.
            fade = torch.zeros_like(old)
            if cfg.meta_fade > 0:
                fade = drop & (val > cfg.meta_fade_floor
                               * val[:, :1].clamp_min(1e-6))
                drop = drop & ~fade
            st["meta/fade"] = int(fade.sum())
            self._faded = fade
            # ... and members the optimizer zeroed
            dead = old & (val <= 0)
            st["meta/drop"] = int((drop & ~dead).sum())
            dead = dead | drop
        log = []                 # (kind, rows, meta out, value out, zt, meta in, z in)
        if fade.any():
            r_, c_ = fade.nonzero(as_tuple=True)
            log.append(("fade", r_, midx[r_, c_], val[r_, c_].clone(),
                        zt[r_, c_], torch.full_like(r_, -1),
                        torch.zeros_like(val[r_, c_])))
            val[fade] = val[fade] * cfg.meta_fade
        if dead.any():
            r_, c_ = dead.nonzero(as_tuple=True)
            log.append(("drop", r_, midx[r_, c_], val[r_, c_].clone(),
                        zt[r_, c_], torch.full_like(r_, -1),
                        torch.zeros_like(val[r_, c_])))
        sup[dead] = -1
        val[dead] = 0
        changed |= dead
        n_dead = int(dead.sum())
        # ---- admissions ----
        allow = self.allowance(step)
        g = torch.Generator(device="cpu").manual_seed(977 * step + 13)
        coin = (torch.rand(V, generator=g) < allow).to(dev)
        n_adm = n_swap = n_capped = 0
        cap_used = torch.zeros(M, dtype=torch.long, device=dev)
        _m0 = sup[:, 1:] >= 0
        psize = torch.bincount(
            self.meta_of_core[sup[:, 1:].long().clamp_min(0)][_m0],
            minlength=M)
        zsum = 0.0
        tok_ar = torch.arange(V, device=dev)
        own = val[:, 0].clamp_min(1e-6)
        zmax0 = None
        for _ in range(cfg.meta_admit):
            zmax, amax = z.max(1)
            if zmax0 is None:
                zmax0 = zmax.clone()
            want = (zmax >= cfg.meta_z0) & coin
            free = sup < 0
            free[:, 0] = False
            has_free = free.any(1)
            fcol = free.float().argmax(1)
            # the member to replace in a full row: the one whose true
            # gradient most wants it gone (ties: the smallest value)
            elig = (sup >= 0) & (age >= cfg.meta_grace) & ~changed & ~fade
            elig[:, 0] = False
            if prom is not None:
                # tenure: a nominee may only take the slot of a trial
                # member with weak evidence (the weakest first)
                elig = elig & tweak & ~prom
                vv = torch.where(elig, -zt.clamp(-1e8, 1e8),
                                 torch.full_like(val, float("-inf")))
            else:
                vv = torch.where(elig, zt.clamp_min(-1e8) - 1e-3 * val,
                                 torch.full_like(val, float("-inf")))
            wmax, wcol = vv.max(1)
            # cfg.meta_zswap_out: replace only a member whose OWN gradient
            # says "smaller" at that z (off at the default: the least
            # wanted member goes however wanted it is)
            can_swap = (~has_free & torch.isfinite(wmax)
                        & (zmax >= cfg.meta_zswap)
                        & (cfg.meta_zswap > 0) & (cfg.meta_keep <= 0)
                        & (wmax >= cfg.meta_zswap_out))
            if prom is not None:
                can_swap = ~has_free & torch.isfinite(wmax)
            do_free = want & has_free
            do_swap = want & can_swap
            do = do_free | do_swap
            if not do.any():
                break
            if cfg.meta_cap > 0 or cfg.meta_size_cap > 0:
                # at most meta_cap new members per meta per check, the
                # largest scores first: no meta can sweep up thousands of
                # tokens on one window's evidence; and no meta beyond
                # meta_size_cap members in all (the GPT-2 fit's categories
                # hold 82 to 1,529 tokens, median 366; uncapped, learned
                # ones reached 4,231 with a median of 141)
                ix = do.nonzero().flatten()
                o1 = torch.argsort(zmax[ix], descending=True)
                a1 = amax[ix][o1]
                o2 = torch.argsort(a1, stable=True)
                grp = a1[o2]
                ar = torch.arange(grp.numel(), device=dev)
                first = torch.ones_like(grp, dtype=torch.bool)
                first[1:] = grp[1:] != grp[:-1]
                start = torch.cummax(torch.where(first, ar,
                                                 torch.zeros_like(ar)), 0)[0]
                room = torch.full_like(grp, 1 << 40)
                if cfg.meta_cap > 0:
                    room = cfg.meta_cap - cap_used[grp]
                if cfg.meta_size_cap > 0:
                    room = torch.minimum(room, cfg.meta_size_cap
                                         - psize[grp] - cap_used[grp])
                room = room.clamp_min(0)
                keep_s = (ar - start) < room
                deny = ix[o1[o2[~keep_s]]]
                cap_used += torch.bincount(grp[keep_s], minlength=M)
                n_capped += int(deny.numel())
                z[deny, amax[deny]] = -1e9
                do[deny] = False
                do_free &= do
                do_swap &= do
                if not do.any():
                    continue
            col = torch.where(do_free, fcol, wcol)
            rows = tok_ar[do]
            for kind, sel in (("admit", do_free), ("swap", do_swap)):
                if sel.any():
                    r_ = tok_ar[sel]
                    c_ = col[sel]
                    out_ = midx[r_, c_] if kind == "swap" \
                        else torch.full_like(r_, -1)
                    log.append((kind, r_, out_, val[r_, c_].clone(),
                                zt[r_, c_].clamp_min(-99), amax[sel],
                                zmax[sel]))
            sup[rows, col[do]] = mids[amax[do]].to(sup.dtype)
            val[rows, col[do]] = cfg.meta_e0 * own[do]
            changed[rows, col[do]] = True
            age[rows, col[do]] = 0
            z[rows, amax[do]] = -1e9
            n_adm += int(do_free.sum())
            n_swap += int(do_swap.sum())
            zsum += float(zmax[do].sum())
        mem = sup[:, 1:] >= 0
        per_tok = mem.sum(1).float()
        mi = self.meta_of_core[sup[:, 1:].long().clamp_min(0)]
        per_meta = torch.bincount(mi[mem], minlength=M).float()
        st.update({
            "meta/admit": n_adm, "meta/swap": n_swap, "meta/dead": n_dead,
            "meta/capped": n_capped,
            "meta/allow": allow,
            "meta/z_adm_mean": zsum / max(1, n_adm + n_swap),
            "meta/zmax_med": float(zmax0.clamp_min(-50).median())
            if zmax0 is not None else 0.0,
            "meta/want": float((zmax0 >= cfg.meta_z0).float().mean())
            if zmax0 is not None else 0.0,
            "meta/members": int(mem.sum()),
            "meta/tok_full": float((per_tok >= (
                cfg.meta_keep if cfg.meta_keep > 0 else E - 1)).float().mean()),
            "meta/tok_any": float((per_tok > 0).float().mean()),
            "meta/per_meta_med": float(per_meta.median()),
            "meta/per_meta_max": float(per_meta.max()),
            "meta/per_meta_empty": int((per_meta == 0).sum()),
        })
        if prom is not None:
            self.ten = (self.ten & ~changed) | prom
        self._log_changes(step, log, st)
        return sup, val, changed, st

    @torch.no_grad()
    def ablate_groups(self, step: int, m: int):
        """The deletion check's groups (train.py meta_ablate; rank 0, right
        after a check): members past their trial with evidence, ranked by
        four criteria -- worth (self.worth), sal (its rest term v^2 F / 2
        alone), zt (the significance rule's "gradient wants it smaller"
        z), val (the value) -- and, per criterion, m random members of
        each decile (name<d>, 0 = lowest) plus the m lowest (name_lo; for
        zt the m HIGHEST, zt_hi: what that rule removes first), and m
        random ones, m that have just finished their trial (fresh) and m
        older than 200 steps (aged). Each group: (name, rows, cols, predictions), the
        predictions in nats of mean loss per token: worth, and the linear
        (-G v) and rest (v^2 F / 2) terms of deleting at the current
        value, so that a curvature scale can be fitted afterwards."""
        cfg = self.cfg
        val = self.model.embed_values.detach().float()
        midx = self.midx()
        age = step - self.birth
        mem = midx >= 0
        old = mem & (age >= cfg.meta_grace)
        wn, wst, G, F = self.worth(val)
        ev = old & (F > 0)
        W = dist.get_world_size() if _ddp() else 1
        norm = self.gage.clamp_min(1.0) * (W * self._scale())
        lin = -G * val / norm
        quad = 0.5 * F * val * val / norm
        n_old = old.sum(1, keepdim=True).clamp_min(1)
        gmean = (self.gtrue * old).sum(1, keepdim=True) / n_old
        zt = (self.gtrue - gmean) / (self.gtrue2 + 1e-30).sqrt()
        r_, c_ = ev.nonzero(as_tuple=True)
        n = r_.numel()
        g = torch.Generator(device="cpu").manual_seed(4242 + step)
        crit = {"worth": wn[r_, c_], "sal": quad[r_, c_],
                "zt": zt[r_, c_], "val": val[r_, c_]}
        out = []

        def add(name, ix):
            rr, cc = r_[ix], c_[ix]
            out.append((name, rr, cc, {
                "n": int(ix.numel()),
                "worth": float(wn[rr, cc].double().sum()),
                "lin": float(lin[rr, cc].double().sum()),
                "quad": float(quad[rr, cc].double().sum()),
                "val_mean": float(val[rr, cc].mean()),
                "wst0": float((wst[rr, cc] <= 0).float().mean()),
            }))
        if n < 20 * m:
            m = max(1, n // 20)
        add("random", torch.randperm(n, generator=g)[:m].to(r_.device))
        # is a newcomer priced as honestly as an incumbent? members that
        # have just finished their trial against long-standing ones
        ag = age[r_, c_]
        g0 = cfg.meta_grace + 2 * cfg.meta_every
        for nm, sel in (("fresh", ag < g0), ("aged", ag >= 200),
                        ("age64", (ag >= g0) & (ag < 64)),
                        ("age128", (ag >= 64) & (ag < 128)),
                        ("age256", (ag >= 128) & (ag < 256)),
                        ("age256p", ag >= 256)):
            ix = sel.nonzero().flatten()
            if ix.numel():
                add(nm, ix[torch.randperm(ix.numel(), generator=g)[:m]
                           .to(ix.device)])
        for nm, x in crit.items():
            o = x.argsort(stable=True)
            for d in range(10):
                seg = o[d * n // 10:(d + 1) * n // 10]
                pick = torch.randperm(seg.numel(), generator=g)[:m]
                add(f"{nm}{d}", seg[pick.to(seg.device)])
            add("zt_hi" if nm == "zt" else f"{nm}_lo",
                o[-m:] if nm == "zt" else o[:m])
        return out

    @torch.no_grad()
    def whatif_candidates(self, step: int):
        """The what-if test's candidates (rank 0, after a check), one per
        token and kind, as meta indices [V] (-1 = none):
          hid  the hidden membership (observe mode: known to be good),
          rnd  a random meta the token neither holds nor has hidden,
          top  the best-scored absent meta other than the hidden one,
        plus the current score z [V, M] of every (token, meta) pair, so the
        gradient evidence can be asked the same question."""
        sup = self.model.embed_supports
        val = self.model.embed_values.detach().float()
        z, midx, _, _ = self._scores(sup, val, step)
        V, M = self.V, self.M
        dev = sup.device
        held = torch.zeros(V, M, dtype=torch.bool, device=dev)
        r_, c_ = (midx >= 0).nonzero(as_tuple=True)
        held[r_, midx[r_, c_]] = True
        hid = torch.full((V,), -1, dtype=torch.int64, device=dev)
        if getattr(self, "hidden", None) is not None:
            hid = self.hidden[:, 0].clone()
        ban = held.clone()
        ok = hid >= 0
        ban[ok.nonzero().flatten(), hid[ok]] = True
        g = torch.Generator(device="cpu").manual_seed(777 + step)
        sc = torch.rand(V, M, generator=g).to(dev)
        sc[ban] = -1.0
        rnd = sc.argmax(1)
        zz = z.clone()
        zz[ban] = -1e9
        top = torch.where(zz.max(1).values > -1e8, zz.argmax(1),
                          torch.full_like(rnd, -1))
        return {"hid": hid, "rnd": rnd, "top": top}, z

    def _log_changes(self, step, log, st):
        """How much of the corpus a check touches, by kind of change: the
        share of all positions whose token had a member dropped, replaced
        or added (a change on one very common token alters the input at
        several percent of all positions at once), and the changes on the
        cfg.meta_log_top commonest tokens in full, for the change log the
        training loop writes (meta_changes.jsonl)."""
        self.last_changes = []
        if self.freq is None:
            return
        p = self.freq.to(self.cnt.device)
        if not hasattr(self, "_frank"):
            self._frank = torch.empty_like(p, dtype=torch.long)
            self._frank[p.argsort(descending=True)] = torch.arange(
                p.numel(), device=p.device)
        top = self.cfg.meta_log_top
        for kind in ("drop", "swap", "admit", "fade"):
            st[f"meta/mass_{kind}"] = 0.0
            st[f"meta/maxp_{kind}"] = 0.0
        for kind, r_, out_, vout, zt_, in_, zin in log:
            st[f"meta/mass_{kind}"] += float(p[r_].sum())
            st[f"meta/maxp_{kind}"] = max(st[f"meta/maxp_{kind}"],
                                          float(p[r_].max()))
            if top > 0:
                sel = self._frank[r_] < top
                for row in zip(r_[sel].tolist(), out_[sel].tolist(),
                               vout[sel].tolist(), zt_[sel].tolist(),
                               in_[sel].tolist(), zin[sel].tolist()):
                    self.last_changes.append(
                        [kind, row[0], row[1], round(row[2], 4),
                         round(row[3], 3), row[4], round(row[5], 3)])

    # ------------------------------------------------------------------
    # start-up
    # ------------------------------------------------------------------
    @torch.no_grad()
    def hide(self, n: int):
        """Observe mode: remove every token's n strongest memberships (by
        initial value) and remember them."""
        model = self.model
        if not self._ready:
            self._alloc(model.embed_supports.device)
        sup = model.embed_supports
        midx = self.midx()
        V, E = sup.shape
        hid = torch.full((V, n), -1, dtype=torch.int64, device=sup.device)
        ar = torch.arange(V, device=sup.device)
        for j in range(n):
            live = midx >= 0
            vv = model.embed_values.detach().float()
            last = torch.where(live, vv, torch.full_like(vv, -1.0)).argmax(1)
            has = live.any(1)
            hid[has, j] = midx[ar[has], last[has]]
            sup[ar[has], last[has]] = -1
            model.embed_values.data[ar[has], last[has]] = 0
            midx = self.midx()
        self.hidden = hid
        return int((hid >= 0).sum())


@torch.no_grad()
def seed_metas(model, tokens: torch.Tensor):
    """meta a's first member is tokens[a] (the training loop passes the
    most frequent tokens). Run before the optimizer copies the values."""
    cfg = model.cfg
    M = int(model.meta_ids.numel())
    tokens = tokens[:M].long().to(model.embed_supports.device)
    sup = model.embed_supports
    a = torch.arange(tokens.numel(), device=sup.device)
    sup[tokens, 1] = model.meta_ids[a].to(sup.dtype)
    model.embed_values.data[tokens, 1] = cfg.meta_e0 * \
        model.embed_values.data[tokens, 0]
