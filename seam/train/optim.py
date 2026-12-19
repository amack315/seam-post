"""Optimizers.

  * MasterAdamW -- AdamW over fp32 master copies for every DENSE parameter
    (embedding values, W_U, W_V, gains, gammas, the decay head). betas
    (0.9, 0.95), eps 1e-8, weight decay 0.1 on W_U. Grad clip 1.0
    global. Stepping is CHUNKED
    (~1 GiB of params per fused-AdamW call) with transient fp32 grad casts.
  * EdgeAdam -- the optimizer for every SPARSE EDGE TABLE ([rows, D] weights
    paired with a [rows, D] int32 adjacency): the GatedSparseMLP's g1s/g2s
    and attention's g_q/g_k. Second moment factored over the edge's
    endpoints, per-edge momentum on the activation clock.
  * The gate G (gadj) is stepped by model._gate_rewire_step with its own
    Adam, because the refresh zeroes swapped slots' moments in place.

bf16 params train against fp32 master weights (bf16 ulp at |w|~0.03 is
~1e-4, larger than typical updates). lr: cosine to 10% of peak.
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist

DECAY_SUFFIXES = ("w_u",)
EDGE_TABLES = ("g1s", "g2s")          # GatedSparseMLP edge tables (EdgeAdam)
QK_TABLES = ("g_q", "g_k", "wq_g")   # attention selection gains (EdgeAdam)

_CHUNK_NUMEL = 250_000_000  # fp32 transient grads per chunk: ~1 GiB


def param_groups(model: torch.nn.Module, weight_decay: float = 0.1,
                 exclude: tuple = ()):
    """(decay, no_decay) groups over every parameter not in `exclude`, minus
    the gate G: gadj steps OUTSIDE this optimizer (model._gate_rewire_step).
    MasterAdamW copies fp32 masters over params every step, which would
    silently revert the refresh's in-place slot swaps, and per-slot moment
    zeroing needs moments this class cannot address. gadj also stays out of
    zero_grad, which keeps its DDP-all-reduced grad alive until rewire_step
    runs."""
    decay, no_decay, emb = [], [], []
    # cfg.embed_lr_mult != 1: the embedding values in a group of their own
    # (appended last, so every other parameter keeps its state key)
    mult = float(getattr(getattr(model, "cfg", None), "embed_lr_mult", 1.0)
                 or 1.0)
    for name, p in model.named_parameters():
        leaf = name.split(".")[-1]
        if leaf in exclude or leaf == "gadj":
            continue
        if leaf == "embed_values" and mult != 1.0:
            emb.append(p)
            continue
        (decay if leaf in DECAY_SUFFIXES else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if emb:
        groups.append({"params": emb, "weight_decay": 0.0, "lr_mult": mult})
    return groups


def lr_at(step: int, peak: float, warmup: int, total: int) -> float:
    """Linear warmup, then a cosine to 10% of peak. Every optimizer routes
    through here; the gate lr follows via the model's _lr_ratio."""
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(total - warmup, 1)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * min(t, 1.0))))  # cosine to 10%


class MasterAdamW:
    """AdamW over fp32 master copies of (possibly bf16) params."""

    def __init__(self, model, peak_lr, warmup, total_steps, weight_decay=0.1,
                 betas=(0.9, 0.95), eps=1e-8, exclude: tuple = ()):
        self.model_params, self.masters = [], []
        # chunks preserve the flat (decay..., no_decay...) order, so a param's
        # position in self.masters is its state key in the checkpoint — same
        # indexing the old single-optimizer format used
        self._chunks = []  # (model_params, masters, global_indices, opt)
        for g in param_groups(model, weight_decay, exclude=exclude):
            cp, cm, cg, budget = [], [], [], 0
            for p in g["params"]:
                mp = p.detach().float().clone()
                cg.append(len(self.masters))
                self.model_params.append(p)
                self.masters.append(mp)
                cp.append(p)
                cm.append(mp)
                budget += p.numel()
                if budget >= _CHUNK_NUMEL:
                    self._push_chunk(cp, cm, cg, g["weight_decay"],
                                     peak_lr, betas, eps,
                                     g.get("lr_mult", 1.0))
                    cp, cm, cg, budget = [], [], [], 0
            if cp:
                self._push_chunk(cp, cm, cg, g["weight_decay"],
                                 peak_lr, betas, eps,
                                 g.get("lr_mult", 1.0))
        self.peak_lr, self.warmup, self.total = peak_lr, warmup, total_steps

    def _push_chunk(self, ps, ms, gidx, weight_decay, lr, betas, eps,
                    lr_mult=1.0):
        group = [{"params": ms, "weight_decay": weight_decay,
                  "lr_mult": lr_mult}]
        try:    # fused AdamW: one kernel per all-fp32-CUDA chunk
            opt = torch.optim.AdamW(group, lr=lr, betas=betas, eps=eps,
                                    fused=True)
        except (RuntimeError, ValueError):
            opt = torch.optim.AdamW(group, lr=lr, betas=betas, eps=eps)
        self._chunks.append((list(ps), list(ms), list(gidx), opt))

    def step(self, step_idx: int) -> float:
        lr = lr_at(step_idx, self.peak_lr, self.warmup, self.total)
        with torch.no_grad():
            for ps, ms, _, opt in self._chunks:
                for g in opt.param_groups:
                    g["lr"] = lr * g.get("lr_mult", 1.0)
                for mp, p in zip(ms, ps):
                    mp.grad = p.grad.float()
                opt.step()
                for mp in ms:       # transient: freed before the next chunk
                    mp.grad = None
                torch._foreach_copy_(ps, ms)
        return lr

    def _find(self, param):
        for ps, ms, _, opt in self._chunks:
            for mp, p in zip(ms, ps):
                if p is param:
                    return mp, opt
        raise KeyError("parameter is not in this optimizer")

    @torch.no_grad()
    def poke(self, param, value, changed=None):
        """Overwrite `param` (its fp32 master too: step() copies masters
        over the params) and zero the Adam moments where `changed`."""
        mp, opt = self._find(param)
        mp.copy_(value.to(mp.dtype))
        param.data.copy_(mp)
        st = opt.state.get(mp)
        if st and changed is not None and "exp_avg" in st:
            st["exp_avg"][changed] = 0
            st["exp_avg_sq"][changed] = 0

    @torch.no_grad()
    def clamp_min_(self, param, lo: float):
        mp, _ = self._find(param)
        mp.clamp_(min=lo)
        param.data.copy_(mp)

    def zero_grad(self):
        for p in self.model_params:
            p.grad = None

    def clip_(self, max_norm: float) -> float:
        return torch.nn.utils.clip_grad_norm_(self.model_params, max_norm).item()

    def state_dict(self):
        # flat format, keys = position in self.masters: identical to the old
        # single-optimizer checkpoints
        state, pgroups = {}, []
        for _, _, gidx, opt in self._chunks:
            sd = opt.state_dict()
            for li, gi in enumerate(gidx):
                if li in sd["state"]:
                    state[gi] = sd["state"][li]
            pg = dict(sd["param_groups"][0])
            pg["params"] = list(gidx)
            pgroups.append(pg)
        return {"opt": {"state": state, "param_groups": pgroups},
                "masters": self.masters}

    def load_state_dict(self, sd):
        flat = sd["opt"]["state"]
        for _, _, gidx, opt in self._chunks:
            osd = opt.state_dict()
            osd["state"] = {li: flat[gi] for li, gi in enumerate(gidx)
                            if gi in flat}
            opt.load_state_dict(osd)
        for m, saved in zip(self.masters, sd["masters"]):
            m.copy_(saved)



def rank_mean_(tensors) -> None:
    """In place: average each tensor across ranks with ONE all_reduce
    (every rank gets the same bits). Every rank must pass the same shapes
    in the same order. No-op without a process group."""
    if not tensors or not (dist.is_available() and dist.is_initialized()):
        return
    if dist.get_world_size() == 1:
        return
    flat = torch.cat([t.reshape(-1) for t in tensors])
    dist.all_reduce(flat)                 # SUM: every backend (gloo too)
    flat /= dist.get_world_size()
    o = 0
    for t in tensors:
        n = t.numel()
        t.copy_(flat[o:o + n].view_as(t))
        o += n


class _ClipStats:
    """EdgeAdam.upd_stats entry of the fused path: (max |update|, clipped
    fraction) as 0-dim tensors, formed when read (at log steps) from the
    kernel's [max as fp32 bits, clipped count] buffer; equal to the torch
    chain's (a.amax(), (a > clip).float().mean()). Valid until the table's
    next update, like the chain's pair."""

    def __init__(self, buf, numel):
        self.buf, self.numel = buf, numel

    def __getitem__(self, i):
        if i == 0:
            return self.buf.view(torch.float32)[0]
        if i == 1:
            return self.buf[1].float() / self.numel
        raise IndexError(i)

    def __iter__(self):
        return iter((self[0], self[1]))


class EdgeAdam:
    """Node-factored Adam for EDGE tables: the
    GatedSparseMLP's g1s/g2s and attention's g_q/g_k.

    An edge weight g[i -> n] gets gradient x_i * delta_n only on steps where
    source i fires AND target n is selected, so per-coordinate Adam variance
    decays to ~0 between visits and each update degenerates to lr*sign(g).
    A row x column factorization of v (v = R[row] * Cn[col], right for a
    dense row-sparse [m, H] matrix) does not apply: a slot column of an
    edge table is not a shared coordinate. The graph version, by
    separability of
    E[(x_i delta_n)^2] ~ E[x_i^2] E[delta_n^2]:

        v_hat[i -> n] = R_src[i] * C_tgt[n] / G

    R_src[i]  EMA of mean g^2 over row i's edges, ticked when i fires
    C_tgt[n]  EMA of mean g^2 over n's in-edges, ticked when n is hit
    G         EMA of the global mean g^2 (the Adafactor normalizer:
              R_i ~ r_i * cbar, C_n ~ c_n * rbar, rbar*cbar ~ G)
    Per-edge first moment (cheap: the tables are MB, not GB), ticked on the
    activation clock. Bias correction: R by the row's visit count, C by the
    target's, m by the row's (no trust ramp).

    A re-wired edge inherits R_i * C_n at birth -- the pooled prior --
    which is what resolves the zero-vs-inherit moment dilemma;
    `zero_slots` clears only its first moment.

    RANKS: C's per-target sum is a scatter over the fired rows' edges; an
    fp32 index_add_ sums in atomic order, which differs per rank, so every
    rank's C (and from there every edge update) differed in the last bits
    from the first full step on -- found by the in-training sync check
    (train/sync_check.py; every table, every layer, step 0). The
    per-target sums of all tables are averaged across ranks in ONE
    all_reduce per full step (NCCL hands every rank the same bits): ~4 B
    per target (56 MB/step at recipe size, against the gradient
    all-reduce), chosen over a sort-based deterministic segment sum (a
    radix sort of every table's edges per step) and over exact integer
    sums (g^2 spans too many decades for fixed point).

    Params are fp32 and updated in place (no masters). Weight decay 0 (edge
    weights were no_decay under MasterAdamW). Grad clipping does not cover
    these params; updates are self-normalized.

    ON CUDA the row update runs as kernels (seam/kernels/cuda/edge_adam.cu,
    bit-identical to the torch chain below, which stays as the CPU path and
    the reference: SEAM_EDGE_ADAM_REF=1): the chain issued ~60 launches per
    table per full step and ~45 per table per tier micro-step for tensors
    of a few thousand rows, 87 ms per full step and 150 ms per step of tier
    micro-steps at 24 layers.
    """

    def __init__(self, tables, peak_lr, warmup, total_steps,
                 betas=(0.9, 0.95), eps=1e-8, upd_clip: float = 0.0,
                 short_rows: int | None = None):
        # tables: list of (param [R, D] fp32, adj [R, D] int32 buffer, n_targets)
        self.tables = [(p, adj, int(nt)) for p, adj, nt in tables]
        # short_rows: the row count of the tables that hold only a prefix
        # of the row ids the tier lists name (the read table under
        # cfg.sm_read_core_rows, seam/sm_read.py; step_rows), or None
        self._short = None if short_rows is None else int(short_rows)
        if self._short is not None:
            assert any(p.shape[0] == self._short for p, _, _ in self.tables)
        # upd_clip > 0: clamp each edge's normalized update m_hat / sqrt(v_hat)
        # to +-upd_clip (Adafactor-style update clipping). The factored v_hat
        # is a separable PRIOR (R_src * C_tgt / G), not the edge's own second
        # moment, so unlike per-coordinate Adam the ratio is unbounded: an
        # edge whose gradient far exceeds its row x target prior (a rare
        # target, a heavy-tailed per-token gradient scale) steps many lr at
        # once. Off (0) by default; the recipe uses 5 (--edge-upd-clip).
        self.upd_clip = float(upd_clip)
        self.upd_stats = [None] * len(self.tables)   # (max ratio, clipped frac)
        for p, adj, _ in self.tables:
            assert p.shape == adj.shape, (p.shape, adj.shape)
        self.peak_lr, self.warmup, self.total = peak_lr, warmup, total_steps
        self.b1, self.b2, self.eps = betas[0], betas[1], eps
        self.mom = [torch.zeros_like(p) for p, _, _ in self.tables]
        self.R = [torch.zeros(p.shape[0], device=p.device) for p, _, _ in self.tables]
        self.C = [torch.zeros(nt, device=p.device) for p, _, nt in self.tables]
        self.n_src = [torch.zeros(p.shape[0], device=p.device) for p, _, _ in self.tables]
        self.n_tgt = [torch.zeros(nt, device=p.device) for p, _, nt in self.tables]
        self.G = [torch.zeros((), device=p.device) for p, _, _ in self.tables]
        self.t = 0
        # per table: [max |update| as fp32 bits, clipped count] (the fused
        # path's update-clip statistics; see _ClipStats)
        self._stat = None

    def _kern(self):
        """cuda/edge_adam.cu's functions when every table is an fp32 CUDA
        table with int32 wiring, else None (the torch chain)."""
        p0 = self.tables[0][0]
        if not (p0.is_cuda and all(p.dtype == torch.float32
                                   and a.dtype == torch.int32
                                   and p.is_contiguous() and a.is_contiguous()
                                   for p, a, _ in self.tables)):
            return None
        from seam.kernels import edge_adam_ext
        ext = edge_adam_ext.ext()
        if ext is not None and self._stat is None:
            # the bias corrections 1 - beta^max(n, 1) for every visit count
            # n < N, by torch's own pow (the kernels index them: device powf
            # differs from torch's pow in the last bit); N is where both
            # have reached exactly 1, which they keep for every larger n
            import math
            N = 2 + int(math.log(1e-12) / math.log(max(self.b1, self.b2)))
            if N > (1 << 22):
                return None                       # betas too close to 1
            n = torch.arange(N, device=p0.device).float().clamp_min(1)
            l1, l2 = 1 - self.b1 ** n, 1 - self.b2 ** n
            if float(l1[-1]) != 1.0 or float(l2[-1]) != 1.0:
                return None
            self._lut = (l1.contiguous(), l2.contiguous())
            # per table [max |update| as fp32 bits, clipped count]: rows of
            # one buffer, so a micro-step zeroes them all in one launch
            self._stat_buf = torch.zeros(len(self.tables), 2,
                                         dtype=torch.int32, device=p0.device)
            self._stat = list(self._stat_buf.unbind(0))
            self._ar = {}
        return ext

    def _arange(self, n, device):
        """Cached arange(n) (the fired rows of a table whose every row
        fired)."""
        a = self._ar.get(n)
        if a is None:
            a = self._ar[n] = torch.arange(n, device=device)
        return a

    @property
    def params(self):
        return [p for p, _, _ in self.tables]

    def _v_hat(self, k, R_F, n_F, adj_F):
        """Bias-corrected factored second moment of the rows whose R and
        visit counts are R_F / n_F (edges adj_F). Before the first full
        step (G == 0) falls back to the row scale."""
        b2 = self.b2
        R_hat = R_F / (1 - b2 ** n_F.clamp_min(1))
        C_hat = (self.C[k] / (1 - b2 ** self.n_tgt[k].clamp_min(1)))[adj_F.long()]
        G_hat = self.G[k] / (1 - b2 ** self.t)
        full = R_hat.unsqueeze(1) * C_hat / G_hat.clamp_min(1e-30)
        # the G == 0 fallback selected ON THE GPU: `if float(G) <= 0` read
        # G back to the host once per table per call (72 syncs per full
        # step and per tier micro-step at 24 layers). Same values: the
        # branch not taken is computed and dropped.
        return torch.where(self.G[k] <= 0, R_hat.unsqueeze(1), full)

    @torch.no_grad()
    def _update_rows(self, k, F, gF, lr, update_targets: bool, s_n=None,
                     adj_F=None, all_fired: bool = False):
        """Activation-clocked Adam step on rows F of table k with grads gF.
        Row statistics (R, n_src, mom) always tick; target statistics (C,
        n_tgt) and the global normalizer G tick only on the full step
        (`update_targets`): in micro-steps the target statistics stay
        frozen, so a 4x row cadence does not shrink their EMA horizon. `s_n`: the
        per-target sum of g^2 over the fired edges, precomputed (and
        rank-averaged) by `step`. `adj_F`: adj[F] if the caller has it.
        `all_fired`: every row of F has a nonzero gradient (the full step
        selects F by exactly that), so the fired mask and its selects are
        skipped: where(True, a, b) is a.

        Each of the rows' R, visit count and momentum is gathered ONCE and
        the ticked values are reused for v_hat and m_hat (they were
        re-gathered from the tables after each write: 14 row gathers per
        table per call). F must not repeat a row (it never does: nonzero's
        output, or the tiers' disjoint row lists)."""
        p, adj, nt = self.tables[k]
        b1, b2 = self.b1, self.b2
        if adj_F is None:
            adj_F = adj[F]
        g2 = gF * gF
        R_F = self.R[k][F]
        mom_F = self.mom[k][F]
        if all_fired:
            fired = None
            n_F = self.n_src[k][F] + 1.0
            R_F = b2 * R_F + (1 - b2) * g2.mean(1)
            mom_F = b1 * mom_F + (1 - b1) * gF
        else:
            fired = (gF != 0).any(dim=1)
            n_F = self.n_src[k][F] + fired.float()
            R_F = torch.where(fired, b2 * R_F + (1 - b2) * g2.mean(1), R_F)
            mom_F = torch.where(fired.unsqueeze(1),
                                b1 * mom_F + (1 - b1) * gF, mom_F)
        self.n_src[k][F] = n_F
        self.R[k][F] = R_F
        if update_targets:
            tgt = adj_F.reshape(-1)
            if s_n is None:
                s_n = self._target_sum(tgt.long(), g2, nt)
            # in-edge counts of the fired rows per target, and the hit
            # targets' EMA, WITHOUT a host round trip: bincount reads its
            # input's min / max back (2 syncs) and nonzero its count (1), 3
            # per table per step. Integer index_add_ counts exactly; the
            # update is the same arithmetic on every hit target, selected by
            # a mask instead of an index list (0 / 0 on the others is
            # dropped by the where).
            c_i = torch.zeros(nt, dtype=torch.int32, device=tgt.device)
            c_i.index_add_(0, tgt, torch.ones(
                1, dtype=torch.int32, device=tgt.device).expand(tgt.numel()))
            c_n = c_i.float()
            hit = c_i > 0
            self.n_tgt[k] += hit
            self.C[k].copy_(torch.where(
                hit, b2 * self.C[k] + (1 - b2) * (s_n / c_n), self.C[k]))
            self.G[k] = b2 * self.G[k] + (1 - b2) * g2.mean()
        self.mom[k][F] = mom_F
        v_hat = self._v_hat(k, R_F, n_F, adj_F)
        m_hat = mom_F / (1 - b1 ** n_F.clamp_min(1)).unsqueeze(1)
        upd = m_hat / (v_hat.sqrt() + self.eps)
        if fired is not None:
            upd = torch.where(fired.unsqueeze(1), upd, torch.zeros_like(upd))
        if self.upd_clip > 0:
            a = upd.abs()
            self.upd_stats[k] = (a.amax(), (a > self.upd_clip).float().mean())
            upd = upd.clamp(-self.upd_clip, self.upd_clip)
        p[F] -= lr * upd.to(p.dtype)

    @staticmethod
    def _target_sum(tgt, g2, nt):
        return torch.zeros(nt, device=g2.device).index_add_(
            0, tgt, g2.reshape(-1))

    @torch.no_grad()
    def step(self, step_idx: int) -> float:
        lr = lr_at(step_idx, self.peak_lr, self.warmup, self.total)
        self.t += 1
        # The fired rows of every table with ONE host round trip (all the
        # counts in one read-back) instead of one per table: nonzero() has
        # to tell the host how many rows it found, nonzero_static is told.
        live = []
        for k, (p, adj, nt) in enumerate(self.tables):
            if p.grad is None:
                continue
            live.append((k, p.grad.float()))
            p.grad = None
        work = []
        ext = self._kern() if live else None
        if live:
            if ext is None:
                fl = [(g != 0).any(dim=1) for _, g in live]
                ns = torch.stack([f.sum() for f in fl]).tolist()
            else:
                # the same flags and counts, one launch per table
                # (cuda/edge_adam.cu ea_fired)
                live = [(k, g.contiguous()) for k, g in live]
                fl, cnt = ext.ea_fired([g for _, g in live])
                ns = cnt.tolist()
            for (k, g), f, n in zip(live, fl, ns):
                if n:
                    _, adj, nt = self.tables[k]
                    if ext is not None and n == g.shape[0]:
                        # every row fired (the usual case at 65k tokens x
                        # 8 micro-batches): the fired rows are the table
                        F, gF = self._arange(n, g.device), g
                    else:
                        F = torch.nonzero_static(f, size=n).squeeze(1)
                        gF = g[F]
                    if ext is None:
                        aF = adj[F]
                        tgt = aF.reshape(-1).long()
                        work.append((k, F, gF,
                                     self._target_sum(tgt, gF * gF, nt), aF))
                        continue
                    # fused: the targets' g^2 sums and in-edge counts in
                    # one pass over the fired edges; the two means stay
                    # torch reductions (their summation order is torch's)
                    g2 = gF * gF
                    c_i = torch.zeros(nt, dtype=torch.int32, device=g.device)
                    if "_target_sum" in self.__dict__:
                        # a caller's own sum (tests: an exact fp64 one)
                        s_n = self._target_sum(adj[F].reshape(-1).long(), g2,
                                               nt)
                        ext.ea_targets(adj, F, g2, None, c_i)
                    else:
                        s_n = torch.zeros(nt, device=g.device)
                        ext.ea_targets(adj, F, g2, s_n, c_i)
                    work.append((k, F, gF, s_n,
                                 (g2.mean(1), g2.mean().reshape(1), c_i)))
        del live
        rank_mean_([w[3] for w in work])
        g_den = 1 - self.b2 ** self.t
        for k, F, gF, s_n, aux in work:
            if ext is None:
                self._update_rows(k, F, gF, lr, update_targets=True, s_n=s_n,
                                  adj_F=aux, all_fired=True)
                continue
            p, adj, nt = self.tables[k]
            g2m, gm, c_i = aux
            ext.ea_tick(self.C[k], self.n_tgt[k], s_n, c_i,
                        self.G[k].view(1), gm, self.b2)
            ext.ea_rows(p.data, adj, self.mom[k], self.R[k], self.n_src[k],
                        self.C[k], self.n_tgt[k], self.G[k].view(1), F,
                        gF.contiguous(), g2m, self._stat[k], *self._lut, lr,
                        self.b1, self.b2, self.eps, self.upd_clip, g_den,
                        True)
            if self.upd_clip > 0:
                self.upd_stats[k] = _ClipStats(self._stat[k],
                                               gF.shape[0] * gF.shape[1])
        return lr

    def short_rows(self):
        """The row count of the short tables (constructor), or None."""
        return self._short

    @torch.no_grad()
    def step_rows(self, rows, step_idx, substep=1, g_override=None,
                  lr_mult=1.0, rows_short=None):
        """Frequency-tiered MICRO-STEP (train/tiers.py contract):
        step ONLY `rows` of every table on their currently-accumulated grads
        (or `g_override`, the h8 tail accumulator), then zero those grad rows.
        Magnitude guard: returns False, applies nothing
        and leaves grads intact when max|g| is not < 1e6 (NaN included).

        Tables of short_rows() rows (the read table on core rows) step
        `rows_short`, the entries of `rows` below their row
        count (computed here, one host sync, when not given), and their
        g_override slices are over those rows. The rows of `rows` past a
        short table's end are the rows it no longer holds, which had a
        zero gradient and so never changed (seam/sm_read.py): the guard's
        max |g| and every update are the same."""
        lr = lr_at(step_idx, self.peak_lr, self.warmup, self.total) * lr_mult
        ns = self.short_rows()
        if ns is not None:
            if rows_short is None:
                rows_short = rows[rows < ns]
            return self._step_rows_split(rows, rows_short, ns, g_override,
                                         lr)
        ext = self._kern()
        if ext is not None:
            # every table's rows in two calls (cuda/edge_adam.cu ea_slices,
            # ea_step_rows): the same guard, the same update, to the bit
            if g_override is None and any(p.grad is None
                                          for p, _, _ in self.tables):
                return False
            if g_override is not None:
                slices, g2s, mx = ext.ea_slices(list(g_override), None)
            else:
                slices, g2s, mx = ext.ea_slices(
                    [p.grad for p, _, _ in self.tables], rows)
            # max |g| arrives as fp32 bits (a NaN stays a NaN)
            if not bool(mx.view(torch.float32)[0] < 1e6):
                return False
            clip = self.upd_clip
            ext.ea_step_rows(
                [p.data for p, _, _ in self.tables],
                [a for _, a, _ in self.tables], self.mom, self.R, self.n_src,
                self.C, self.n_tgt, [g.view(1) for g in self.G], rows, slices,
                g2s, self._stat if clip > 0 else [],
                self._stat_buf if clip > 0 else None,
                [] if g_override is not None
                else [p.grad for p, _, _ in self.tables], *self._lut,
                lr, self.b1, self.b2, self.eps, clip, 1 - self.b2 ** self.t)
            if clip > 0:
                for k, (p, _, _) in enumerate(self.tables):
                    self.upd_stats[k] = _ClipStats(self._stat[k],
                                                   rows.numel() * p.shape[1])
            return True
        slices = []
        mx = None
        for k, (p, adj, nt) in enumerate(self.tables):
            if p.grad is None and g_override is None:
                return False
            gs = (g_override[k] if g_override is not None
                  else p.grad.index_select(0, rows)).float().contiguous()
            slices.append(gs)
            m_ = gs.abs().amax()
            mx = m_ if mx is None else torch.maximum(mx, m_)
        if not bool(mx < 1e6):
            return False
        for k, (p, adj, nt) in enumerate(self.tables):
            self._update_rows(k, rows, slices[k], lr, update_targets=False)
            if g_override is None:
                p.grad.index_fill_(0, rows, 0)   # no host scalar upload
        return True

    @torch.no_grad()
    def _step_rows_split(self, rows, rows_short, ns, g_override, lr):
        """step_rows over two row lists: the full-length tables on `rows`,
        the ns-row tables on `rows_short`; one guard over both."""
        K = len(self.tables)
        grp = [[k for k in range(K) if self.tables[k][0].shape[0] != ns],
               [k for k in range(K) if self.tables[k][0].shape[0] == ns]]
        rws = [rows, rows_short]
        # an optimizer whose tables are ALL short (or all full) has an empty
        # group: skipped (the fused path's ea_slices refuses an empty list;
        # W_Q under head attention and the push table under --push-tiers
        # are all-short)
        keep = [i for i in range(2) if grp[i]]
        grp, rws = [grp[i] for i in keep], [rws[i] for i in keep]
        if g_override is None and any(p.grad is None
                                      for p, _, _ in self.tables):
            return False
        ext = self._kern()
        if ext is None:
            slices = [None] * K
            mx = None
            for ks, r in zip(grp, rws):
                for k in ks:
                    p = self.tables[k][0]
                    gs = (g_override[k] if g_override is not None
                          else p.grad.index_select(0, r)).float() \
                        .contiguous()
                    slices[k] = gs
                    m_ = gs.abs().amax() if gs.numel() else \
                        gs.new_zeros(())
                    mx = m_ if mx is None else torch.maximum(mx, m_)
            if not bool(mx < 1e6):
                return False
            for ks, r in zip(grp, rws):
                for k in ks:
                    p = self.tables[k][0]
                    self._update_rows(k, r, slices[k], lr,
                                      update_targets=False)
                    if g_override is None:
                        p.grad.index_fill_(0, r, 0)
            return True
        parts, mx = [], None
        for ks, r in zip(grp, rws):
            if g_override is not None:
                sl, g2, m_ = ext.ea_slices([g_override[k] for k in ks], None)
            else:
                sl, g2, m_ = ext.ea_slices(
                    [self.tables[k][0].grad for k in ks], r)
            parts.append((sl, g2))
            # fp32 bits of non-negative values (NaN above +inf): the
            # integer max is the float max, as in one ea_slices call
            mx = m_ if mx is None else torch.maximum(mx, m_)
        if not bool(mx.view(torch.float32)[0] < 1e6):
            return False
        clip = self.upd_clip
        for (ks, r), (sl, g2) in zip(zip(grp, rws), parts):
            pick = lambda xs: [xs[k] for k in ks]
            ext.ea_step_rows(
                [self.tables[k][0].data for k in ks],
                [self.tables[k][1] for k in ks], pick(self.mom),
                pick(self.R), pick(self.n_src), pick(self.C),
                pick(self.n_tgt), [self.G[k].view(1) for k in ks], r, sl,
                g2, pick(self._stat) if clip > 0 else [], None,
                [] if g_override is not None
                else [self.tables[k][0].grad for k in ks], *self._lut,
                lr, self.b1, self.b2, self.eps, clip, 1 - self.b2 ** self.t)
        if clip > 0:
            # the clipped share over the whole row list, as unsplit (the
            # dropped rows' zero updates were never clipped)
            for k, (p, _, _) in enumerate(self.tables):
                self.upd_stats[k] = _ClipStats(self._stat[k],
                                               rows.numel() * p.shape[1])
        return True

    @torch.no_grad()
    def zero_slots(self, param, rows, cols):
        """Re-wired edge: forget its first moment only (v is node-pooled)."""
        for k, (p, _, _) in enumerate(self.tables):
            if p is param:
                self.mom[k].index_put_((rows, cols), self.mom[k].new_zeros(()))
                return True
        return False

    def zero_grad(self):
        for p, _, _ in self.tables:
            p.grad = None

    def state_dict(self):
        return {"mom": self.mom, "R": self.R, "C": self.C, "n_src": self.n_src,
                "n_tgt": self.n_tgt, "G": self.G, "t": self.t}

    def load_state_dict(self, sd):
        """Row state (mom, R, n_src) of a table with fewer rows than the
        checkpoint's -- the read table under cfg.sm_read_core_rows loading
        an m-row checkpoint -- keeps the first rows after checking the
        rest were never stepped; more rows are zero-padded
        (seam/sm_read.py)."""
        from seam.sm_read import resize_rows
        for name in ("mom", "R", "C", "n_src", "n_tgt", "G"):
            for k, (dst, src) in enumerate(zip(getattr(self, name),
                                               sd[name])):
                if name in ("mom", "R", "n_src") and src.dim() \
                        and src.shape[0] != dst.shape[0]:
                    src = resize_rows(src, dst.shape[0], f"{name}[{k}]")
                dst.copy_(src.to(dst.device))
        self.t = int(sd["t"])

