"""Tracked-shadow rewiring of the GatedSparseMLP's edge tables a1s (drive)
and a2s (read): the gate's tracked-shadow machinery with the shared-draw
race (seam/rw_race.py) as nomination and the second-order swap test
(seam/swap_test.py) as the swap rule.

Both tables are feature rows over neuron targets. Per token, the gradient
of a would-be edge (row -> neuron n) is a product of a row factor and a
target factor, nonzero only on the token's kept neuron list (sst_fwd's
emit, <= sm_ncap neurons, ascending, sentinel-padded):

    a1 (drive):  rows = active inputs i,    row factor x_hat_i, target du_n
    a2 (read):   rows = selected outputs j, row factor dz_j,    target h_n

so the evidence kernel (kernels/cuda/sm_track.cu) and the race are the
gate's, transposed for a2 (the gradient sits on the row, the activation
on the target). Each row tracks sm_track slots: its sm_delta (or sm_d2)
live edges (mirroring a1s / a2s column for column) and shadows that
accumulate ev = sum rv tv and ev2 = sum (rv tv)^2 in every backward.

At the end of a row's phase (refresh_every steps; the gate's phase hash,
so every table refreshes a feature at the same step):
  1. the swap test: drop the least-salient live edge (no identity slot
     here) for the best significant shadow when its predicted gain per
     evidence window exceeds the edge's saliency; the new edge enters at
     -sign(G) min(the neuron's mean |g|, |G| / F) with a zeroed EdgeAdam
     first moment; the dropped id takes the shadow's slot with zero
     evidence;
  2. decay ev, ev2 by gate_ev_decay, tick the evidence age;
  3. admission (gate_rewire.admit_nominees): reservoir MAX-merged over
     ranks, tracked nominees discarded, every out-of-grace shadow with
     t < rw_worthless_t (at least gate_admit) refilled, grace
     rw_grace_steps.
Layers are batched into one refresh per table (row-parallel math).
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

HALVES = ("a1", "a2")


def halves(cfg) -> tuple:
    """The tables this file rewires: a1 and a2, or a1 alone when the MLP
    writes through the push table (cfg.mlp_out = "push"; the push table
    has its own rewiring in seam/push_mlp.py)."""
    return HALVES[:1] if getattr(cfg, "mlp_out", "read") == "push" \
        else HALVES


# each table's weight parameter
WNAME = {"a1": "g1s", "a2": "g2s"}


def table_dims(cfg, half: str) -> int:
    return cfg.sm_delta if half == "a1" else cfg.sm_d2_eff


def shim_cfg(cfg, half: str) -> SimpleNamespace:
    """The gate helpers' attribute names for one edge table."""
    from seam.gate_rewire import grace_admissions
    return SimpleNamespace(
        m=cfg.m, mlp_delta=table_dims(cfg, half), gate_track=cfg.sm_track,
        gate_admit=cfg.gate_admit, gate_ev_decay=cfg.gate_ev_decay,
        refresh_every=cfg.refresh_every,
        rw_worthless_t=cfg.rw_worthless_t,
        rw_grace_adm=grace_admissions(cfg.rw_grace_steps,
                                      max(1, cfg.refresh_every)))


@torch.no_grad()
def init_buffers(block, cfg, layer: int) -> None:
    """Per table: {half}_track [m, C] int32 (live mirror + random shadows),
    {half}_ev / _ev2 [m, C], {half}_age [m, C] fp16 (evidence age in
    refresh windows), {half}_res [m, P] int64, {half}_grace."""
    from seam.gate_rewire import sort_shadow
    nh, C, P = cfg.sm_nh_eff, cfg.sm_track, cfg.sm_res_p
    for hi, half in enumerate(halves(cfg)):
        adj = getattr(block, half + "s")
        m, D = adj.shape
        if C <= D:
            raise ValueError(f"sm_track={C} must exceed {half} fan ({D})")
        g = torch.Generator().manual_seed(cfg.seed_init * 131 + layer * 2 + hi)
        # drawn for all cfg.m rows and cut to the table's (the read table
        # under cfg.sm_read_core_rows: seam/sm_read.py), so the kept rows'
        # shadows are the untrimmed model's
        tr = torch.randint(0, nh, (max(m, cfg.m), C), generator=g,
                           dtype=torch.int32)[:m].contiguous()
        tr[:, :D] = adj.cpu()
        sort_shadow(D, tr)
        dev = adj.device
        block.register_buffer(half + "_track", tr.to(dev), persistent=True)
        block.register_buffer(half + "_ev", torch.zeros(m, C, device=dev),
                              persistent=True)
        block.register_buffer(half + "_ev2", torch.zeros(m, C, device=dev),
                              persistent=True)
        block.register_buffer(half + "_age", torch.zeros(
            m, C, dtype=torch.float16, device=dev), persistent=True)
        block.register_buffer(half + "_res", torch.zeros(
            m, P, dtype=torch.int64, device=dev), persistent=True)
        block.register_buffer(half + "_grace", torch.zeros(
            m, C, dtype=torch.uint8 if cfg.rw_grace_steps > 0 else torch.bool,
            device=dev), persistent=True)
        # the price rule's integral term, where it keeps state
        from seam import rw_price
        rw_price.init_state(block, cfg, half, nh, dev)


def race_args(cfg, step: int, layer: int, half: str, micro=None, rank=None):
    """[mode 1 (gate phases), hseed, bseed, step, R, 1]: own draw site and
    bucket family per table."""
    from seam import rw_race as rr
    site = {"a1": 3, "a2": 4}[half]
    fam = {"a1": 2, "a2": 3}[half]
    return [1, rr.draw_seed(step, layer, site, micro, rank),
            rr.bucket_seed(layer, fam), int(step),
            max(1, cfg.refresh_every), 1]


def packs(block, cfg, step: int, layer: int):
    """What the site's backward hands the kernel, per table. The race runs
    on micro-batches with index % sm_race_every == 0 (res None = evidence
    only): each bucket still ends a window holding target j with
    probability W_ij / sum W over the sampled micro-batches, an unbiased
    subsample of the full law since micro-batches are exchangeable."""
    from seam import rw_race as rr
    race_on = rr._MICRO % max(1, cfg.sm_race_every) == 0
    # the kernel's lookup of a tracked target in the token's list follows
    # cfg.sm_lookup (1 = bitmap + rank; sm_track_cuda.sm_track)
    lookup = int(getattr(cfg, "sm_lookup", "search")
                 in ("bitmap", "bitmap-fused"))
    out = {half: (getattr(block, half + "_track"),
                  getattr(block, half + "_ev"),
                  getattr(block, half + "_ev2"),
                  getattr(block, half + "_res") if race_on else None,
                  table_dims(cfg, half),
                  race_args(cfg, step, layer, half) if race_on else None,
                  lookup)
           for half in halves(cfg)}
    a = float(getattr(cfg, "rw_deg_race", 0.0) or 0.0)
    if race_on and a > 0:
        # degree-normalised nomination (race_weights): the a1 pack's 8th
        # entry, from the current wiring (cleared by every refresh)
        w = getattr(block, "_a1_racew", None)
        if w is None:
            from seam import rw_price
            w = race_weights(rw_price.indegree([block.a1s],
                                               cfg.sm_nh_eff)[0], a)
            block._a1_racew = w
        out["a1"] = out["a1"] + (w,)
    return out


@torch.no_grad()
def race_weights(cnt: torch.Tensor, a: float) -> torch.Tensor:
    """[..., n] fp32 nomination weights ((mean + 1) / (cnt + 1))^a from
    integer in-degree counts cnt [..., n] (mean over the last axis).

    DEGREE-NORMALISED NOMINATION (cfg.rw_deg_race = a > 0; the drive table
    a1 only; OFF by default, and at 0 nothing here runs). An ARCHITECTURE
    change. The race (rw_race.py) ends a window holding target n with
    probability ~ |x_hat_i du_n|; du_n is nonzero only on the token's kept
    neurons, which a neuron is in proportion to its in-degree, so hubs win
    most buckets (the nomination half of the rich-get-richer loop). With
    the weights the race sees du_n x w_n (the evidence still sees du_n:
    the swap test's G and F are unchanged), so a thin neuron that IS kept
    is nominated (mean / deg)^a times more often. Together with
    --rw-sal-floor (swap_test.decide) and the util prices without the
    significance bar as the gain / saliency scale (--rw-price-kind util
    --rw-price-beta a --rw-price-nosig --rw-price-tables a1: gain and
    saliency x ((mean + 1) / (deg + 1))^a), this is a degree-normalised
    form of the evidence.
    Rank identity (bench/rank_check.py): a function of the integer counts of
    a1s (identical on every rank); reservoirs merge by rank-MAX as before.
    Where: packs() hands the weights to accumulate_pair as the a1 pack's
    8th entry; recomputed lazily from the wiring after every refresh.
    MEASURED: the linear workspace (ws) + util 0.5 nosig + floor 1 +
    race 0.5 on a 4-layer proxy (65,536 tokens/step, 6,000
    steps), seeds 1338 / 1339, against ws alone: final val +0.030 / +0.010
    (still 0.034 / 0.032 better than the recipe without the workspace);
    the wiring is fixed -- sm_dead 0.000 (ws 0.14 / 0.11), a1 top-1%
    in-edge share 0.25 (ws 0.57 / 0.56), firing top-1% 0.28 (0.49),
    log-log slope -0.65 (ws -0.90; flatter than Zipf from the uniform
    start). The cost stays above the 0.02 bar on one seed: NOT a free
    lunch even with the dense path. Landing check: floored ~22 of 32 live
    slots per due row (the floor at the row MEAN raises most edges: F is
    skewed), the hub's race weight 0.09-0.13, the util scale re-directs
    15-86% of the swaps (rising with the profile's skew)."""
    c = cnt.double()
    mean = c.mean(-1, keepdim=True)
    return ((mean + 1.0) / (c + 1.0)).pow(float(a)).float()


_SCRATCH = {}


def _scratch(like: torch.Tensor) -> torch.Tensor:
    """A throw-away [m, C] fp32 evidence sink for the race-only launch
    (its contents are never read)."""
    key = (tuple(like.shape), str(like.device))
    t = _SCRATCH.get(key)
    if t is None:
        t = torch.zeros_like(like, dtype=torch.float32)
        _SCRATCH[key] = t
    return t


def accumulate(pk, rows, rval, tgt, tval, n_targets):
    """One table's evidence + race for a token batch (CUDA), on the
    current stream. NEGATIVE RESULT: launching both tables
    on a side stream joined by the refresh (nothing in the gradient reads
    ev / ev2 / res) measured 6.06 / 6.11 vs 6.10 / 6.12 s/step inline at
    steps 10 / 20 of nh32k-rw on 4xB200: the backward keeps the SMs full,
    so there is nothing to overlap."""
    from seam.kernels import sm_track_cuda
    trk, ev, ev2, res, D, race = pk[:6]
    sm_track_cuda.sm_track(rows, rval, tgt, tval, trk, ev, ev2, res, D,
                           n_targets, race, pk[6] if len(pk) > 6 else 0)


def accumulate_pair(pk_a, rows_a, rval_a, tval_a, pk_b, rows_b, rval_b,
                    tval_b, tgt, n_targets):
    """accumulate() for a layer's two tables (a1: the inputs, a2: the
    selected outputs), which share the target list `tgt` (the site's kept
    neurons). On calls without the race, with the bitmap lookup, both
    tables' evidence comes from ONE launch that builds the list's lookup
    once (cuda/sm_track.cu sm_ev_pair): the same fp32 products
    by the same atomics as the two calls, which SEAM_SM_EV_PAIR_REF=1 (read
    per call) or any other case makes."""
    import os
    from seam.kernels import sm_track_cuda

    if len(pk_a) > 7 and pk_a[3] is not None and pk_a[5]:
        # degree-normalised nomination (race_weights): the evidence on the
        # true du, the race on du x w in a second launch whose evidence
        # goes to a scratch sink
        trk, ev, ev2, res, D, race, lk, w = pk_a
        sm_track_cuda.sm_track(rows_a, rval_a, tgt, tval_a, trk, ev, ev2,
                               None, D, n_targets, None, lk)
        tw = tval_a.float() * w[tgt.long().clamp(0, n_targets - 1)]
        sk = _scratch(ev)
        sm_track_cuda.sm_track(rows_a, rval_a, tgt, tw, trk, sk, sk, res, D,
                               n_targets, race, lk)
        accumulate(pk_b, rows_b, rval_b, tgt, tval_b, n_targets)
        return

    def plain(pk):
        trk, ev, ev2, res, D, race = pk[:6]
        lk = pk[6] if len(pk) > 6 else 0
        return (lk == 1 and (res is None or not race or int(race[0]) == 0)
                and n_targets <= 65536)
    if (os.environ.get("SEAM_SM_EV_PAIR_REF") or not plain(pk_a)
            or not plain(pk_b) or rows_a.shape[1] > 128
            or rows_b.shape[1] > 128 or tgt.shape[1] > 4096):
        accumulate(pk_a, rows_a, rval_a, tgt, tval_a, n_targets)
        accumulate(pk_b, rows_b, rval_b, tgt, tval_b, n_targets)
        return
    ext = sm_track_cuda._load()
    ext.sm_ev_pair(tgt.contiguous(), rows_a.contiguous(),
                   rval_a.float().contiguous(), tval_a.float().contiguous(),
                   pk_a[0], pk_a[1], pk_a[2], rows_b.contiguous(),
                   rval_b.float().contiguous(), tval_b.float().contiguous(),
                   pk_b[0], pk_b[1], pk_b[2], int(n_targets))


# ---------------------------------------------------------------------------
# torch reference of the kernel (tests)
# ---------------------------------------------------------------------------

@torch.no_grad()
def track_ref(rows, rval, tgt, tval, trk, ev, ev2, res, D, n_targets, race):
    """Reference of kernels/cuda/sm_track.cu: evidence on every tracked slot
    (live and shadow) found in the token's target list, and the race into
    res (the max-pack law of rw_race.race_nominate_ref over valid
    targets)."""
    from seam.rw_race import race_nominate_ref
    N, R = rows.shape
    rows_l = rows.long()
    tr = trk[rows_l]                                          # [N, R, C]
    hit = tr[:, :, :, None] == tgt[:, None, None, :]          # [N, R, C, T]
    tv = tval.float()
    contrib = rval.float()[:, :, None, None] * tv[:, None, None, :]
    c = (contrib * hit).sum(-1)                               # [N, R, C]
    C = trk.shape[1]
    ev.view(-1).index_add_(0, (rows_l[:, :, None] * C
                               + torch.arange(C, device=trk.device))
                           .reshape(-1), c.reshape(-1))
    ev2.view(-1).index_add_(0, (rows_l[:, :, None] * C
                                + torch.arange(C, device=trk.device))
                            .reshape(-1),
                            ((contrib ** 2) * hit).sum(-1).reshape(-1))
    if res is None or not race:
        return
    valid = (tgt >= 0) & (tgt < n_targets) & (tval != 0)
    d = torch.where(valid, tv, torch.zeros_like(tv))
    tracked = hit.any(2)                                      # [N, R, T]
    race_nominate_ref(race, rows_l, rval.float(), tgt.clamp_min(0), d,
                      tracked, res)


# ---------------------------------------------------------------------------
# the drive table's in-degree: readout and cap (cfg.sm_indeg_cap)
# ---------------------------------------------------------------------------

@torch.no_grad()
def a1_indegree(blocks, nh: int) -> torch.Tensor:
    """[L, nh] int64: per layer, the number of live a1 edges into each
    neuron (the number of features that drive it; a row that names a
    neuron twice, possible at the uniform init, counts twice). The one
    counting routine of every table is rw_price.indegree (integer counts
    by index_add_, bitwise the same on every rank).
    COST at the recipe: m x sm_delta = 655,360 x 32 = 21.0M ids per layer
    (a 168 MB int64 index temporary) per call."""
    from seam import rw_price
    return rw_price.indegree([b.a1s for b in blocks], nh)


@torch.no_grad()
def indeg_cap_mask(cnt: torch.Tensor, cap: float) -> torch.Tensor:
    """[L, nh] bool: neurons whose in-degree is at or over `cap` times the
    layer's mean in-degree (edges / neurons: m x sm_delta / sm_nh, 640 at
    the recipe)."""
    mean = cnt.sum(1, keepdim=True).double() / cnt.shape[1]
    return cnt.double() >= float(cap) * mean


# ---------------------------------------------------------------------------
# refresh
# ---------------------------------------------------------------------------

@torch.no_grad()
def refresh(model, step: int, edge_opt=None, world: int = 1, stats=None):
    """One batched refresh per table over every block's due rows. Returns
    the number of edges swapped. `stats`: None, or a dict that receives one
    gate-style stats dict per table (stats["a1"], stats["a2"]); the a1
    dict also gets the in-degree readout (rw_price.profile_stats; with
    prices, every table's).

    THE IN-DEGREE CAP (cfg.sm_indeg_cap = C > 0; a1 only; OFF by default,
    and at 0 nothing below runs: the refresh is bit for bit the one
    without it). An ARCHITECTURE change, not a speedup or a fix, and not
    part of the recipe.
      What: a neuron whose in-degree (features whose live a1 row holds
      it, in its layer) is >= C x the layer's mean in-degree (m x sm_delta
      / sm_nh; 640 at the recipe) takes no new edge: (1) the swap test
      treats every shadow that targets it as not significant
      (swap_test.decide's veto), so a due row promotes its best shadow on
      an uncapped neuron or does not swap; (2) the reservoir's nominees
      that target it are discarded before admission, so they do not take
      shadow slots they could not be promoted from. Edges OUT of a capped
      neuron are dropped as always, and nothing is pruned: a neuron over
      the cap when the cap is switched on (766 of 32,768 per layer at the
      power-law init with C = 4, holding 53% of the edges) only shrinks
      by the swaps its rows make away from it.
      Why (a 26,000-step run of the recipe): a1 had collapsed
      onto hubs -- the 1,024 most-targeted neurons held 97.8% of all
      drive edges (56% at the power-law init), ~330 neurons per layer
      took 99% of the drive events, one neuron was fed by up to 450k of
      655k features, gamma_mlp had shrunk ~100x and sm_dead read 93%.
      The mechanism is rich-get-richer in the nomination and the
      evidence: a would-be edge's gradient is x_hat_i du_n, and du_n is
      nonzero only on the token's kept neuron list (the <= sm_ncap
      neurons with the largest |u|), so the race nominates, and a shadow
      earns evidence on, only neurons that are ALREADY driven and kept in
      that token -- which a neuron is in proportion to its in-degree --
      while a neuron with no input is never listed and can never be
      named again.
      Rank identity: the counts are integers taken from a1s
      itself (identical on every rank), once per refresh, BEFORE the
      refresh's swaps, and the mask is a function of them alone. All of
      a refresh's swaps are decided against those counts, so a neuron
      under the cap can pass it by at most the edges that one refresh
      adds to it (<= the due rows of its layer, m / refresh_every =
      20,480 at the recipe, x rw_max_swaps); from the next refresh on it
      is closed. The wiring still changes only here, between steps.
      Cost: a1_indegree's docstring (one count of a1s per layer per
      refresh; on steps without the cap, only at the rw_stats_every
      cadence).
      Not done: the race (kernels/cuda/sm_track.cu) still nominates
      capped neurons, so a reservoir bucket won by one is empty for that
      window (the kernel would have to skip capped targets as it skips
      tracked ones to give the bucket to the runner-up), and a
      significant shadow on a capped neuron keeps its slot.

    PRICES (cfg.rw_price_kind; seam/rw_price.py; a1, a2 and the gate
    through the same Pricer; OFF by default). The soft, shape-only form
    of the cap: an ARCHITECTURE change. MEASURED on the fast
    loop (the recipe on one H200, 524k tokens per step, 954 steps = 5e8
    tokens, seed 1338 unless said; final val, a1 top-1% share / log-log
    slope at step 928; Zipf s = 1 over 32,768 neurons is 0.58 / -1):
      4 layers   no price            4.1590  0.749 / -1.120
                 cap 4               4.1837  0.451 / -0.924
                 zipf s=1 beta=1     4.1588  0.665 / -1.066   (seed 1339:
                                     4.1817 against 4.1814)
                 zipf s=1 beta=2     4.1576  0.623 / -1.036
                 zipf s=.75 beta=1   4.1643  0.575 / -0.996
                 zipf s=1 eta=1      4.1848  0.600 / -1.030   NEGATIVE: the
                   integral winds up (3.6 nats per edge, 70% of swaps
                   stopped, swap rate 0.18 against 0.51)
                 zipf s=1 beta=1, a1 only            4.1607
                 zipf s=1 beta=1, adm + seed 4       4.1612  (no gain)
                 price_sig off, util beta=1.5        4.1780  0.595 / -0.997
      8 layers   no price 4.0488, zipf s=1 beta=1 4.0580 (0.757 / 0.664)
      NEGATIVE, stopped at step 576 (val at step 500 against 4.4068):
      the flat or near-flat targets, which stop 80-94% of the swaps
      because a priced row's other shadows are on hubs too: util
      beta=0.5 4.4533, zipf s=0 beta=1 4.4719, zipf s=.5 beta=1 4.4398.
      At 954 steps of this size val does not separate the profiles
      (everything Zipf-like is within 0.005 of no price at 4 layers) and
      no neuron dies. At 65k tokens per step (B=8, 4 layers, step
      3,600): no price 4.2537 with sm_dead 0.52 and top-1% 0.78, zipf
      s=1 beta=1 4.2507 with sm_dead 0.23 and 0.67; gamma_mlp falls the
      same in both (0.35 -> 0.006 in layer 0).
      Uniform a1 init, 4 layers, to step 576: the prices neither speed
      nor slow the growth of the profile (top-1% 0.20, one-sided or
      signed, as without).
      Rank identity: rw_price's docstring; a 2-rank run of 191 steps
      with a1, a2 and the gate priced, priced admission and seeding
      passed the step-100 sync check."""
    from seam.gate_rewire import _stat_add, admit_nominees
    from seam import rw_price
    from seam import swap_test as stt
    from seam.kernels import rows_io
    cfg = model.cfg
    blocks = [b for b in model.blocks if hasattr(b, "a1_track")]
    if not blocks:
        return 0
    R = max(1, cfg.refresh_every)
    dev = blocks[0].a1s.device
    rows = stt.due_rows(cfg.m, R, step, dev)      # (cached; no sync)
    nr = rows.numel()
    if nr == 0:
        return 0
    total = getattr(model, "_total_steps", 10000)
    scale = float(getattr(model, "_tok_scale", 1.0))
    nh = cfg.sm_nh_eff
    icap = float(getattr(cfg, "sm_indeg_cap", 0.0) or 0.0)
    ns_all = 0
    from seam import sm_read
    hv = halves(cfg)
    for hi, half in enumerate(hv):
        st = None if stats is None else stats.setdefault(half, {})
        scfg = shim_cfg(cfg, half)
        D = scfg.mlp_delta
        # cfg.sm_read_core_rows (seam/sm_read.py): the read table holds
        # rows [0, nt) only; its due rows are the prefix of each layer's
        # ascending due rows below nt, and the rest are inert rows whose
        # refresh changed nothing that is read (their virtual share of the
        # counters is added below)
        nt = getattr(blocks[0], half + "s").shape[0]
        rows_h, nr_h = rows, nr
        if nt < cfg.m:
            rows_h = stt.due_rows(nt, R, step, dev)
            nr_h = rows_h.numel()
        # the due rows of every layer's buffers in one launch each
        # (kernels/rows_io: the same bytes as torch.cat of the gathers)
        cat = lambda nm: rows_io.cat([getattr(b, half + nm) for b in blocks],
                                     rows_h)
        ev, ev2, res = cat("_ev"), cat("_ev2"), cat("_res")
        if world > 1:
            import torch.distributed as dist
            dist.all_reduce(ev, op=dist.ReduceOp.AVG)
            dist.all_reduce(ev2, op=dist.ReduceOp.AVG)
            dist.all_reduce(res, op=dist.ReduceOp.MAX)
        ev.clamp_(-1e30, 1e30); ev2.clamp_(0, 1e30)
        tr, grace = cat("_track"), cat("_grace")
        age = cat("_age").float()
        adj = rows_io.cat([getattr(b, half + "s") for b in blocks], rows_h)
        wname = WNAME[half]
        gw = rows_io.cat([getattr(b, wname).data for b in blocks], rows_h)
        # each shadow neuron's mean live |g| (the layer's whole table, and
        # the inert rows' share of it when they are not held)
        gh = [sm_read.ghost(b) if half == "a2" else None for b in blocks]
        wbs = []
        for li, b in enumerate(blocks):
            wb = stt.cached_mean_abs(b, half, getattr(b, half + "s"),
                                     getattr(b, wname).data, nh, 0, step, R,
                                     ghost=gh[li])
            # tr's slice li is this layer's _track[rows]
            wbs.append(wb[tr[li * nr_h:(li + 1) * nr_h, D:].long()])
        wbar_shadow = torch.cat(wbs)
        # the anneal coin of a row hashes its position in the full
        # [layers x due rows] list
        coin = stt.row_coin(len(blocks) * nr, step, 1 + hi, dev)
        if nr_h != nr:
            coin = coin.view(len(blocks), nr)[:, :nr_h].reshape(-1)
        allow = coin < stt.allowed(step, total, cfg.rw_swap_end)
        # the in-degree readout and cap (docstring): a1 only, counts of
        # a1s as it stands before this refresh
        # (and every table's profile readout and prices: seam/rw_price.py;
        # the counts are taken once, before the swaps, for all three)
        degr = half == "a1" and float(getattr(cfg, "rw_deg_race", 0.0)
                                      or 0.0) > 0
        pr = rw_price.Pricer(cfg, half, blocks,
                             [getattr(b, half + "s") for b in blocks], nh,
                             nr_h, stats=st,
                             need_cnt=half == "a1" and (icap > 0 or degr),
                             extra_cnt=(torch.stack([g[1] for g in gh])
                                        if gh[0] is not None else None))
        capped = lay = None
        if half == "a1" and icap > 0:
            capped = indeg_cap_mask(pr.cnt, icap).reshape(-1)
            _stat_add(st, "icap_neurons", capped.sum())
            # row r of the gathered tables belongs to layer r // nr
            lay = (torch.arange(len(blocks) * nr, device=dev)
                   // nr)[:, None] * nh
        def _veto():
            return (None if capped is None
                    else capped[lay + tr[:, D:].long()])
        ns = 0
        for rep in range(max(1, int(cfg.rw_max_swaps))):
            do, drop, grow, w_new = stt.decide(
                ev, ev2, age, gw.abs(), wbar_shadow, D=D, world=world,
                scale=scale, t0=cfg.rw_t0, trial=cfg.rw_trial, allow=allow,
                stats=st, count_rows=rep == 0,
                veto=_veto(),
                price=(None if not pr.active
                       else (pr.at(tr[:, :D]), pr.at(tr[:, D:]))),
                price_sig=bool(cfg.rw_price_sig),
                sal_floor=(float(getattr(cfg, "rw_sal_floor", 0.0) or 0.0)
                           if half == "a1" else 0.0))
            # Host sync (one per table per step, with gate_rewire's: 3).
            # Measured, step 25 of the recipe on one B200: the
            # whole rewire step is 785 launches, GPU busy 27.7 ms, host
            # 31.5 ms, 5 syncs (these 3, _nom_stats on admission steps, and
            # due_rows' cache fill in the first refresh_every steps), so
            # removing every sync can win at most the ~4-6 ms of
            # host / GPU non-overlap per step (~0.3%). Not done: a
            # sync-free form needs swap_slots / zero_at to take a padded
            # row list (nonzero_static) or a row mask.
            sr = do.nonzero(as_tuple=True)[0]
            nsr = int(sr.numel())
            if not nsr:
                break
            ns += nsr
            _, new_ids = stt.swap_slots(tr, ev, ev2, age, sr, drop, grow)
            d_ = drop[sr, None]
            a = adj[sr]; a.scatter_(1, d_, new_ids.to(a.dtype)); adj[sr] = a
            g = gw[sr]; g.scatter_(1, d_, w_new[sr, None].to(g.dtype))
            gw[sr] = g
            if edge_opt is not None:
                # the dropped slots' momentum zeroed, every layer in one
                # launch (kernels/rows_io.zero_at; was one masked select,
                # host sync and scatter per layer)
                rows_io.zero_at([edge_opt.mom[len(hv) * li + hi]
                                 for li in range(len(blocks))], rows_h, sr,
                                drop)
        _stat_add(st, "swaps", ns)
        if degr:
            if st is not None:
                # the race weight of the most-targeted neuron (min over
                # layers; 1 = no hub is down-weighted)
                st["racew_top"] = race_weights(
                    pr.cnt, cfg.rw_deg_race).min().double()
            for b in blocks:
                b._a1_racew = None      # the wiring changes below
        stt.decay(ev, ev2, age, cfg.gate_ev_decay)
        if capped is not None:
            # nominees into capped neurons are discarded (an empty
            # reservoir slot is 0: kernels/nominate.unpack_reservoir)
            nid = (res & ((1 << 30) - 1)).clamp_max(nh - 1)
            refused = (res > 0) & capped[lay + nid]
            _stat_add(st, "adm_refused", refused.sum())
            res.masked_fill_(refused, 0)
        pr.refuse(res, tr[:, :D], step, 1 + hi, st)
        pr.seed(res, step, 1 + hi, st)
        admit_nominees(tr, ev, ev2, res, grace, scfg, rows=None, stats=st,
                       age=age)
        if st is not None and nr_h != nr:
            # the inert rows' share of the counters, exactly what testing
            # and admitting them added (no significant shadow, no swap, no
            # nominee; every shadow at t = 0)
            nv = len(blocks) * (nr - nr_h)
            nsh = nv * (tr.shape[1] - D)
            for k, v in (("test_rows", nv), ("adm_rows", nv),
                         ("sh_slots", nsh), ("sh_t_lt1", nsh),
                         ("sh_t_eq0", nsh)):
                _stat_add(st, k, v)
        put = lambda nm, src: rows_io.put(
            [getattr(b, half + nm) for b in blocks], rows_h, src)
        put("s", adj)
        rows_io.put([getattr(b, wname).data for b in blocks], rows_h, gw)
        put("_track", tr)
        put("_ev", ev)
        put("_ev2", ev2)
        put("_age", age.to(getattr(blocks[0], half + "_age").dtype))
        put("_res", res)
        put("_grace", grace)
        ns_all += ns
    return ns_all
