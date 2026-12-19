"""The push MLP (cfg.mlp_out = "push"; --mlp-out push; part of the training
recipe).

WHAT. The gated sparse MLP's read table (a2s / g2s: one row per OUTPUT
feature, each reading sm_d2 neurons) is replaced by a PUSH table per layer:
one row per NEURON, push_c slots, each a core target id and a weight

    push_b [sm_nh, C] int32   (targets, < m_write)
    push_w [sm_nh, C] fp32    (EdgeAdam like g2s; its own instance, rows =
                               neurons, so not on the feature-row tiers)

Every kept neuron n (the drive and the neuron cap are unchanged: top
sm_ncap by max(u, 0), h = GELU(u)) writes push_w[n, s] h_n onto
push_b[n, s]; z_j is what lands on j. With p_j the gate score:

    key_j = p_j + beta z_j          (z = the pushes only; detached)
    candidates = gate candidates  U  pushed targets with key > 0
    selection  = top K_out by max(key, 0), equal keys by ascending id
                 (non-representative duplicate gate slots key -1, pushed
                 targets with key <= 0 are not candidates)
    y_j = res_j + p_j (gamma_p + gamma_mlp z_j) + beta z_j
                 z_j here also holds the workspace term <R_j, q>
    an output is an exact zero unless key_j > 0 and y_j > 0.

beta is one scalar per layer (Block.push_beta; a Parameter under
cfg.push_beta_learn, clamped to >= push_beta_floor after every step,
its optimizer's fp32 master included (clamp_beta, called by train.py
right after opt.step), else a buffer). beta >= 0 always (config check):
then a pushed-only target can only enter with z_j > 0, which is what the
fast path's proposal step relies on.

BETA = 0 NESTS THE READ TABLE. With a static beta of 0 (not learned, init
0) the key is p, the selection is today's (the fused site runs the same
gate_fwd), and on the selected outputs z_j is a sum over (neuron, output)
edges: a push table and the read table holding the same edges give the
same model. tests/test_push_mlp.py checks it on the fp64 oracle (a random
push table against its transpose padded to a fixed read width: values and
the gradients of x, gains, gate, drive and edge weights).

HOW (torch, on the site's sparse lists; kernels/gated_sparse_mlp.py
_SparseMLP2 with `push`):
  * pull_plan / pull_fwd / pull_bwd: z at the selected outputs from the
    INVERSE push table (targets -> edges, a stable argsort of the 131k
    edge ids, rebuilt per call): each selected (token, j) expands into the
    edges into j, each edge's neuron is looked up in the token's kept list
    by one global searchsorted over token * (nh + 1) + neuron keys (the
    kept lists are ascending and sentinel-padded, so the flattened keys are
    sorted). Work ~ selected outputs x their in-degree, not kept neurons x
    C. The backward reuses the hits: d push_w and d h are index_adds.
  * select_general (beta not statically 0): the gate's candidates and
    scores by the oracle's sort-based gate_scores (fp32); z at every gate
    candidate by pull_plan (exact); pushed-only PROPOSALS from each
    token's largest single pushes, their z then summed exactly
    (push_aggregate: an approximation of the oracle's rule, its docstring
    says when it is exact; push_aggregate_exact is the exact dense-scratch
    form, 30x the read table's site cost, kept as its reference). With
    beta >= 0 a pushed-only target needs z > 0 to enter.

FAST PATH (CUDA, the default; kernels/push_ops.py + cuda/push_ops.cu;
SEAM_PUSH_REF=1 keeps the torch pieces above, which are its reference):
pull_fwd / pull_bwd take, per token, either a walk of a CSR of the
inverse push table (cached until push_b is written; work ~ the selected
outputs' in-degree) or the push-side lookup (each kept neuron's C slots
searched in the selected list; work ~ kept x C), whichever visits fewer
edges -- in training the in-degree grows (rewiring piles pushes onto
popular outputs) and the push side takes over; the beta > 0 selection is
one CTA per token (gate scores and
pushes summed per distinct target over two id bitmaps, fixed-point sums,
a radix select of the top k_out). Same selections, values and gradients
at fp32 rounding (tests/test_push_ops.py, tests/push_gpu_checks.py).
Measured per stage in kernels/push_ops.py.

SWITCHED ROLES (cfg.push_switch, --push-switch 1; an experimental option,
not the recipe: the ReLU half proposes and the other half is linear; beta
must be the static 0). The neurons select and give the linear term, the gate
multiplies:

    s_j   = the gate's identity-slot votes landing on j (slot 0 of every
            input row: gadj[i, 0] x_hat_i; an attention row's slot 0 is
            its core id), 0 when no input votes for itself onto j
    key_j = z_push_j + lam s_j    (detached; lam = cfg.push_switch_lam;
                                   the gate's other slots do NOT enter)
    candidates = the self-voted ids (key clamped at 0) U pushed ids with
                 z > 0; top K_out by key, equal keys by ascending id
    y_j = res_j + z_j (gamma_p + gamma_mlp p_j)
                 p_j = the gate's FULL score at j (0 if no slot votes j);
                 z_j also holds the workspace term (selection: pushes only);
                 gamma_p plays the learned linear coefficient g_z (same
                 parameter, same init)
    an output is an exact zero unless key_j > 0 and y_j > 0.

Gradients: dL/dz_j = dL/dy_j (gamma_p + gamma_mlp p_j), dL/dp_j = dL/dy_j
gamma_mlp z_j, so the push table's evidence (h_n dL/dz_j, accumulate
below) and the gate's (x_hat_i dL/dp_j, gate_bwd) are the switched ones
with no change to either evidence path. Selection by select_switch (torch:
push_aggregate_exact at the self-voted ids + pushed-only proposals; the
beta kernel is never used). KNOWN RISK: a target no push reaches is never
selected unless it is already in the stream, so neither table sees
evidence for it (discovery only through the shadows' race on selected
outputs). Readouts sw_new (nonzero outputs with no self vote) and
sw_selfdom (lam s > z_push).

REWIRING (refresh below; the a1s / a2s machinery transposed). Rows =
neurons (plus one dummy row nh that the kept lists' sentinel points at),
2C tracked slots (C live + C shadows), targets = core ids. Evidence of a
slot (n -> j): sum over tokens of h_n dL/dz_j for j selected (dL/dz_j =
dL/dy_j (gamma_mlp p_j + beta) on nonzero outputs, else 0) -- the
gradient its weight would get, shadows as if at weight 0. Nomination: the
shared-draw race of cuda/sm_track.cu with rows = kept neurons (two
launches of <= 128 rows), targets = the selected outputs scored by
|h_n dz_j|, on the micro-batches sm_race_every says, the a2 table's draw
site and bucket family (there is no a2 table in push mode). The swap
test, grace, decay, admission and anneal are swap_test.decide /
gate_rewire.admit_nominees unchanged. Rank identity (bench/rank_check.py):
ev / ev2 rank-averaged and reservoirs rank-MAXed before any decision (as
sm_rewire), the install cap from mean_abs_by_target's exact sums, the
anneal coin a hash of (row, step); the wiring changes only in refresh.

STARTING WIRING (init_tables / tie_gate).
  drivers: neuron n's C targets are drawn uniformly without replacement
    from the distinct core features whose a1s row holds n; neurons with
    fewer than C such features fill the rest with uniform core ids;
    weights N(0, 1 / C) (g2s's init).
  tied: neuron n of layer l gets a preferred free id f(n, l) (a hash of
    (layer, n) into [embed_n_ids, m_write); collisions allowed); slot 0 =
    f(n, l) at weight push_w0 (default 1 / sqrt(C)), slots 1.. as drivers.
    In the GATE, every row k (core and attention rows) gets in its slots
    1..T (T = push_tie_slots) votes for f(n) of the T neurons k drives
    MOST STRONGLY (largest |g1s|; the recipe's drive width 32 exceeds
    the gate's 7 free slots), weight push_tie_lambda x g1s[k, s]. A vote
    whose id is already in the row keeps the row's own draw. Nothing is
    frozen.

READOUTS (model._sm_diag_layer, log cadence; tie_rate every
push_tie_every steps): beta; push_hit = share of the kept neurons' push
mass sum |push_w h| that lands on selected outputs; push_only = share of
the nonzero outputs with p_j <= 0 (entered by pushes); pref_share (tied)
= share of nonzero outputs that are a preferred id of one of the token's
kept neurons; tie_rate = share of drive edges k -> n whose gate row
votes for one of n's push targets.

In the code: Block._init_sparse / _mlp_sparse (seam/reference/block.py),
the oracle seam/reference/gated_sparse_mlp.py (push_b / push_w / beta),
the fused site kernels/gated_sparse_mlp.py (`push`), model.rewire_step
(refresh, beta floor, readouts), train.py (flags, the push EdgeAdam).
"""

from __future__ import annotations

import math

import os

import torch

_M32 = 0xFFFFFFFF


def _mix(x: torch.Tensor) -> torch.Tensor:
    """lowbias32 on int64 tensors holding 32-bit values."""
    x = x & _M32
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & _M32
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & _M32
    return x ^ (x >> 16)


def out_ids(cfg) -> int:
    """The id space the MLP writes (core ids under head attention)."""
    return int(cfg.m_write)


def free_range(cfg) -> tuple:
    hi = out_ids(cfg)
    lo = int(getattr(cfg, "embed_n_ids", 0) or 0)
    if not 0 < lo < hi:
        lo = 0
    return lo, hi


def preferred_ids(cfg, layer: int, nh: int) -> torch.Tensor:
    """[nh] int32: f(n, layer), a hash of (layer, n) into the free ids
    [embed_n_ids, m_write) (all of [0, m_write) without embedded ids)."""
    lo, hi = free_range(cfg)
    n = torch.arange(nh, dtype=torch.int64)
    h = _mix(_mix(torch.full_like(n, (layer * 0x9E3779B9 + 0x51F15E) & _M32))
             ^ ((n * 0x85EBCA6B + 0x27D4EB2F) & _M32))
    return (lo + h % (hi - lo)).to(torch.int32)


@torch.no_grad()
def driver_targets(a1: torch.Tensor, m_out: int, nh: int, width: int,
                   g: torch.Generator) -> torch.Tensor:
    """[nh, width] int32: per neuron, `width` distinct feature ids < m_out
    drawn uniformly from the rows of a1 that hold it; short rows filled
    with uniform ids in [0, m_out)."""
    D = a1.shape[1]
    rows = torch.arange(min(m_out, a1.shape[0]), dtype=torch.int64)
    n = a1[:rows.numel()].long().reshape(-1)
    k = rows[:, None].expand(-1, D).reshape(-1)
    key = torch.unique(n * m_out + k)                     # distinct (n, k)
    nu, ku = key // m_out, key % m_out
    r = torch.rand(nu.numel(), generator=g, dtype=torch.float64)
    o = torch.argsort(r)
    o = o[torch.argsort(nu[o], stable=True)]             # by n, random within
    nu, ku = nu[o], ku[o]
    cnt = torch.zeros(nh, dtype=torch.int64).index_add_(
        0, nu, torch.ones_like(nu))
    start = torch.cumsum(cnt, 0) - cnt
    rank = torch.arange(nu.numel()) - start[nu]
    out = torch.randint(0, m_out, (nh, width), generator=g,
                        dtype=torch.int64)
    keep = rank < width
    out[nu[keep], rank[keep]] = ku[keep]
    return out.to(torch.int32)


@torch.no_grad()
def init_tables(cfg, layer: int, a1: torch.Tensor):
    """(push_b [nh, C] int32, push_w [nh, C] fp32, pref [nh] int32 or None)
    at init (module docstring, STARTING WIRING). Drawn from a generator of
    their own (seed_init, layer), so every other table is drawn exactly as
    in the read-table model."""
    nh, C = cfg.sm_nh_eff, cfg.push_c
    g = torch.Generator().manual_seed(cfg.seed_init * 6271 + 911 + layer)
    m_out = out_ids(cfg)
    w = torch.randn(nh, C, generator=g) / math.sqrt(C)
    if cfg.push_init == "tied":
        pref = preferred_ids(cfg, layer, nh)
        b = torch.empty(nh, C, dtype=torch.int32)
        b[:, 0] = pref
        if C > 1:
            b[:, 1:] = _free_only(cfg, driver_targets(a1, m_out, nh, C - 1, g), g)
        w[:, 0] = cfg.push_w0 or 1.0 / math.sqrt(C)
        return b, w.float(), pref
    b = _free_only(cfg, driver_targets(a1, m_out, nh, C, g), g)
    if getattr(cfg, "free_home_push", False):
        # cfg.free_home_push: starting targets from the layer's home set
        from seam.init import home_ids, pool_redraw
        b = pool_redraw(b.clone(), home_ids(cfg, layer), g, first=0)
    return b, w.float(), None


def _free_only(cfg, b: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """cfg.push_free_only: push targets below embed_n_ids (token / category
    ids) are redrawn uniformly among the free ids [embed_n_ids, m_out)."""
    if not getattr(cfg, "push_free_only", False):
        return b
    lo, hi = int(cfg.embed_n_ids), out_ids(cfg)
    bad = b.long() < lo
    if bad.any():
        b = b.clone()
        b[bad] = torch.randint(lo, hi, (int(bad.sum()),), generator=g,
                               dtype=torch.int64).to(b.dtype)
    return b


@torch.no_grad()
def tie_gate(cfg, adj: torch.Tensor, gadj: torch.Tensor, a1: torch.Tensor,
             g1: torch.Tensor, pref: torch.Tensor) -> None:
    """In place on the gate table (adj / gadj [m, Dg]): slots 1..T of row k
    vote for pref[n] of the T neurons k drives most strongly (largest
    |g1s|), weight push_tie_lambda x g1s; a vote whose id the row already
    holds keeps the row's own draw (module docstring)."""
    Dg = adj.shape[1]
    T = min(int(cfg.push_tie_slots), Dg - 1, a1.shape[1])
    if T <= 0:
        return
    sel = g1.abs().topk(T, dim=1).indices                 # [m, T]
    nsel = a1.long().gather(1, sel)
    f = pref.long()[nsel]                                  # [m, T]
    wv = float(cfg.push_tie_lambda) * g1.gather(1, sel)
    ar = torch.arange(Dg)
    for s in range(1, T + 1):
        c = f[:, s - 1]
        dup = ((adj.long() == c[:, None]) & (ar != s)[None]).any(1)
        ok = ~dup
        adj[ok, s] = c[ok].to(adj.dtype)
        gadj[ok, s] = wv[ok, s - 1].to(gadj.dtype)


# ---------------------------------------------------------------------------
# rewiring buffers, evidence, refresh
# ---------------------------------------------------------------------------

@torch.no_grad()
def init_buffers(block, cfg, layer: int) -> None:
    """push_track [nh + 1, 2C] int32 (live mirror of push_b + random
    shadow targets, sorted shadows; row nh is the kept lists' sentinel,
    never refreshed), push_ev / _ev2 [nh + 1, 2C], push_age fp16,
    push_res [nh + 1, sm_res_p] int64, push_grace."""
    from seam.gate_rewire import sort_shadow
    nh, C, P = cfg.sm_nh_eff, cfg.push_c, cfg.sm_res_p
    CT = 2 * C
    g = torch.Generator().manual_seed(cfg.seed_init * 131 + layer * 2 + 77)
    tr = torch.randint(0, out_ids(cfg), (nh + 1, CT), generator=g,
                       dtype=torch.int32)
    tr[:nh, :C] = block.push_b.cpu()
    nE = int(getattr(cfg, "embed_n_ids", 0) or 0)
    if getattr(cfg, "push_free_only", False) and nE:
        # cfg.push_free_only: the starting shadows are free ids too (they
        # could never be promoted; drawn from all ids they held up to 44%
        # of the shadow slots). Row nh, the sentinel, is left as drawn.
        from seam.init import free_redraw, home_ids, pool_redraw
        if getattr(cfg, "free_home_push", False):
            pool_redraw(tr[:nh], home_ids(cfg, layer), g, first=C)
        else:
            free_redraw(tr[:nh], nE, out_ids(cfg), g, first=C)
    sort_shadow(C, tr)
    dev = block.push_b.device
    block.register_buffer("push_track", tr.to(dev), persistent=True)
    for nm in ("push_ev", "push_ev2"):
        block.register_buffer(nm, torch.zeros(nh + 1, CT, device=dev),
                              persistent=True)
    block.register_buffer("push_age", torch.zeros(
        nh + 1, CT, dtype=torch.float16, device=dev), persistent=True)
    block.register_buffer("push_res", torch.zeros(
        nh + 1, P, dtype=torch.int64, device=dev), persistent=True)
    block.register_buffer("push_grace", torch.zeros(
        nh + 1, CT, dtype=torch.uint8 if cfg.rw_grace_steps > 0
        else torch.bool, device=dev), persistent=True)
    from seam import rw_price
    rw_price.init_state(block, cfg, "push", out_ids(cfg), dev)


def pack(block, cfg, step: int, layer: int):
    """The push table's evidence pack for the site's backward:
    (track, ev, ev2, res or None, C, race args or None, lookup)."""
    from seam import rw_race as rr
    from seam.sm_rewire import race_args
    race_on = rr._MICRO % max(1, cfg.sm_race_every) == 0
    return (block.push_track, block.push_ev, block.push_ev2,
            block.push_res if race_on else None, cfg.push_c,
            race_args(cfg, step, layer, "a2") if race_on else None,
            int(out_ids(cfg) <= 65536 and getattr(cfg, "sm_lookup", "search")
                in ("bitmap", "bitmap-fused")),
            step)


ROWS_PER_CALL = 128          # cuda/sm_track.cu ST_MAXR

_TRK_CSR: dict = {}


@torch.no_grad()
def track_csr(trk: torch.Tensor, m_out: int, step: int):
    """(order [rows * CT] int32: tracked slot ids sorted by target, stable;
    start [m_out + 1] int32) of a push track table, rebuilt once per
    (table, step): the track changes only between steps (rank
    identity), so a step key cannot go stale whatever writes it. Ids outside
    [0, m_out) go to an extra bin that no output reads."""
    key = trk.data_ptr()
    hit = _TRK_CSR.get(key)
    if hit is not None and hit[0] == step and hit[3] is trk:
        return hit[1], hit[2]
    tb = trk.reshape(-1).long()
    tb = torch.where((tb >= 0) & (tb < m_out), tb, torch.full_like(tb, m_out))
    order = torch.argsort(tb, stable=True).to(torch.int32)
    cnt = torch.zeros(m_out + 1, dtype=torch.int64, device=tb.device) \
        .index_add_(0, tb, torch.ones_like(tb))
    start = torch.zeros(m_out + 2, dtype=torch.int64, device=tb.device)
    torch.cumsum(cnt, 0, out=start[1:])
    start = start[:m_out + 1].to(torch.int32).contiguous()
    if len(_TRK_CSR) > 64:
        _TRK_CSR.clear()
    _TRK_CSR[key] = (step, order.contiguous(), start, trk)
    return order, start


@torch.no_grad()
def accumulate(pk, nidx, h, oi, dz, m_out: int) -> None:
    """Evidence + race of the push table for one token batch: rows = the
    kept neurons (sentinel id nh = the dummy row), row factor h; targets =
    the selected outputs (ascending), target factor dz (0 on zero
    outputs). CUDA: cuda/sm_track.cu in launches of <= 128 rows (each
    row's evidence and race only see its own row); CPU: the torch
    reference sm_rewire.track_ref."""
    trk, ev, ev2, res, D, race = pk[:6]
    lk = pk[6] if len(pk) > 6 else 0
    KN = nidx.shape[1]
    oi32 = oi.to(torch.int32).contiguous()
    dzf = dz.float().contiguous()
    if res is None and trk.is_cuda and len(pk) > 7 and pk[7] is not None \
            and not os.environ.get("SEAM_PUSH_EV_REF"):
        # no race on this micro-batch: the evidence through the inverse
        # tracked table (kernels/cuda/push_ops.cu push_ev_csr; the same
        # products by the same atomics as sm_track below, which
        # SEAM_PUSH_EV_REF=1 keeps).
        from seam.kernels import push_ops
        if push_ops.enabled(trk):
            order, start = track_csr(trk, m_out, pk[7])
            push_ops._load().push_ev_csr(
                oi32, dzf, nidx.to(torch.int32).contiguous(),
                h.float().contiguous(), order, start, ev, ev2, int(m_out))
            return
    for a in range(0, KN, ROWS_PER_CALL):
        b = min(KN, a + ROWS_PER_CALL)
        rows = nidx[:, a:b].to(torch.int32).contiguous()
        rv = h[:, a:b].float().contiguous()
        if trk.is_cuda:
            from seam.kernels import sm_track_cuda
            sm_track_cuda.sm_track(rows, rv, oi32, dzf, trk, ev, ev2, res, D,
                                   m_out, race, lk)
        else:
            from seam.sm_rewire import track_ref
            track_ref(rows, rv, oi32, dzf, trk, ev, ev2, res, D, m_out, race)


def _scfg(cfg):
    from types import SimpleNamespace
    from seam.gate_rewire import grace_admissions
    return SimpleNamespace(
        m=cfg.sm_nh_eff, mlp_delta=cfg.push_c, gate_track=2 * cfg.push_c,
        gate_admit=cfg.gate_admit, gate_ev_decay=cfg.gate_ev_decay,
        refresh_every=cfg.refresh_every, rw_worthless_t=cfg.rw_worthless_t,
        rw_grace_adm=grace_admissions(cfg.rw_grace_steps,
                                      max(1, cfg.refresh_every)))


@torch.no_grad()
def refresh(model, step: int, edge_opt=None, world: int = 1, stats=None):
    """The push table's refresh, every block's due rows (neurons) in one
    batch: rank-reduce, swap test, swap, decay, admission (sm_rewire.refresh
    for one table, rows = neurons). Returns the number of edges swapped.
    edge_opt: the push EdgeAdam (one table per layer, mom[layer])."""
    from seam.gate_rewire import admit_nominees
    from seam import swap_test as stt
    from seam.kernels import rows_io
    cfg = model.cfg
    blocks = [b for b in model.blocks if hasattr(b, "push_track")]
    if not blocks:
        return 0
    R = max(1, cfg.refresh_every)
    nh, C = cfg.sm_nh_eff, cfg.push_c
    dev = blocks[0].push_b.device
    rows = stt.due_rows(nh, R, step, dev)
    nr = rows.numel()
    if nr == 0:
        return 0
    total = getattr(model, "_total_steps", 10000)
    scale = float(getattr(model, "_tok_scale", 1.0))
    st = None if stats is None else stats.setdefault("push", {})
    cat = lambda nm: torch.cat([getattr(b, nm)[rows] for b in blocks])
    ev, ev2, res = cat("push_ev"), cat("push_ev2"), cat("push_res")
    if world > 1:
        import torch.distributed as dist
        dist.all_reduce(ev, op=dist.ReduceOp.AVG)
        dist.all_reduce(ev2, op=dist.ReduceOp.AVG)
        dist.all_reduce(res, op=dist.ReduceOp.MAX)
    ev.clamp_(-1e30, 1e30)
    ev2.clamp_(0, 1e30)
    nE_ = int(getattr(cfg, "embed_n_ids", 0) or 0)
    if getattr(cfg, "push_free_only", False) and nE_:
        # cfg.push_free_only: nominees on token / category ids are discarded
        # before admission (an empty bucket is 0), after the rank MAX, so
        # every rank discards the same ones: no shadow slot is spent on a
        # target the veto below would never let in (gate: the same filter
        # under cfg.gate_free_only, model._gate_rewire_step)
        res.masked_fill_((res > 0) & ((res & ((1 << 30) - 1)) < nE_), 0)
    tr, grace = cat("push_track"), cat("push_grace")
    age = cat("push_age").float()
    adj = torch.cat([b.push_b[rows] for b in blocks])
    gw = torch.cat([b.push_w.data[rows] for b in blocks])
    m_out = out_ids(cfg)
    wbs = []
    for li, b in enumerate(blocks):
        wb = stt.cached_mean_abs(b, "push", b.push_b, b.push_w.data, m_out,
                                 0, step, R)
        wbs.append(wb[tr[li * nr:(li + 1) * nr, C:].long()])
    wbar_shadow = torch.cat(wbs)
    coin = stt.row_coin(len(blocks) * nr, step, 7, dev)
    allow = coin < stt.allowed(step, total, cfg.rw_swap_end)
    # The push targets' in-degree (edges from neurons into each core id,
    # per layer) and, with "push" in cfg.rw_price_tables, the prices that
    # bias the swap test toward a Zipf / flat profile: the same rule as the
    # other tables (seam/rw_price.py), table name "push", targets = the
    # m_out core ids. WHY: push rewiring piles neurons onto
    # popular outputs (step time 2x the read table at 6 layers); the
    # profile is logged as push_rw/indeg_* (top1pct, slope, zero, max_x)
    # whenever stats are collected. Counts before this refresh's swaps.
    from seam import rw_price
    icap = int(getattr(cfg, "push_indeg_cap", 0) or 0)
    # cfg.push_price_kind: prices on THIS table only, whatever kind the
    # global rw_price_kind gives a1 / gate (a shallow copy of cfg with the
    # kind and table list overridden; no integral state).
    pcfg = cfg
    pk = str(getattr(cfg, "push_price_kind", "") or "")
    if pk:
        import copy
        pcfg = copy.copy(cfg)
        pcfg.rw_price_kind, pcfg.rw_price_tables = pk, "push"
        pcfg.rw_price_eta = 0.0
    pr = rw_price.Pricer(pcfg, "push", blocks, [b.push_b for b in blocks],
                         m_out, nr, stats=st, need_cnt=icap > 0)
    # HARD IN-DEGREE CAP (cfg.push_indeg_cap): a shadow onto a
    # target that already holds icap push edges in its layer is vetoed
    # (swap_test.decide veto=), counts from before this refresh's swaps,
    # so one refresh can overshoot by its own swaps into the same target.
    veto = None
    if icap > 0:
        capped = (pr.cnt >= icap).reshape(-1)
        lay = (torch.arange(len(blocks) * nr, device=dev)
               // nr)[:, None] * m_out
        veto = capped[lay + tr[:, C:].long()]
    fo = bool(getattr(cfg, "push_free_only", False))
    nE = int(getattr(cfg, "embed_n_ids", 0) or 0)
    if fo:
        # cfg.push_free_only: shadows on token / category ids are never
        # promoted
        fv = tr[:, C:].long() < nE
        veto = fv if veto is None else (veto | fv)
    ns = 0
    for rep in range(max(1, int(cfg.rw_max_swaps))):
        do, drop, grow, w_new = stt.decide(
            ev, ev2, age, gw.abs(), wbar_shadow, D=C, world=world,
            scale=scale, t0=cfg.rw_t0, trial=cfg.rw_trial, allow=allow,
            stats=st, count_rows=rep == 0, veto=veto,
            price=(None if not pr.active
                   else (pr.at(tr[:, :C]), pr.at(tr[:, C:]))),
            price_sig=bool(cfg.rw_price_sig))
        if icap > 0:
            # STRICT cap: rows of this pass that would swap
            # into the same target are admitted in row order only while
            # the target has room (icap - its live count, counts updated
            # pass by pass), so no target ever exceeds icap through
            # rewiring. Integer, order-fixed: rank-identical.
            ri = torch.arange(do.numel(), device=dev)
            cflat = pr.cnt.view(-1)
            newt = (lay[:, 0] + tr[ri, grow.long()].long())
            oldt = (lay[:, 0] + tr[ri, drop.long()].long())
            cand = do.clone()
            key = torch.where(cand, newt, torch.full_like(newt, -1))
            order = torch.argsort(key * do.numel() + ri, stable=True)
            ks = key[order]
            first = torch.ones_like(ks, dtype=torch.bool)
            first[1:] = ks[1:] != ks[:-1]
            pos = torch.arange(ks.numel(), device=dev)
            start = torch.cummax(torch.where(first, pos, torch.zeros_like(pos)),
                                 0).values
            rank = torch.empty_like(pos)
            rank[order] = pos - start
            room = (icap - cflat[newt.clamp_min(0)]).clamp_min(0)
            do = cand & (rank < room)
            if st is not None:
                _stat_add_cap = st.setdefault("cap_refused", 0)
                st["cap_refused"] = _stat_add_cap + int((cand & ~do).sum())
            cflat.index_add_(0, newt[do], torch.ones_like(newt[do]))
            cflat.index_add_(0, oldt[do], -torch.ones_like(oldt[do]))
        sr = do.nonzero(as_tuple=True)[0]
        nsr = int(sr.numel())
        if not nsr:
            break
        ns += nsr
        _, new_ids = stt.swap_slots(tr, ev, ev2, age, sr, drop, grow)
        if icap > 0:
            capped = (pr.cnt >= icap).reshape(-1)
            veto = capped[lay + tr[:, C:].long()]
        if fo:
            fv = tr[:, C:].long() < nE
            veto = fv if veto is None else (veto | fv)
        d_ = drop[sr, None]
        a = adj[sr]
        a.scatter_(1, d_, new_ids.to(a.dtype))
        adj[sr] = a
        g_ = gw[sr]
        g_.scatter_(1, d_, w_new[sr, None].to(g_.dtype))
        gw[sr] = g_
        if edge_opt is not None:
            rows_io.zero_at([edge_opt.mom[li] for li in range(len(blocks))],
                            rows, sr, drop)
    if st is not None:
        from seam.gate_rewire import _stat_add
        _stat_add(st, "swaps", ns)
    stt.decay(ev, ev2, age, cfg.gate_ev_decay)
    admit_nominees(tr, ev, ev2, res, grace, _scfg(cfg), rows=None, stats=st,
                   age=age)
    for li, b in enumerate(blocks):
        sl = slice(li * nr, (li + 1) * nr)
        b.push_b[rows] = adj[sl]
        b.push_w.data[rows] = gw[sl]
        b.push_track[rows] = tr[sl]
        b.push_ev[rows] = ev[sl]
        b.push_ev2[rows] = ev2[sl]
        b.push_age[rows] = age[sl].to(b.push_age.dtype)
        b.push_res[rows] = res[sl]
        b.push_grace[rows] = grace[sl]
    return ns


@torch.no_grad()
def clamp_beta(model, opt=None) -> None:
    """cfg.push_beta_learn: beta >= push_beta_floor after every step (the
    same op on every rank: rank identity). opt: the optimizer that steps beta;
    when it keeps an fp32 master copy (train.optim.MasterAdamW: step()
    copies the masters over the params) the floor must go into the master,
    through its clamp_min_ -- train.py calls this right after opt.step().

    BUG FIXED: only model.rewire_step called this, without the
    optimizer, so the floor was written to the param alone and the next
    opt.step() copied the unclamped master back over it. Per step: the
    step wrote the drifting master into the param, the log readout
    (model._sm_diag_layer, before the clamp) read that, then the param was
    clamped, so the forwards ran AT the floor while the master drifted on
    below it with no bound (run ws-push-tied-b-1e9-L6-d8: floor 0.0722,
    logged sm_beta 0.035 by step 1840 = the master): once the gradient
    turned, beta had to climb back through the drift before it could rise
    above the floor. Now the master is clamped right after the step and
    the readout sees the clamped value (tests/test_push_mlp.py
    test_beta_floor_master)."""
    cfg = model.cfg
    if not (getattr(cfg, "mlp_out", "read") == "push"
            and cfg.push_beta_learn):
        return
    lo = float(cfg.push_beta_floor)
    for b in model.blocks:
        if opt is not None and hasattr(opt, "clamp_min_"):
            opt.clamp_min_(b.push_beta, lo)
        else:
            b.push_beta.data.clamp_(min=lo)


# ---------------------------------------------------------------------------
# the site's torch pieces
# ---------------------------------------------------------------------------

@torch.no_grad()
def pull_plan(oi: torch.Tensor, nidx: torch.Tensor, push_b: torch.Tensor,
              n_h: int, m_out: int):
    """The (selected output, edge, kept neuron) triples behind z at the
    selected outputs: (q [E] index into oi.reshape(-1), e [E] index into
    push_b.reshape(-1), pos [E] index into nidx.reshape(-1)). oi [N, KO]
    ascending per row (duplicates: the last of a run gets the edges).

    Two forms, picked per call by the work each needs (the same triples,
    in another order): PULL (below: each query expands into the edges of
    the inverse table, ~ sum of the queries' in-degree) or PUSH
    (pull_plan_push: every kept neuron's C pushes looked up in the
    token's query list, ~ kept x C), when the in-degree of the queried
    targets has grown past KN x C per query row (MEASURED: in
    the L4 smoke the gate candidates' expansion reached 2.1e9 entries
    and an OOM by step 120: rewiring gathers push rows onto popular
    outputs). Host syncs: the expansion's size and the hit count."""
    N, KO = oi.shape
    KN = nidx.shape[1]
    C = push_b.shape[1]
    dev = oi.device
    tb = push_b.reshape(-1).long()
    order = torch.argsort(tb, stable=True)
    cnt = torch.zeros(m_out + 1, dtype=torch.int64, device=dev) \
        .index_add_(0, tb, torch.ones_like(tb))
    start = torch.cumsum(cnt, 0) - cnt
    j = oi.reshape(-1).long().clamp(0, m_out)
    deg = cnt[j]
    tot = int(deg.sum())
    if tot == 0:
        z = torch.zeros(0, dtype=torch.int64, device=dev)
        return z, z, z
    if tot > N * KN * C or tot > PULL_MAX:
        return pull_plan_push(oi, nidx, push_b, n_h)
    if KO > 1 and bool((oi[:, 1:] == oi[:, :-1]).any()):
        # a run of equal queries: only its last member takes the edges
        # (pull_plan_push's convention)
        last = torch.ones_like(oi, dtype=torch.bool)
        last[:, :-1] = oi[:, 1:] != oi[:, :-1]
        deg = deg * last.reshape(-1)
        tot = int(deg.sum())
        if tot == 0:
            z = torch.zeros(0, dtype=torch.int64, device=dev)
            return z, z, z
    q = torch.repeat_interleave(torch.arange(N * KO, device=dev), deg,
                                output_size=tot)
    first = torch.cumsum(deg, 0) - deg
    off = torch.arange(tot, device=dev) - first[q]
    e = order[start[j][q] + off]
    n = e // C
    t = q // KO
    kf = (torch.arange(N, device=dev)[:, None] * (n_h + 1)
          + nidx.long().clamp(max=n_h)).reshape(-1)
    key = t * (n_h + 1) + n
    pos = torch.searchsorted(kf, key).clamp_(max=kf.numel() - 1)
    hit = (kf[pos] == key).nonzero(as_tuple=True)[0]
    return q[hit], e[hit], pos[hit]


PULL_MAX = 1 << 28           # pull_plan: the largest expansion it makes
PUSH_CHUNK = 4096            # pull_plan_push: tokens per chunk


@torch.no_grad()
def pull_plan_push(oi: torch.Tensor, nidx: torch.Tensor,
                   push_b: torch.Tensor, n_h: int):
    """pull_plan from the push side: each live kept neuron's C targets
    searched (right side) in the token's ascending query list oi; a hit
    is a triple. Chunked over tokens."""
    N, KO = oi.shape
    KN = nidx.shape[1]
    C = push_b.shape[1]
    dev = oi.device
    qs, es, ps = [], [], []
    pbl = push_b.long()
    for a in range(0, N, PUSH_CHUNK):
        b = min(N, a + PUSH_CHUNK)
        n_ = b - a
        nl = nidx[a:b].long()
        live = nl < n_h
        nc = nl.clamp(max=n_h - 1)
        tb = pbl[nc].reshape(n_, KN * C)
        qo = oi[a:b].long().contiguous()
        p = torch.searchsorted(qo, tb, right=True) - 1
        hit = (p >= 0) & (qo.gather(1, p.clamp_min(0)) == tb) \
            & live.repeat_interleave(C, dim=1)
        r, c = hit.nonzero(as_tuple=True)
        qs.append((r + a) * KO + p[r, c])
        es.append(nc[r, c // C] * C + c % C)
        ps.append((r + a) * KN + c // C)
    return torch.cat(qs), torch.cat(es), torch.cat(ps)


def pull_fwd(plan, push_w: torch.Tensor, h: torch.Tensor, n_out: int,
             dtype=torch.float32) -> torch.Tensor:
    """z [n_out] (= N * KO, flat) from a pull_plan: sum over hits of
    push_w[e] h[pos] (no autograd)."""
    q, e, pos = plan
    z = torch.zeros(n_out, dtype=dtype, device=h.device)
    if q.numel():
        z.index_add_(0, q, (push_w.detach().reshape(-1).to(dtype)[e]
                            * h.detach().reshape(-1).to(dtype)[pos]))
    return z


def pull_bwd(plan, push_w: torch.Tensor, h: torch.Tensor, dz: torch.Tensor):
    """(d push_w [nh, C], d h like h) for z = pull_fwd given dz (flat or
    [N, KO])."""
    q, e, pos = plan
    dt = dz.dtype
    dw = torch.zeros(push_w.numel(), dtype=dt, device=dz.device)
    dh = torch.zeros(h.numel(), dtype=dt, device=dz.device)
    if q.numel():
        dzq = dz.reshape(-1)[q]
        dw.index_add_(0, e, h.detach().reshape(-1).to(dt)[pos] * dzq)
        dh.index_add_(0, pos, push_w.detach().reshape(-1).to(dt)[e] * dzq)
    return dw.view(push_w.shape), dh.view(h.shape)


_SCRATCH: dict = {}
SCRATCH_TOKENS = 1024        # tokens per chunk of select_general's scratch


def _scratch(n: int, device):
    key = (n, str(device))
    s = _SCRATCH.get(key)
    if s is None:
        s = (torch.zeros(n, dtype=torch.float32, device=device),
             torch.zeros(n, dtype=torch.uint8, device=device),
             torch.full((n,), -1, dtype=torch.int64, device=device))
        _SCRATCH[key] = s
    return s


PROP_TOP = 8                 # push_aggregate: pushes per kept neuron offered
PROP_MIN = 256               # push_aggregate: pushes per token offered


@torch.no_grad()
def push_aggregate(cand: torch.Tensor, nidx: torch.Tensor, h: torch.Tensor,
                   push_b: torch.Tensor, push_w: torch.Tensor, n_h: int,
                   m_out: int, k_prop: int, chunk: int = 8192):
    """The fused site's push sums for the selection (beta not statically
    0): (zc [N, U] z at every gate candidate, prop_id [N, P] int64 the
    pushed-only targets proposed (m_out where none), prop_z [N, P] their
    z, -inf where none or z <= 0).

    zc is exact (pull_plan at the candidates). The proposals are the
    targets of each token's max(PROP_MIN, 4 k_prop) largest single pushes
    w h, drawn from each kept neuron's PROP_TOP largest (h > 0) or
    smallest (h < 0) weights, deduplicated, gate candidates removed, and
    their z then summed EXACTLY. A pushed-only target that would make the
    cut only through many small pushes, none of them among those, is
    missed: an approximation of the oracle's selection at beta > 0 (exact
    when every push is offered, PROP_TOP >= C and the offer count >= kept
    x C). MEASURED (B200, 65,536 tokens, nh 4096, cap 256, C 32, one
    site fwd + bwd): the exact form below (push_aggregate_exact, a dense
    per-chunk scratch over m_write) 179 ms against 5.7 for the read table;
    this one: see the commit notes."""
    N, U = cand.shape
    KN = nidx.shape[1]
    C = push_b.shape[1]
    dev = cand.device
    zc = pull_fwd(pull_plan(cand, nidx, push_b, n_h, m_out), push_w, h,
                  cand.numel()).view(N, U)
    T = min(C, PROP_TOP)
    pwf = push_w.detach().float()
    top = pwf.topk(T, dim=1).indices                       # [nh, T]
    bot = (-pwf).topk(T, dim=1).indices
    kp = min(KN * T, max(PROP_MIN, 4 * k_prop))
    pid = torch.full((N, kp), m_out, dtype=torch.int64, device=dev)
    for a in range(0, N, int(chunk or N)):
        b = min(N, a + int(chunk or N))
        n_ = b - a
        nl = nidx[a:b].long()
        live = nl < n_h
        nc = nl.clamp(max=n_h - 1)
        hh = h[a:b].float() * live
        sl = torch.where((hh >= 0)[..., None], top[nc], bot[nc])  # [n,KN,T]
        c = pwf[nc[..., None], sl] * hh[..., None]
        tb = push_b.long()[nc[..., None], sl]
        c = torch.where(live[..., None], c, torch.full_like(c, float("-inf")))
        v, ix = c.view(n_, KN * T).topk(kp, dim=1)
        ids = torch.where(v > 0, tb.view(n_, KN * T).gather(1, ix),
                          torch.full_like(ix, m_out))
        ids = ids.sort(1).values
        dup = torch.zeros_like(ids, dtype=torch.bool)
        dup[:, 1:] = ids[:, 1:] == ids[:, :-1]
        cs = cand[a:b].long().contiguous()
        ps = torch.searchsorted(cs, ids).clamp_(max=U - 1)
        isg = cs.gather(1, ps) == ids
        pid[a:b] = torch.where(dup | isg, torch.full_like(ids, m_out), ids)
    pz = pull_fwd(pull_plan(pid, nidx, push_b, n_h, m_out), push_w, h,
                  pid.numel()).view(N, kp)
    pz = torch.where((pid < m_out) & (pz > 0), pz,
                     torch.full_like(pz, float("-inf")))
    return zc, pid, pz


@torch.no_grad()
def push_aggregate_exact(cand: torch.Tensor, nidx: torch.Tensor,
                         h: torch.Tensor, push_b: torch.Tensor,
                         push_w: torch.Tensor, n_h: int, m_out: int,
                         k_prop: int, chunk: int = 0):
    """push_aggregate without the approximation: every pushed target's z
    in a chunked dense scratch [chunk, m_write] (index_add, gathered back,
    cleared at the touched entries), the k_prop pushed-only targets with
    the largest z > 0 proposed. 30x the read table's site cost at the
    smoke shape (push_aggregate's docstring); kept as its reference."""
    N, U = cand.shape
    KN = nidx.shape[1]
    C = push_b.shape[1]
    dev = cand.device
    Tc = int(chunk or SCRATCH_TOKENS)
    Tc = max(1, min(Tc, N))
    buf, mark, rep = _scratch(Tc * m_out, dev)
    zc = torch.empty(N, U, dtype=torch.float32, device=dev)
    pid = torch.full((N, k_prop), m_out, dtype=torch.int64, device=dev)
    pz = torch.full((N, k_prop), float("-inf"), dtype=torch.float32,
                    device=dev)
    pwf = push_w.detach().float()
    for a in range(0, N, Tc):
        b = min(N, a + Tc)
        n_ = b - a
        nl = nidx[a:b].long()
        live = nl < n_h
        nc = nl.clamp(max=n_h - 1)
        tb = push_b[nc].long()                                 # [n, KN, C]
        cw = pwf[nc] * (h[a:b].float() * live)[..., None]
        base = (torch.arange(n_, device=dev) * m_out)[:, None]
        flat = (base[:, :, None] + tb).reshape(n_, KN * C)
        ff = flat.reshape(-1)
        buf.index_add_(0, ff, cw.reshape(-1))
        cf = (base + cand[a:b].long()).reshape(-1)
        zc[a:b] = buf[cf].view(n_, U)
        mark[cf] = 1
        zp = buf[ff]
        isg = mark[ff].bool()
        # one representative per (token, target): the last LIVE push (the
        # sentinel's entries push nothing)
        livep = live[:, :, None].expand(-1, -1, C).reshape(-1)
        posn = torch.where(livep, torch.arange(ff.numel(), device=dev),
                           torch.full_like(ff, -1))
        rep.scatter_reduce_(0, ff, posn, reduce="amax")
        isrep = rep[ff] == posn
        keyp = torch.where(isrep & ~isg & livep & (zp > 0), zp,
                           torch.full_like(zp, float("-inf")))
        kp = min(k_prop, KN * C)
        v, ix = keyp.view(n_, KN * C).topk(kp, dim=1)
        ok = torch.isfinite(v)
        pz[a:b, :kp] = v
        pid[a:b, :kp] = torch.where(ok, tb.reshape(n_, KN * C).gather(1, ix),
                                    torch.full_like(ix, m_out))
        buf[ff] = 0.0
        mark[cf] = 0
        rep[ff] = -1
    return zc, pid, pz


def select_union(cand, p, res, is_last, zc, pid, pz, res_p, beta, k_out):
    """The push selection over gate slots + proposals (module docstring):
    returns (oi [N, k_out] ascending, og, ores, key) gathered in oi's
    order. cand / p / res / is_last / zc [N, U]; pid / pz / res_p
    [N, P]; beta a 0-dim tensor (>= 0)."""
    bt = beta.detach().to(p.dtype)
    kg = (p.detach() + bt * zc.to(p.dtype)).clamp_min(0) \
        .masked_fill(~is_last, -1.0)
    kpp = bt * pz.to(p.dtype)
    kp = torch.where(torch.isfinite(kpp) & (kpp > 0), kpp,
                     torch.full_like(kpp, -2.0))
    ids = torch.cat([cand.long(), pid.long()], 1)
    keys = torch.cat([kg, kp], 1)
    ogs = torch.cat([p, torch.zeros_like(kpp)], 1)
    rs = torch.cat([res.to(p.dtype), res_p.to(p.dtype)], 1)
    o1 = torch.argsort(ids, dim=1, stable=True)
    ids, keys = ids.gather(1, o1), keys.gather(1, o1)
    ogs, rs = ogs.gather(1, o1), rs.gather(1, o1)
    sk = keys if keys.dtype == torch.float64 else keys.float()
    o2 = torch.argsort(sk, dim=1, descending=True, stable=True)[:, :k_out]
    oi = ids.gather(1, o2)
    oi, o3 = oi.sort(1)
    o2 = o2.gather(1, o3)
    return oi, ogs.gather(1, o2), rs.gather(1, o2), keys.gather(1, o2)


def residual_at(ids: torch.Tensor, idx: torch.Tensor, val: torch.Tensor):
    """The input's value of each id in `ids` (0 when absent), matched by
    id as gate_scores does."""
    il = idx.long().contiguous()
    K = il.shape[1]
    cl = ids.long().contiguous()
    pos = torch.searchsorted(il, cl).clamp_(max=K - 1)
    hit = il.gather(1, pos) == ids.long()
    return torch.where(hit, val.gather(1, pos), torch.zeros_like(
        val.gather(1, pos)))


@torch.no_grad()
def select_general(idxf, valf, gain, adj_g, gadj, eps, nidx, h, push_b,
                   push_w, beta, k_out, n_h, m_out):
    """The fused site's push selection when beta is not statically 0:
    (oi [N, k_out] int32 ascending, og, ores, key) fp32."""
    from seam.reference.gate import gate_scores
    cand, p, res, is_last = gate_scores(idxf, valf, gain.float(), adj_g,
                                        gadj.detach().float(), eps=eps,
                                        diag_unit=False)
    # The torch path is the REFERENCE of the CUDA selection
    # (kernels/push_ops.py, exact), so it uses the exact aggregate;
    # SEAM_PUSH_APPROX=1 selects push_aggregate's cheaper approximation
    # (the approximation makes the kernel-vs-torch selection tests fail
    # at beta 0.7 / 5).
    import os
    agg = push_aggregate if os.environ.get("SEAM_PUSH_APPROX") == "1" \
        else push_aggregate_exact
    zc, pid, pz = agg(cand, nidx, h, push_b, push_w, n_h, m_out, k_out)
    res_p = residual_at(pid, idxf, valf)
    oi, og, ores, key = select_union(cand, p.float(), res.float(), is_last,
                                     zc, pid, pz, res_p, beta, k_out)
    return (oi.to(torch.int32).contiguous(), og.float().contiguous(),
            ores.float().contiguous(), key.float().contiguous())


@torch.no_grad()
def select_switch(idxf, valf, gain, adj_g, gadj, eps, nidx, h, push_b,
                  push_w, lam, k_out, n_h, m_out):
    """The SWITCHED selection (module docstring "SWITCHED ROLES"; torch
    only): (oi [N, k_out] int32 ascending, og = the gate's full score p at
    oi, ores, key, s = the self vote at oi) fp32.

    Self votes: gate_scores on slot 0 of the gate table alone (every input
    row's identity slot; an attention row's slot 0 is its core id). z at
    the self-voted ids and the pushed-only proposals with the largest z >
    0 come from push_aggregate_exact (exact: the top k_out pushed-only ids
    by z are among its k_out proposals); then the union's top k_out by
    key, equal keys by ascending id (select_union's sort). The full gate
    score p at the selected ids is looked up in gate_scores' candidates
    (0 for an id no gate slot votes for)."""
    from seam.reference.gate import gate_scores
    gf = gain.float()
    sc, sv, _sres, s_last = gate_scores(idxf, valf, gf, adj_g[:, :1],
                                        gadj[:, :1].detach().float(),
                                        eps=eps, diag_unit=False)
    zc, pid, pz = push_aggregate_exact(sc, nidx, h, push_b, push_w, n_h,
                                       m_out, k_out)
    sv = sv.float()
    kg = (zc + float(lam) * sv).clamp_min(0).masked_fill(~s_last, -1.0)
    kp = torch.where(torch.isfinite(pz) & (pz > 0), pz,
                     torch.full_like(pz, -2.0))
    ids = torch.cat([sc.long(), pid.long()], 1)
    keys = torch.cat([kg, kp], 1)
    ss = torch.cat([sv, torch.zeros_like(kp)], 1)
    o1 = torch.argsort(ids, dim=1, stable=True)
    ids, keys, ss = ids.gather(1, o1), keys.gather(1, o1), ss.gather(1, o1)
    o2 = torch.argsort(keys, dim=1, descending=True, stable=True)[:, :k_out]
    oi = ids.gather(1, o2)
    oi, o3 = oi.sort(1)
    o2 = o2.gather(1, o3)
    cand, p, _res, _il = gate_scores(idxf, valf, gf, adj_g,
                                     gadj.detach().float(), eps=eps,
                                     diag_unit=False)
    cl = cand.long().contiguous()
    ps = torch.searchsorted(cl, oi.contiguous()).clamp_(max=cl.shape[1] - 1)
    og = torch.where(cl.gather(1, ps) == oi, p.float().gather(1, ps),
                     torch.zeros(oi.shape, dtype=torch.float32,
                                 device=oi.device))
    ores = residual_at(oi, idxf, valf)
    return (oi.to(torch.int32).contiguous(), og.contiguous(),
            ores.float().contiguous(), keys.gather(1, o2).float().contiguous(),
            ss.gather(1, o2).float().contiguous())


# ---------------------------------------------------------------------------
# readouts
# ---------------------------------------------------------------------------

@torch.no_grad()
def site_readouts(b, st: dict) -> dict:
    """push_hit, push_only, pref_share (0-dim tensors) from the site's
    backward stash (model._sm_diag_layer)."""
    cfg = b.cfg
    nh = cfg.sm_nh_eff
    nidx = st["nidx"].long()
    h = st["h"].float()
    live = nidx < nh
    rowm = b.push_w.detach().float().abs().sum(1)
    rowm = torch.cat([rowm, rowm.new_zeros(1)])
    tot = (h.abs() * rowm[nidx.clamp(max=nh)] * live).sum()
    plan = st["push_plan"]
    if plan is None:
        # the fast path (kernels/push_ops.py) builds no plan: build it here,
        # at log cadence only
        plan = pull_plan(st["oi"], nidx, b.push_b, nh, out_ids(cfg))
    q, e, pos = plan
    hitm = (b.push_w.detach().float().reshape(-1)[e].abs()
            * h.reshape(-1)[pos].abs()).sum() if q.numel() else tot * 0
    y = st["y"].float()
    nz = y != 0
    og = st["og"].float()
    out = {"push_hit": hitm / tot.clamp_min(1e-30),
           "push_only": ((og <= 0) & nz).sum() / nz.sum().clamp_min(1),
           "beta": b.push_beta.detach().float().reshape(())}
    if "sw_s" in st:
        # switched roles: sw_new = share of the nonzero outputs with no
        # self vote (proposed by pushes alone); sw_selfdom = share where
        # the self vote outweighs the pushes in the key (lam s > z)
        s = st["sw_s"].float()
        zp = st["z"].float() - (st["z_ws"].float() if "z_ws" in st else 0.0)
        lam = float(cfg.push_switch_lam)
        nzs = nz.sum().clamp_min(1)
        out["sw_new"] = ((s == 0) & nz).sum() / nzs
        out["sw_selfdom"] = ((lam * s > zp) & nz).sum() / nzs
    pref = getattr(b, "push_pref", None)
    if pref is not None:
        pk = torch.where(live, pref.long()[nidx.clamp(max=nh - 1)],
                         torch.full_like(nidx, -1)).sort(1).values
        oi = st["oi"].long()
        ps = torch.searchsorted(pk.contiguous(), oi.contiguous()) \
            .clamp_(max=pk.shape[1] - 1)
        isp = pk.gather(1, ps) == oi
        out["pref_share"] = (isp & nz).sum() / nz.sum().clamp_min(1)
    return out


@torch.no_grad()
def tie_rate(b, chunk: int = 65536) -> torch.Tensor:
    """Share of the live drive edges k -> n (a1s) whose gate row votes for
    one of n's push targets: one searchsorted of every (edge, gate slot)
    into the push table's (neuron, target) keys (a table scan)."""
    cfg = b.cfg
    m_out = out_ids(cfg)
    nh, C = b.push_b.shape
    pk = (torch.arange(nh, device=b.push_b.device)[:, None] * (m_out + 1)
          + b.push_b.long()).reshape(-1).sort().values
    m, D1 = b.a1s.shape
    tied = torch.zeros((), dtype=torch.int64, device=pk.device)
    for a in range(0, m, chunk):
        e = min(m, a + chunk)
        n = b.a1s[a:e].long()                                # [r, D1]
        gt = b.adj[a:e].long()                               # [r, Dg]
        key = (n[:, :, None] * (m_out + 1) + gt[:, None, :])
        ps = torch.searchsorted(pk, key.reshape(-1)).clamp_(max=pk.numel() - 1)
        hit = (pk[ps] == key.reshape(-1)).view(key.shape).any(2)
        tied += hit.sum()
    return tied.double() / float(m * D1)
