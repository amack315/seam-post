"""The second-order swap test: the one rewiring rule for every tracked
edge table (the gate, the K/Q adjacencies, the GatedSparseMLP's a1s / a2s).

Every table is a set of rows, each with D live edges and C - D shadows.
Every tracked slot (live slots included) accumulates, over the evidence
horizon, the per-token gradient contributions of its edge at the current
weight (ev) and their squares (ev2). With S tokens per rank per step (the
backward differentiates mean loss / accum), W ranks (ev rank-AVERAGED) and
a per-table factor k that maps the evidence to the edge weight's own
gradient (1 except for K/Q, below), the summed-token-loss quantities are

    G = W S k ev,      F = W S^2 k^2 ev2.

A quadratic model in one edge weight then prices the two jumps a swap
makes:

    install a shadow at w = -sign(G) min(wbar, |G| / F)
                           (wbar = the target's mean live |weight|)
        gain     = |G| w - F w^2 / 2
    drop a live edge w -> 0
        saliency = w^2 F / 2

The optimal jump -G/F is NOT used: it is unbounded when F is small, and
with it every significant shadow outbid every live edge (unit MLP:
61% of due rows swapped at every refresh). Both sums grow with
the age n of their evidence (refresh windows, an EMA with the evidence
decay), so they are compared per window. A due row swaps its
minimum-saliency live edge (out of its trial: age >= trial windows) for
its best significant shadow (G^2 > t0^2 F) iff gain / n_shadow >
saliency / n_live; at most rw_max_swaps swaps per row and refresh (1 in
the recipe). A refresh with rw_max_swaps > 1 repeats the decision on the
same rows: the two slots a swap exchanges restart with zero evidence and
age (the new live edge is in its trial, the dropped id an evidence-less
shadow), so each repeat takes the next pair of the greedy matching
(best remaining shadow for weakest remaining live edge). The new edge
enters at w with a zeroed first moment and zero evidence; the dropped id
becomes a shadow with zero evidence.

ANNEAL: a due row may swap only if its deterministic (row, step) coin is
below allowed(step) = a half cosine from 1 at step 0 to 0 at rw_swap_end
of the run; after that the wiring is frozen. Over the first few percent of
the schedule (e.g. a 5e8-token run cut from a longer schedule) it is ~1.

Per-table specifics live with the tables (gate_rewire.py, qk_rewire.py,
sm_rewire.py): the gate's identity slot is never dropped and its own Adam
seeds the new slot's second moment; K/Q's evidence sees the pool at unit
RMS, sqrt(pool) times the unit-norm coefficient its gains multiply, so
k = 1 / sqrt(pool).
"""

from __future__ import annotations

import math

import torch


def allowed(step: int, total_steps: int, end_frac: float) -> float:
    """Swap allowance: a half cosine from 1 to 0 at end_frac * total_steps,
    0 afterwards."""
    if end_frac <= 0:
        return 0.0
    prog = min(1.0, step / max(1.0, end_frac * total_steps))
    return 0.5 * (1.0 + math.cos(math.pi * prog))


def row_coin(n: int, step: int, salt: int, device) -> torch.Tensor:
    """[n] uniform [0, 1) deterministic per (row index, step, salt):
    identical on every rank, so no broadcast is needed."""
    idx = torch.arange(n, device=device, dtype=torch.int64)
    h = idx * 2654435761 + int(step) * 805459861 + int(salt) * 0x2545F491
    h = (h ^ (h >> 16)) * 73244475
    h = h ^ (h >> 16)
    return torch.remainder(h, 16777216).float() * 5.9604645e-08


@torch.no_grad()
def mean_abs_by_target(adj: torch.Tensor, w: torch.Tensor, n_targets: int,
                       first: int = 0, ghost=None) -> torch.Tensor:
    """[n_targets] mean |w| over each target's live in-edges (slots >=
    `first`; the identity slot is excluded where it exists). Targets with
    no in-edge get the table's mean.

    The sums are EXACT (|w| in int64 fixed point, 2^-32 resolution), so
    the result is bitwise independent of summation order: an fp32
    index_add_ sums in atomic order, which differs between ranks, and the
    install weight it caps then differed at ~1e-8 across ranks (8-rank
    check), so a near-tie swap decision could split the
    wiring (every rank must hold the same wiring).

    ghost: None, or (s [n_targets] int64, c [n_targets] int64, q_total
    0-dim int64, count int): the same sums over rows the table no longer
    holds (the read table's inert rows, seam/sm_read.py; first = 0),
    added to this table's: the same integers, so the same result."""
    t = adj[:, first:].reshape(-1).long()
    q = (w[:, first:].abs().reshape(-1).double() * 2.0 ** 32).round().long()
    s = torch.zeros(n_targets, device=w.device,
                    dtype=torch.int64).index_add_(0, t, q)
    # in-edge counts by index_add_ (torch.bincount on CUDA reads the ids'
    # min / max back to the host: a sync per call; the same counts)
    c = torch.zeros(n_targets, device=w.device, dtype=torch.int64) \
        .index_add_(0, t, torch.ones_like(t))
    qs, qn = q.sum(), q.numel()
    if ghost is not None:
        assert first == 0, "the ghost sums are over every slot"
        s += ghost[0]
        c += ghost[1]
        qs, qn = qs + ghost[2], qn + int(ghost[3])
    scale = 2.0 ** -32
    mean = (s.double() / c.clamp_min(1).double() * scale).float()
    fill = ((qs.double() / max(1, qn)) * scale).float()
    return torch.where(c > 0, mean, fill)


@torch.no_grad()
def cached_mean_abs(block, key: str, adj, w, n_targets: int, first: int,
                    step: int, every: int, ghost=None) -> torch.Tensor:
    """mean_abs_by_target, recomputed at most once per `every` steps per
    (block, table): a full-table scatter per layer per step is measurable
    at recipe size, and a target's mean |weight| moves slowly."""
    cache = block.__dict__.setdefault("_wbar_cache", {})
    hit = cache.get(key)
    if hit is None or step - hit[0] >= every or step < hit[0]:
        hit = (step, mean_abs_by_target(adj, w, n_targets, first, ghost))
        cache[key] = hit
    return hit[1]


@torch.no_grad()
def decide(ev, ev2, age, w_live, wbar_shadow, *, D: int, world: int,
           scale: float, t0: float, trial: float, first: int = 0,
           allow=None, stats=None, count_rows: bool = True, veto=None,
           price=None, price_sig: bool = True, sal_floor: float = 0.0):
    """The test for n gathered rows. ev / ev2 / age [n, C] (ev, ev2
    rank-averaged over `world` ranks); w_live [n, D] the live weights'
    magnitudes; wbar_shadow [n, C - D] each shadow target's mean live
    |weight|; scale = S k (module docstring), so G = W scale ev and F = W
    scale^2 ev2. Slots < `first` are never dropped. allow [n] bool (the
    anneal coin) or None. Returns do [n] bool, drop [n] slot in [first, D),
    grow [n] slot in [D, C), w_new [n] (the signed install weight).

    veto [n, C - D] bool or None: shadows that may not be promoted (the
    a1 table's in-degree cap, sm_rewire.indeg_cap_mask). A vetoed shadow
    is treated as not significant, so the row takes its best remaining
    shadow or does not swap; None is the test without the argument, bit
    for bit. With a veto, stats also count the significant shadow slots
    (sig_slots) and those of them vetoed (veto_slots), and sig_rows counts
    rows with a significant shadow that is not vetoed.

    price: None, or (lam_live [n, D], lam_shadow [n, C - D]): the prices
    of every slot's target (seam/rw_price.py, in nats of the gain /
    saliency ratio). Each shadow's gain per window is multiplied by
    exp(-lam) of its target and each live edge's saliency per window by
    exp(-lam) of its own, BEFORE the row picks its best shadow and its
    weakest live edge, so a swap from target o to target n needs
    log gain - log saliency > lam_n - lam_o; and (price_sig, the default)
    the significance bar of a shadow on n, against the live edge o the
    row would drop, is G^2 > t0^2 exp(max(0, lam_n - lam_o)) F: the
    uncapped predicted gain G^2 / 2F must exceed its usual threshold
    t0^2 / 2 by the same factor. A subsidy never lowers the bar under
    t0. The install weight is unchanged. None is the test without the
    argument, bit for bit.
    price_sig = False prices the gain / saliency comparison only.
    NEGATIVE (4 layers, 5e8 tokens, steps 0-320): that form
    never stops a swap (price_veto 0.0000 of the a1 swaps at a mean
    price of 5.9 nats per edge; it re-directs 48%), because the
    comparison is not what binds: 99.9% of the rows with a significant
    shadow swap (swap_rate 0.5845 against sig_rows 0.5851, unpriced),
    their weakest live edge having a saliency near 0 (w^2 F / 2 with the
    smallest |w| of the row). Significance is the test's only real
    threshold, so that is where a price must act. With prices, stats also count the swaps the unpriced test would
    have made (price_base), those of them the prices stopped
    (price_veto) or re-directed to another shadow or live slot
    (price_shift), and swaps made only because of the prices
    (price_new).

    sal_floor = f > 0 (cfg.rw_sal_floor; the drive table a1 only,
    sm_rewire.refresh): each live edge's curvature in its saliency is
    max(F, f x the row's mean live F). WHY: a live edge whose target
    neuron was never on a token's kept list in the evidence horizon has
    ev = ev2 = 0, so F = 0 and saliency w^2 F / 2 = 0: it is the row's
    weakest edge whatever its weight and is dropped first. Thin neurons
    are rarely kept, so their inputs are the first to go -- the drive
    half of the rich-get-richer loop (sm_rewire.refresh's docstring) and
    the road to neuron death. The floor prices such an edge as if it had
    the row's average curvature, so its own |w| decides. 0 is the test
    without the argument, bit for bit. stats["floored"] counts the live
    slots raised. MEASURED: seam/sm_rewire.race_weights.

    count_rows: add the per-row counters (test_rows, sig_rows and the
    pair counts below) to `stats`; False on the repeat passes of a
    multi-swap refresh, which see the same rows again. The pair counts:
    with the shadows sorted by gain per window (significant ones only)
    and the live edges by saliency per window (out of trial), the number
    of leading pairs whose gain beats the saliency, i.e. how many swaps
    a row would make if the one-swap-per-refresh limit were lifted
    (pairs_sum, rows with >= 2 and >= 4: pairs_ge2, pairs_ge4)."""
    from seam.gate_rewire import _stat_add
    W = float(max(1, world))
    G = (W * scale) * ev.float()
    F = (W * scale * scale) * ev2.float()
    Gt, Ft = G[:, D:], F[:, D:]
    wc = torch.minimum(wbar_shadow.float(), Gt.abs() / Ft.clamp_min(1e-30))
    gain = (Gt.abs() * wc - 0.5 * Ft * wc * wc).clamp_min(0)
    sig = (Gt * Gt > (t0 * t0) * Ft) & (ev2[:, D:] > 0)
    if veto is not None:
        if stats is not None and count_rows:
            _stat_add(stats, "sig_slots", sig.sum())
            _stat_add(stats, "veto_slots", (sig & veto).sum())
        sig = sig & ~veto
    Fl = F[:, :D]
    if sal_floor > 0:
        fl = float(sal_floor) * Fl.mean(1, keepdim=True)
        if stats is not None:
            _stat_add(stats, "floored", (Fl < fl).sum())
        Fl = torch.maximum(Fl, fl)
    sal = 0.5 * w_live.float() ** 2 * Fl
    na = age.float().clamp_min(1.0)
    gain_r = (gain / na[:, D:]).masked_fill(~sig, -1.0)
    sal_r = (sal / na[:, :D]).masked_fill(age[:, :D].float() < trial,
                                          float("inf"))
    if first:
        sal_r[:, :first] = float("inf")
    if price is not None:
        if stats is not None:
            gb0, gr0 = gain_r.max(1)
            sm0, dr0 = sal_r.min(1)
            do0 = (gb0 > 0) & (gb0 > sm0)
            if allow is not None:
                do0 &= allow
        lam_l, lam_s = price[0].float(), price[1].float()
        # exp(-lam) > 0: a masked gain stays < 0, a shielded saliency inf
        sal_r = sal_r * torch.exp(-lam_l)
        if price_sig:
            # the significance bar of a shadow, against the live edge
            # the row would drop: G^2 > t0^2 exp(lam_n - lam_o) F, never
            # under t0^2 F
            dl = (lam_s - lam_l.gather(1, sal_r.min(1).indices[:, None])) \
                .clamp_min(0)
            gain_r = gain_r.masked_fill(
                ~(Gt * Gt > (t0 * t0) * torch.exp(dl) * Ft), -1.0)
        gain_r = gain_r * torch.exp(-lam_s)
    gbest, grow = gain_r.max(1)
    smin, drop = sal_r.min(1)
    do = (gbest > 0) & (gbest > smin)
    if allow is not None:
        do &= allow
    if price is not None and stats is not None:
        _stat_add(stats, "price_base", do0.sum())
        _stat_add(stats, "price_veto", (do0 & ~do).sum())
        _stat_add(stats, "price_shift",
                  (do0 & do & ((gr0 != grow) | (dr0 != drop))).sum())
        _stat_add(stats, "price_new", (do & ~do0).sum())
    gi = grow[:, None]
    w_new = -torch.sign(Gt.gather(1, gi))[:, 0] * wc.gather(1, gi)[:, 0]
    grow = grow + D
    if stats is not None:
        if count_rows:
            _stat_add(stats, "test_rows", ev.shape[0])
            _stat_add(stats, "sig_rows", sig.any(1).sum())
            j = min(gain_r.shape[1], sal_r.shape[1])
            gs_ = gain_r.sort(1, descending=True).values[:, :j]
            ss_ = sal_r.sort(1).values[:, :j]
            # gs_ falls and ss_ rises along j: the passing pairs lead
            pairs = ((gs_ > 0) & (gs_ > ss_)).sum(1)
            _stat_add(stats, "pairs_sum", pairs.sum())
            _stat_add(stats, "pairs_ge2", (pairs >= 2).sum())
            _stat_add(stats, "pairs_ge4", (pairs >= 4).sum())
        _stat_add(stats, "gain_sum", torch.where(do, gbest, 0.0).sum())
        _stat_add(stats, "wnew_sum", torch.where(do, w_new.abs(), 0.0).sum())
    return do, drop, grow, w_new


@torch.no_grad()
def swap_slots(tr, ev, ev2, age, sr, drop, grow):
    """Exchange the live slot `drop` and the shadow slot `grow` of rows
    `sr` in the tracked set (the new id goes live, the dropped id becomes a
    shadow) and zero both slots' evidence and age. Returns (old_ids,
    new_ids) [len(sr), 1]."""
    d_, g_ = drop[sr, None], grow[sr, None]
    at = tr[sr]
    old_ids = at.gather(1, d_)
    new_ids = at.gather(1, g_)
    at.scatter_(1, d_, new_ids)
    at.scatter_(1, g_, old_ids)
    tr[sr] = at
    for buf in (ev, ev2, age):
        x = buf[sr]
        z = torch.zeros_like(x[:, :1])
        x.scatter_(1, d_, z)
        x.scatter_(1, g_, z)
        buf[sr] = x
    return old_ids, new_ids


@torch.no_grad()
def decay(ev, ev2, age, d: float) -> None:
    """End of a row's window: the evidence decays and its age (windows,
    EMA with the same decay) ticks."""
    ev.mul_(1.0 - d)
    ev2.mul_(1.0 - d)
    age.mul_(1.0 - d).add_(1.0)


_DUE = {}


def due_rows(m: int, R: int, step: int, device) -> torch.Tensor:
    """The rows refreshed at `step`: ids i in [0, m) with
    (i * 2654435761) % R == step % R, ascending (what
    rowids[(rowids * 2654435761) % R == step % R] gives). Built once per
    (m, R, phase, device) on the host and cached on the device: the boolean
    indexing it replaces read its result size back to the host (one sync
    per refresh call, three per step)."""
    ph = step % R
    key = (m, R, ph, str(device))
    hit = _DUE.get(key)
    if hit is None:
        ids = torch.arange(m, dtype=torch.int64)
        hit = ids[(ids * 2654435761) % R == ph].to(device)
        _DUE[key] = hit
    return hit
