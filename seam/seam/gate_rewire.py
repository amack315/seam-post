"""Re-wiring the gate by SGD: a tracked set wider than the forward set, RigL
drop/grow between them.

Why it is shaped this way, from the measurements in ../gated_mlp_rewiring.md:

HARD THRESHOLDING ALONE CANNOT MOVE. A new edge enters at `g = 0`; after one
Adam step it is at ~lr = 1e-3 while incumbents are O(1). Thresholding by
magnitude therefore has the current support as a FIXED POINT, and no choice of
init, lr or batch size rescues it -- the gap is `lr` versus 1. Top-KAST's answer
is the one used here: the backward updates a strictly larger set than the
forward, so an edge can integrate gradient for as long as it needs while
invisible to the forward, and only wins a forward slot on merit.

INTEGRATION, NOT BATCH SIZE, IS WHAT BUYS SELECTION QUALITY. Split-half
measurement: one batch's top-Delta is ~30%
reproducible, and that improves only LOGARITHMICALLY with batch size (~+0.024
per doubling). The 1.05M-token step is already on that curve; doubling it buys
+0.02. So the only lever is accumulating the same pair across refreshes, which
is exactly what `ev` is.

WHICH FIXES THE ADMISSION RATE. A slot can only integrate T refreshes if it
survives T refreshes, so admissions per row must satisfy `A <= C / T`. `C` is
therefore not a memory parameter but the admission bandwidth at a chosen
integration depth. Ghost v1's churn of 0.73 was this constraint being violated.

SWAP BY A SECOND-ORDER TEST (seam/swap_test.py), shared with the K/Q
adjacencies and the sparse MLP's edge tables: a due row exchanges its
least-salient live edge for its best significant shadow when the shadow's
predicted gain per evidence window exceeds the edge's saliency, and the
allowance anneals to zero at rw_swap_end of the run so the support quiesces.
The identity slot is never dropped.

History: an earlier rule swapped by a cosine-annealed coin
(peak 0.3) that promoted the best-t shadow at weight 0 over the smallest-|g|
live edge; the test replaced it after beating it by 0.05 at 24 layers / 5e8
on the a1s / a2s tables.
"""

from __future__ import annotations

import torch


def grace_admissions(grace_steps: int, admit_interval: int) -> int:
    """Admissions a newcomer is shielded for: 1 (legacy) when grace_steps is
    0, else grace_steps rounded up to whole admission intervals."""
    if grace_steps <= 0:
        return 1
    return max(1, -(-int(grace_steps) // max(1, int(admit_interval))))


def _stat_add(stats, key, val):
    if stats is not None:
        stats[key] = stats.get(key, 0) + val


@torch.no_grad()
def sort_shadow(D, adj_track, ev=None, ev2=None, grace=None, rows=None,
                age=None):
    """THE SORTED-SHADOW INVARIANT: adj_track[:, D:] ascending by target id,
    with ev/ev2/grace/age permuted alongside.

    The CUDA backward (kernels/cuda/gate_bwd.cu) finds each survivor's tracked
    slot by binary search, which is what makes evidence cost LOG in C instead
    of linear -- the enabler for C in the hundreds-to-thousands. Rows only
    change here (init), at refresh (demotion scatter) and at admission, so the
    sort is amortized to the rewire cadence. The live region [:, :D] is NOT
    sorted: it mirrors adj column-for-column (gadj/gadj_m/gadj_v/dgadj are all
    position-aligned to it).
    """
    C = adj_track.shape[1]
    if C <= D:
        return
    if rows is None:
        sh, o = adj_track[:, D:].sort(dim=1)
        adj_track[:, D:] = sh
        for tsr in (ev, ev2, grace, age):
            if tsr is not None:
                tsr[:, D:] = tsr[:, D:].gather(1, o)
    else:
        blk = adj_track[rows]
        sh, o = blk[:, D:].sort(dim=1)
        blk[:, D:] = sh
        adj_track[rows] = blk
        for tsr in (ev, ev2, grace, age):
            if tsr is not None:
                b = tsr[rows]
                b[:, D:] = b[:, D:].gather(1, o)
                tsr[rows] = b


@torch.no_grad()
def admit_nominees(adj_track, ev, ev2, res, grace, cfg, rows=None, stats=None,
                   age=None):
    """Reservoir -> weakest shadow slots, v2.

    v2 changes: nominees are WEIGHTED-RESERVOIR samples
    (count x magnitude), ranked by their randomized sampling key, and enter
    with ZERO evidence -- v1 seeded the single observed value, which let one
    freak token outrank weeks of honest accumulation for ~19 windows. The
    grace window is what keeps a zero-seeded nominee alive long enough to
    accumulate. Weakness for eviction is ranked by the t-statistic, matching
    promotion.

    With cfg.rw_worthless_t > 0: besides the cfg.gate_admit weakest,
    EVERY out-of-grace shadow with t < rw_worthless_t is replaced, up to the
    number of valid nominees, so random initial shadows (and shadows that
    never earned anything) are refilled at once instead of 2 per admission.
    Grace is a per-slot count of admissions still shielded: a bool buffer is
    the legacy single admission; a uint8 buffer holds
    grace_admissions(cfg.rw_grace_steps, admission interval). `age` (the
    swap test's evidence age) is zeroed for every admitted slot and sorted
    with the shadow. Returns the number inserted (a 0-dim tensor: no host
    sync).
    """
    from seam.kernels.nominate import unpack_reservoir
    D, A = cfg.mlp_delta, cfg.gate_admit
    C = adj_track.shape[1]
    thr = float(getattr(cfg, "rw_worthless_t", 0.0) or 0.0)
    ids, key = unpack_reservoir(res)                      # key = sampling key
    if rows is not None:
        ids = ids[rows]; key = key[rows]
        adj_track_v, ev_v, ev2_v, grace_v = (adj_track[rows], ev[rows],
                                             ev2[rows], grace[rows])
        age_v = age[rows] if age is not None else None
    else:
        adj_track_v, ev_v, ev2_v, grace_v = adj_track, ev, ev2, grace
        age_v = age
    # is the nominee already tracked by its row (kernels/rewire_ops: the
    # same mask without the [rows, P, C] bool intermediate)
    from seam.kernels.rewire_ops import dup_mask
    dup = dup_mask(ids, adj_track_v)
    if stats is not None:
        _stat_add(stats, "adm_rows", ids.shape[0])
        _stat_add(stats, "adm_winners", (ids >= 0).sum())
        _stat_add(stats, "adm_tracked", (dup & (ids >= 0)).sum())
    ids = torch.where(dup, torch.full_like(ids, -1), ids)
    order = key.abs().masked_fill(ids < 0, -1.0).argsort(-1, descending=True)
    Amax = A if thr <= 0 else max(A, min(ids.shape[1], C - D))
    ids = ids.gather(1, order)[:, :Amax]

    tstat = ev_v.abs() / (ev2_v.clamp_min(0).sqrt() + 1e-6)
    if stats is not None:
        sh = tstat[:, D:]
        _stat_add(stats, "sh_slots", sh.numel())
        _stat_add(stats, "sh_t_lt1", (sh < 1.0).sum())
        _stat_add(stats, "sh_t_eq0", (sh == 0).sum())
    tstat[:, :D] = float("inf")
    tstat = tstat.masked_fill(grace_v.bool(), float("inf"))
    weak = tstat.argsort(-1)[:, :Amax]
    valid = ids >= 0
    if thr > 0:
        # take max(A, #worthless) of the valid nominees (best key first)
        n_worth = (tstat < thr).sum(1, keepdim=True)
        n_take = torch.minimum(valid.sum(1, keepdim=True),
                               torch.clamp(n_worth, min=A))
        col = torch.arange(Amax, device=ids.device)[None, :]
        valid = valid & (col < n_take)
    # never overwrite a live or still-shielded slot (with every shadow slot
    # of a row in grace, the argsort over inf ties can land on a LIVE slot
    # and break adj_track[:, :D] == adj)
    valid = valid & torch.isfinite(tstat.gather(1, weak))

    if grace_v.dtype == torch.bool:
        grace_v = grace_v.clone(); grace_v.zero_()
    else:
        grace_v = torch.where(grace_v > 0, grace_v - 1, grace_v)
    adj_track_v = adj_track_v.scatter(1, weak, torch.where(
        valid, ids, adj_track_v.gather(1, weak)))
    zero = torch.zeros_like(ev_v.gather(1, weak))
    ev_v = ev_v.scatter(1, weak, torch.where(valid, zero, ev_v.gather(1, weak)))
    ev2_v = ev2_v.scatter(1, weak, torch.where(valid, zero,
                                               ev2_v.gather(1, weak)))
    if age_v is not None:
        age_v = age_v.scatter(1, weak, torch.where(
            valid, torch.zeros_like(age_v.gather(1, weak)),
            age_v.gather(1, weak)))
    if grace_v.dtype == torch.bool:
        grace_v = grace_v.scatter(1, weak, valid)
    else:
        G = int(getattr(cfg, "rw_grace_adm", 1) or 1)
        grace_v = grace_v.scatter(1, weak, torch.where(
            valid, torch.full_like(grace_v.gather(1, weak), G),
            grace_v.gather(1, weak)))
    if rows is not None:
        adj_track[rows] = adj_track_v; ev[rows] = ev_v
        ev2[rows] = ev2_v; grace[rows] = grace_v
        if age is not None:
            age[rows] = age_v
        res.index_fill_(0, rows, 0)   # no host scalar upload (a sync)
    else:
        adj_track.copy_(adj_track_v); ev.copy_(ev_v)
        ev2.copy_(ev2_v); grace.copy_(grace_v); res.zero_()
        if age is not None:
            age.copy_(age_v)
    sort_shadow(D, adj_track, ev, ev2, grace, rows=rows, age=age)
    n_in = valid.sum()
    _stat_add(stats, "adm_inserted", n_in)
    return n_in


@torch.no_grad()
def refresh(adj, gadj, adj_track, ev, ev2, age, wbar_shadow, cfg, step,
            total_steps, world=1, scale=1.0, opt_state=None, res=None,
            grace=None, admit=True, stats=None, price=None):
    """One refresh of the due rows, gathered [n, *] (layers batched as extra
    rows): the swap test (seam/swap_test.py; the identity slot 0 is never
    dropped), then the evidence decay and, when `admit`, the admission.
    wbar_shadow [n, C - D]: each shadow target's mean live |gadj| over its
    non-identity in-edges. opt_state: the gate Adam's {"exp_avg",
    "exp_avg_sq"} rows. Returns (n_swapped, n_rows).

    The new slot's Adam state: first moment 0, second moment seeded from
    the slot's tracked E[g^2] per step with the mean^2 floor. The gate's
    Adam is dense per slot (no pooled prior like EdgeAdam's), and an
    unseeded v made every swap a full-size first step along a
    selected-for-large-gradient direction (the v2 post-mortem); ev2
    sums PER-TOKEN squares, which underestimates the per-step E[g^2] by the
    token count, hence the floor (E[g_step^2] >= E[g_step]^2).

    price: None or a rw_price.Pricer over the gathered rows (the gate's
    targets' prices; swap_test.decide's `price`)."""
    from seam import swap_test as stt
    n, D = adj.shape
    if adj_track.shape[1] <= D or n == 0:
        return 0, n
    dev = adj.device
    allow = stt.row_coin(n, step, 0, dev) < stt.allowed(
        step, total_steps, cfg.rw_swap_end)
    ns = 0
    for rep in range(max(1, int(getattr(cfg, "rw_max_swaps", 1)))):
        do, drop, grow, w_new = stt.decide(
            ev, ev2, age, gadj.abs(), wbar_shadow, D=D, world=world,
            scale=scale, t0=cfg.rw_t0, trial=cfg.rw_trial, first=1,
            allow=allow, stats=stats, count_rows=rep == 0,
            price=(None if price is None else
                   (price.at(adj_track[:, :D]), price.at(adj_track[:, D:]))),
            price_sig=bool(getattr(cfg, "rw_price_sig", True)))
        sr = do.nonzero(as_tuple=True)[0]
        nsr = int(sr.numel())
        if not nsr:
            break
        ns += nsr
        horizon = cfg.refresh_every / max(cfg.gate_ev_decay, 1e-3)
        g_ = grow[sr, None]
        m1 = ev[sr].gather(1, g_) / horizon
        v_seed = torch.maximum(ev2[sr].gather(1, g_) / horizon,
                               m1 * m1).clamp_min(1e-12)
        _, new_ids = stt.swap_slots(adj_track, ev, ev2, age, sr, drop, grow)
        d_ = drop[sr, None]
        a = adj[sr]; a.scatter_(1, d_, new_ids.to(a.dtype)); adj[sr] = a
        gs = gadj[sr]
        gs.scatter_(1, d_, w_new[sr, None].to(gs.dtype)); gadj[sr] = gs
        if opt_state is not None:
            for k, seed in (("exp_avg", torch.zeros_like(v_seed)),
                            ("exp_avg_sq", v_seed)):
                tt = opt_state.get(k)
                if tt is not None:
                    ts = tt[sr]; ts.scatter_(1, d_, seed.to(ts.dtype))
                    tt[sr] = ts
    _stat_add(stats, "swaps", ns)
    stt.decay(ev, ev2, age, cfg.gate_ev_decay)
    if admit and res is not None and grace is not None:
        # admission re-sorts every row's shadow (and restores the sort
        # after the swap's exchange)
        admit_nominees(adj_track, ev, ev2, res, grace, cfg, rows=None,
                       stats=stats, age=age)
    elif ns:
        sort_shadow(D, adj_track, ev, ev2, grace, age=age)
    return ns, n
