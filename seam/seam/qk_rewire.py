"""QK adjacency rewiring (v1) = the MLP gate rewiring stack instantiated on
the Q/K selection modules (qk_select IS the gate
primitive -- SpGEMM over active inputs x tied adjacency with per-edge gains,
then AbsTopK, score-as-payload so gradient passes only through selected
edges -- so rewiring reuses the PROVEN gate machinery with qk
hyperparameters, not a bespoke mechanism).

Reused verbatim from the gate stack (seam/gate_rewire.py, kernels/gated_mlp):
  * TRACKED SHADOW SET: adj_track [m, C] wider than the forward [m, D];
    sorted-shadow invariant for the log-C binary search.
  * EVIDENCE: gate_evidence accumulates d(sel coeff) * x_i onto tracked
    slots whenever the target was SELECTED (two-sided by construction: a
    shadow edge accrues only when its target independently won a slot).
    Both sides feed ONE (ev, ev2) pair -- the adjacency is tied, so a
    target's worth is its combined-side consistency.
  * PROMOTE BY t-STATISTIC, integrate across refreshes (the SNR lesson:
    one batch's top-Delta is ~30% reproducible; integration is the only
    lever), weighted-reservoir admission (Efraimidis-Spirakis, mergeable
    across ranks by MAX), fractional per-row phases with a cosine-annealed
    deterministic swap coin.

QK-specific adaptations:
  * DROP by |g_q| + |g_k| (two gain matrices, one tied slot); slot 0
    (identity) is immortal.
  * ENTRY at gain 0 on both sides -- NOT absorbing here: the membership
    backward credits every edge of a winning candidate, and the promoted
    target provably wins while the source is active (that is what its
    evidence measured). Warm start: the FSA momentum of the fresh slot is
    seeded from ev / horizon (both sides, halved -- ev is side-summed);
    FSA's self-normalized updates bound the first step by construction,
    which dissolves the gate's oversized-first-step calibration problem.
  * DDP: at each phase the phase rows' ev/ev2 are all_reduce-AVERAGED
    (correct combination of shared base + per-rank increments; rankings
    and the scale-free t-stat are unaffected) and res is MAX-merged, so
    every rank takes identical decisions.
  * adj_qk and adj_track/ev/ev2/res/grace are checkpoint-PERSISTED when
    rewiring is on (the seeded-rebuild convention only holds frozen).
  * Swaps run BETWEEN steps (adjacency frozen across a whole fwd+bwd --
    the checkpoint-replay rule); evidence collection during the backward
    is deterministic per step, so a replay re-feeding a step is a no-op
    for the reservoir (same draws, atomic_max) and a double-count for
    ev -- accepted: uniform 2x on replayed rows, ranking-invariant.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch


def shim_cfg(cfg) -> SimpleNamespace:
    """Map qk knobs onto the attribute names the gate helpers read. K/Q
    admission runs at every refresh, so grace counts refresh intervals."""
    from seam.gate_rewire import grace_admissions
    return SimpleNamespace(
        m=cfg.m, mlp_delta=cfg.qk_delta, gate_track=cfg.qk_track,
        gate_admit=cfg.qk_admit, gate_ev_decay=cfg.qk_ev_decay,
        refresh_every=cfg.qk_rewire_every,
        rw_worthless_t=cfg.rw_worthless_t,
        rw_grace_adm=grace_admissions(cfg.rw_grace_steps,
                                      cfg.qk_rewire_every))


@torch.no_grad()
def init_buffers(block, cfg, g: torch.Generator, adj_attr="adj_qk",
                 suffix=""):
    """Tracked set + evidence + reservoir + grace, registered PERSISTENT.
    suffix="" is the tied stack (or the K side when untied); suffix="_q"
    is the query-side stack under cfg.qk_tied=False."""
    from seam.gate_rewire import sort_shadow
    adj = getattr(block, adj_attr)
    m, D, C = cfg.m, cfg.qk_delta, cfg.qk_track
    tr = torch.randint(0, cfg.m, (m, C), generator=g, dtype=torch.int32)
    tr[:, :D] = adj.cpu()
    sort_shadow(D, tr)
    block.register_buffer("qk_adj_track" + suffix, tr.to(adj.device),
                          persistent=True)
    z = lambda *s: torch.zeros(*s, device=adj.device)
    block.register_buffer("qk_ev" + suffix, z(m, C), persistent=True)
    block.register_buffer("qk_ev2" + suffix, z(m, C), persistent=True)
    # evidence age in refresh windows (seam/swap_test.py)
    block.register_buffer("qk_age" + suffix, torch.zeros(
        m, C, dtype=torch.float16, device=adj.device), persistent=True)
    block.register_buffer("qk_res" + suffix, torch.zeros(
        m, cfg.qk_res_p, dtype=torch.int64, device=adj.device),
        persistent=True)
    block.register_buffer("qk_grace" + suffix, torch.zeros(
        m, C, dtype=torch.uint8 if cfg.rw_grace_steps > 0 else torch.bool,
        device=adj.device), persistent=True)
    if not hasattr(block, "_qk_ones"):
        block.register_buffer("_qk_ones", torch.ones(
            m, dtype=torch.float32, device=adj.device), persistent=False)


@torch.no_grad()
def evidence(ev_pack, in_idx, in_c, q_ids, d_qc, k_ids, d_kc, step: int):
    """Called from QKSelectFn.backward: accumulate both sides' selected-
    target gradients onto the tracked slots + feed the nomination
    reservoir. All inputs [N, *] flat; d_* are the POST-normalization-chain
    upstream grads (the true d selection-coefficient)."""
    adj_track, ev, ev2, res, ones = ev_pack[:5]
    from seam.kernels.nominate import gate_evidence, nominate
    for oi, ddg, salt in ((k_ids, d_kc, 0), (q_ids, d_qc, 1)):
        gate_evidence(in_idx, in_c, ones, adj_track,
                      oi.reshape(in_idx.shape[0], -1).contiguous(),
                      ddg.contiguous(), ev, ev2)
        nominate(in_idx, in_c, ones,
                 oi.reshape(in_idx.shape[0], -1).contiguous(),
                 ddg.contiguous(), res, seed=step * 2 + salt)


@torch.no_grad()
def refresh_block(block, cfg, step: int, total_steps: int,
                  mom_q=None, mom_k=None, world: int = 1,
                  phase_span: int = 1, side: str = "tied",
                  layer: int = 1, scale: float = 1.0, stats=None) -> int:
    """One pass over one block's due rows: the swap test
    (seam/swap_test.py), the evidence decay and the admission. Returns
    edges swapped. Decisions are deterministic functions of (row, step) and
    rank-averaged statistics, so every rank swaps identically.

    K/Q specifics: the identity slot 0 is never dropped. The evidence sees
    the pool at unit RMS, sqrt(pool) times the unit-norm coefficient the
    gains multiply, so the test's gradient factor is k = 1 / sqrt(pool).
    A tied slot carries two gains (g_q, g_k) and one side-summed evidence
    pair: the test treats it as one weight along g_q = g_k (whose gradient
    is the side sum), drops by the mean |g| of the two and installs both at
    w; ev2 sums the sides' squares (no cross term). An untied stack is a
    plain one-gain table. The new slot's EdgeAdam first moment is zeroed
    (its second moment is EdgeAdam's pooled prior).

    phase_span > 1 (batched cadence): cover the phases of the LAST
    `phase_span` steps in one call -- the union of their row classes, one
    pass. Each row still acts once per its own phase; its decision is at
    most phase_span steps staler (per-step calls cost ~0.9 s/step in host
    syncs and launches)."""
    from seam.gate_rewire import admit_nominees, _stat_add
    from seam import swap_test as stt
    scfg = shim_cfg(cfg)
    if side == "wq":                     # head attention's W_Q
        adj = block.wq_adj
        gains, moms, sfx = (block.wq_g,), (mom_q,), "_q"
    elif side == "q":                    # untied query-side stack
        adj = block.adj_qk_q
        gains, moms, sfx = (block.g_q,), (mom_q,), "_q"
    elif side == "k":                    # untied key-side stack
        adj = block.adj_qk
        gains, moms, sfx = (block.g_k,), (mom_k,), ""
    else:                                # tied
        adj = block.adj_qk
        gains, moms, sfx = (block.g_q, block.g_k), (mom_q, mom_k), ""
    at_full = getattr(block, "qk_adj_track" + sfx)
    ev_full = getattr(block, "qk_ev" + sfx)
    ev2_full = getattr(block, "qk_ev2" + sfx)
    age_full = getattr(block, "qk_age" + sfx)
    res_full = getattr(block, "qk_res" + sfx)
    grace_full = getattr(block, "qk_grace" + sfx)
    m, D = adj.shape
    dev = adj.device
    every = cfg.qk_rewire_every
    span = min(phase_span, every)
    rows = torch.cat([torch.arange((step - k) % every, m, every, device=dev)
                      for k in range(span)])
    if rows.numel() == 0:
        return 0
    ev, ev2 = ev_full[rows], ev2_full[rows]
    res = res_full[rows]
    if world > 1:
        import torch.distributed as dist
        dist.all_reduce(ev, op=dist.ReduceOp.AVG)
        dist.all_reduce(ev2, op=dist.ReduceOp.AVG)
        dist.all_reduce(res, op=dist.ReduceOp.MAX)
    ev.clamp_(-1e30, 1e30); ev2.clamp_(0, 1e30)
    at, age, grace = at_full[rows], age_full[rows].float(), grace_full[rows]
    a = adj[rows]
    ng = float(len(gains))
    w_live = sum(g[rows].abs() for g in gains) / ng
    full_w = sum(g.abs() for g in gains) / ng
    wb = stt.cached_mean_abs(block, "qk" + sfx, adj, full_w, cfg.m, 1, step,
                             every)
    wbar_shadow = wb[at[:, D:].long()]
    k = 1.0 / math.sqrt(cfg.layer_attn_cfg(layer).pool)
    salt = 3 + {"tied": 0, "k": 1, "q": 2, "wq": 2}[side]
    allow = stt.row_coin(rows.numel(), step, salt, dev) < stt.allowed(
        step, total_steps, cfg.rw_swap_end)
    # W_Q prices (seam/rw_price.py, table "wq"; head attention only): this
    # block's in-degree counts BEFORE the pass, stateless (beta only), the
    # gate's call pattern (priced admission / seeding are no-ops unless
    # their own flags are set). Rank-identical: integer counts of adj.
    pr = None
    if side == "wq":
        from seam import rw_price
        if rw_price.on(cfg, "wq"):
            pr = rw_price.Pricer(cfg, "wq", [block], [adj], m, rows.numel(),
                                 first=1)
            pr.refuse(res, at[:, 1:D], step, salt)
            pr.seed(res, step, salt)
    ns = 0
    for rep in range(max(1, int(cfg.rw_max_swaps))):
        if rep:                          # the swapped slots' new weights
            w_live = sum(g.data[rows].abs() for g in gains) / ng
        do, drop, grow, w_new = stt.decide(
            ev, ev2, age, w_live, wbar_shadow, D=D, world=world,
            scale=scale * k, t0=cfg.rw_t0, trial=cfg.rw_trial, first=1,
            allow=allow, stats=stats, count_rows=rep == 0,
            price=(None if pr is None else
                   (pr.at(at[:, :D]), pr.at(at[:, D:]))),
            price_sig=bool(getattr(cfg, "rw_price_sig", True)))
        sr = do.nonzero(as_tuple=True)[0]
        nsr = int(sr.numel())
        if not nsr:
            break
        ns += nsr
        _, new_ids = stt.swap_slots(at, ev, ev2, age, sr, drop, grow)
        d_ = drop[sr, None]
        asr = a[sr]
        asr.scatter_(1, d_, new_ids.to(a.dtype))
        a[sr] = asr
        srow = rows[sr]
        for g in gains:
            gg = g.data[srow]
            gg.scatter_(1, d_, w_new[sr, None].to(gg.dtype))
            g.data[srow] = gg
        for mom in moms:
            if mom is not None:
                mm = mom[srow]
                mm.scatter_(1, d_, torch.zeros_like(mm.gather(1, d_)))
                mom[srow] = mm
    stt.decay(ev, ev2, age, cfg.qk_ev_decay)
    # admission every phase; re-sorts every row's shadow (which also
    # restores the sort after the swap's exchange)
    admit_nominees(at, ev, ev2, res, grace, scfg, rows=None, stats=stats,
                   age=age)
    adj[rows] = a
    at_full[rows] = at
    ev_full[rows] = ev
    ev2_full[rows] = ev2
    age_full[rows] = age.to(age_full.dtype)
    res_full[rows] = res
    grace_full[rows] = grace
    _stat_add(stats, "swaps", ns)
    return ns
