"""Shared-draw race nomination (cfg.rw_race; kernels/cuda/rw_race.cuh,
seam/rw_race.py). Pinned:

  1. the window schedule equals the python refresh schedules (CPU);
  2. gate_bwd's race == the torch reference (reservoir, tie-aware), never
     nominates a tracked target, and leaves the gradients/evidence of the
     legacy path untouched;
  3. qk_bwd_ev's race == the reference, gradients untouched;
  4. the per-row law: across windows, bucket b of row i holds j with
     probability W_ij / sum_{j' in b} W_ij' (W summed over tokens).
"""

import pytest
import torch

from seam import rw_race as rr
from seam.config import SeamConfig


def _cfg(**kw):
    base = dict(m=4096, K=8, L=1, T=32, d=32, pool=8, nu=2, mlp_delta=8,
                mlp="gated_sparse", gate_track=32, gate_admit=2,
                vocab_size=64, vocab_size_padded=64, embed_win=1, qk_delta=4,
                qk_k=4, C_chunk=32, kv_evict_every=32, gate_props=24)
    base.update(kw)
    return SeamConfig(**base)


@pytest.mark.parametrize("A", [1, 4])
def test_gate_window_matches_admission_schedule(A):
    cfg = _cfg(gate_admit_every=A, refresh_every=32)
    rows = torch.arange(300)
    R = cfg.refresh_every
    adm = torch.zeros(300, dtype=torch.int64)       # admissions so far
    for step in range(0, 600):
        args = rr.gate_args(cfg, step, 0, micro=0, rank=0)
        assert torch.equal(rr.window(args, rows), adm), step
        # model._gate_rewire_step, after this step's backward
        phase = (rows * 2654435761) % R == (step % R)
        if (step // R) % A == 0:
            adm += phase.to(torch.int64)


def test_qk_window_matches_batched_schedule():
    cfg = _cfg(qk_rewire_every=32, qk_refresh_batch=8)
    rows = torch.arange(300)
    E, B = 32, 8
    adm = torch.zeros(300, dtype=torch.int64)
    for step in range(0, 400):
        ak, aq = rr.qk_args(cfg, step, 3, micro=0, rank=0)
        assert ak[2] == aq[2] and ak[1] != aq[1]     # shared buckets, own draws
        assert torch.equal(rr.window(ak, rows), adm), step
        if (step + 1) % B == 0:                     # qk_rewire.refresh_block
            hit = torch.zeros(300, dtype=torch.bool)
            for k in range(B):
                hit |= rows % E == (step - k) % E
            adm += hit.to(torch.int64)


def test_seeds_differ_by_micro_and_rank_but_buckets_do_not():
    cfg = _cfg()
    a = rr.gate_args(cfg, 10, 2, micro=0, rank=0)
    b = rr.gate_args(cfg, 10, 2, micro=1, rank=0)
    c = rr.gate_args(cfg, 10, 2, micro=0, rank=1)
    assert len({a[1], b[1], c[1]}) == 3
    assert a[2] == b[2] == c[2]
    assert rr.gate_args(cfg, 10, 3, 0, 0)[2] != a[2]


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _gate_problem(seed=0, N=96, K=128, m=4096, D=8, C=32, P=24, nid=None):
    from seam.gate_rewire import sort_shadow
    g = torch.Generator().manual_seed(seed)
    dev = "cuda"
    idx = torch.stack([torch.randperm(m, generator=g)[:K].sort().values
                       for _ in range(N)]).to(torch.int32).to(dev)
    val = torch.randn(N, K, generator=g).to(dev)
    val[0, :5] = 0.0                                   # zero-valued entries
    gain = (1 + 0.1 * torch.randn(m, generator=g)).to(dev)
    nid = m if nid is None else nid
    adj = torch.randint(0, nid, (m, D), generator=g, dtype=torch.int32).to(dev)
    gadj = (torch.randn(m, D, generator=g) * 0.3).to(dev)
    tr = torch.randint(0, nid, (m, C), generator=g, dtype=torch.int32).to(dev)
    tr[:, :D] = adj
    sort_shadow(D, tr)
    oi = torch.stack([torch.randperm(nid, generator=g)[:K].sort().values
                      for _ in range(N)]).to(torch.int32).to(dev)
    ddg = torch.randn(N, K, generator=g).to(dev)
    ddg[1, :7] = 0.0                                   # no-gradient survivors
    return idx, val, gain, adj, gadj, tr, oi, ddg, (N, K, m, D, C, P)


def _gate_xhat(idx, val, gain):
    r = torch.rsqrt((val * val).mean(-1, keepdim=True).clamp_min(1e-30))
    return val * r * gain[idx.long()]


def _tracked(tr, rows, oi):
    # [N, K, KO]: survivor jp already in row's tracked set
    trs = tr[rows.long()]                              # [N, K, C]
    return (trs[:, :, :, None] == oi[:, None, None, :]).any(2)


def _cmp_res(res_ref, res_k, ktol=1e-5, idtol=0.995):
    from seam.kernels.nominate import unpack_reservoir
    ids_r, pr_r = unpack_reservoir(res_ref)
    ids_k, pr_k = unpack_reservoir(res_k)
    assert torch.equal(res_ref == 0, res_k == 0)
    krel = ((pr_r.abs() - pr_k.abs()).abs()
            / pr_r.abs().clamp_min(1e-30)).masked_fill(res_ref == 0, 0)
    assert float(krel.max()) < ktol
    assert float((ids_r == ids_k).float().mean()) >= idtol


@gpu
@pytest.mark.parametrize("step,A", [(5, 1), (40, 1), (77, 4), (1000, 1)])
def test_gate_race_matches_reference(step, A):
    from seam.kernels import gate_cuda
    if not gate_cuda.available():
        pytest.skip("gate ext")
    idx, val, gain, adj, gadj, tr, oi, ddg, dims = _gate_problem(step)
    N, K, m, D, C, P = dims
    cfg = _cfg(refresh_every=32, gate_admit_every=A)
    args = rr.gate_args(cfg, step, 5, micro=2, rank=1)
    z = lambda: torch.zeros(m, C, device="cuda")
    ev_r, ev2_r, ev_c, ev2_c = z(), z(), z(), z()
    res_l = torch.zeros(m, P, dtype=torch.int64, device="cuda")
    res_c = torch.zeros(m, P, dtype=torch.int64, device="cuda")
    dg_l, dvh_l = gate_cuda.gate_bwd(idx, val, gain, gadj, adj, oi, ddg, tr,
                                     ev_r, ev2_r, None, res_l, seed=step)
    dg_c, dvh_c = gate_cuda.gate_bwd(idx, val, gain, gadj, adj, oi, ddg, tr,
                                     ev_c, ev2_c, None, res_c, race=args)
    # the race changes nomination only
    assert torch.equal(dvh_l, dvh_c)
    for a, b in ((dg_l, dg_c), (ev_r, ev_c), (ev2_r, ev2_c)):
        assert float((a - b).abs().max()) <= 1e-6 * float(a.abs().max())
    xh = _gate_xhat(idx, val, gain)
    res_r = torch.zeros_like(res_c)
    rr.race_nominate_ref(args, idx.long(), xh, oi, ddg,
                         _tracked(tr, idx, oi), res_r)
    _cmp_res(res_r, res_c)
    # tracked targets never nominated
    from seam.kernels.nominate import unpack_reservoir
    nid, _ = unpack_reservoir(res_c)
    rows = (nid >= 0).any(1).nonzero().squeeze(1)
    hit = (tr[rows][:, :, None] == nid[rows][:, None, :]).any(1)
    assert not bool((hit & (nid[rows] >= 0)).any())
    # deterministic
    res_d = torch.zeros_like(res_c)
    gate_cuda.gate_bwd(idx, val, gain, gadj, adj, oi, ddg, tr, z(), z(), None,
                       res_d, race=args)
    assert torch.equal(res_c, res_d)
    # more candidates than the legacy top-32 cut: every row nominates into
    # (nearly) every bucket
    assert float((res_c[idx[2:].long().reshape(-1)] != 0).float().mean()) > 0.9


@gpu
def test_gate_race_two_windows_in_one_token():
    """A step mid-period splits a token's rows across two windows (two
    bucket orderings); the reference covers both."""
    from seam.kernels import gate_cuda
    if not gate_cuda.available():
        pytest.skip("gate ext")
    idx, val, gain, adj, gadj, tr, oi, ddg, dims = _gate_problem(3)
    N, K, m, D, C, P = dims
    cfg = _cfg(refresh_every=32, gate_admit_every=1)
    args = rr.gate_args(cfg, 48, 0, micro=0, rank=0)
    w = rr.window(args, idx.long())
    assert int(w.min()) != int(w.max())
    res_c = torch.zeros(m, P, dtype=torch.int64, device="cuda")
    gate_cuda.gate_bwd(idx, val, gain, gadj, adj, oi, ddg, tr,
                       torch.zeros(m, C, device="cuda"),
                       torch.zeros(m, C, device="cuda"), None, res_c,
                       race=args)
    res_r = torch.zeros_like(res_c)
    rr.race_nominate_ref(args, idx.long(), _gate_xhat(idx, val, gain), oi,
                         ddg, _tracked(tr, idx, oi), res_r)
    _cmp_res(res_r, res_c)


@gpu
def test_qk_race_matches_reference():
    from seam.kernels import qk_cuda
    if not qk_cuda.available():
        pytest.skip("qk ext")
    ext = qk_cuda._load()
    g = torch.Generator().manual_seed(11)
    dev = "cuda"
    N, K, KO, D, C, P, m = 512, 32, 32, 32, 64, 32, 4096
    idx = torch.rand(N, m, generator=g).topk(K, -1).indices.sort(-1).values \
        .to(dev, torch.int32)
    xc = torch.randn(N, K, generator=g).to(dev)
    adj = torch.randint(0, m, (m, D), generator=g).to(dev, torch.int32)
    gq = torch.randn(m, D, generator=g).to(dev)
    gk = torch.randn(m, D, generator=g).to(dev)
    qi = torch.rand(N, m, generator=g).topk(KO, -1).indices.to(dev, torch.int32)
    ki = torch.rand(N, m, generator=g).topk(KO, -1).indices.to(dev, torch.int32)
    dq = torch.randn(N, KO, generator=g).to(dev)
    dk = torch.randn(N, KO, generator=g).to(dev)
    tk = torch.randint(0, m, (m, C), generator=g).to(dev, torch.int32)
    tq = torch.randint(0, m, (m, C), generator=g).to(dev, torch.int32)
    # plant tracked hits: some winners already tracked by their lanes' rows
    for n in range(0, N, 3):
        tk[idx[n, 0].long(), 5] = ki[n, 0]
        tq[idx[n, 1].long(), 7] = qi[n, 2]
    cfg = _cfg(qk_rewire_every=32, qk_refresh_batch=8)
    step = 45
    ak, aq = rr.qk_args(cfg, step, 7, micro=3, rank=2)

    def run(race):
        z = lambda: torch.zeros(m, C, device=dev)
        evk, ev2k, evq, ev2q = z(), z(), z(), z()
        rk = torch.zeros(m, P, dtype=torch.int64, device=dev)
        rq = torch.zeros(m, P, dtype=torch.int64, device=dev)
        d_in = torch.empty(N, K, device=dev)
        dgq = torch.zeros_like(gq)
        dgk = torch.zeros_like(gk)
        ext.qk_bwd_ev(idx, xc, adj, gq, gk, qi, ki, dq, dk, d_in, dgq, dgk,
                      tk, evk, ev2k, rk, tq, evq, ev2q, rq, 100, 101,
                      *(race or ([], [])))
        return d_in, dgq, dgk, evk, ev2k, evq, ev2q, rk, rq

    leg = run(None)
    rac = run((ak, aq))
    assert torch.equal(leg[0], rac[0])
    for a, b in zip(leg[1:7], rac[1:7]):
        assert float((a - b).abs().max()) <= 1e-6 * float(a.abs().max())
    r = torch.rsqrt((xc * xc).mean(-1, keepdim=True).clamp_min(1e-30))
    xh = xc * r
    for args, oi, d, trk, res in ((ak, ki, dk, tk, rac[7]),
                                  (aq, qi, dq, tq, rac[8])):
        ref = torch.zeros_like(res)
        rr.race_nominate_ref(args, idx.long(), xh, oi, d,
                             _tracked(trk, idx, oi), ref)
        _cmp_res(ref, res, ktol=1e-6, idtol=0.995)


@gpu
def test_race_per_row_law():
    """Exponential race across tokens: bucket b of the probe row ends the
    window holding j with probability W_j / sum_{j' in b} W_j',
    W_j = sum_n |x_n| |delta_nj| (gate kernel, many independent draws)."""
    from seam.kernels import gate_cuda
    if not gate_cuda.available():
        pytest.skip("gate ext")
    g = torch.Generator().manual_seed(5)
    dev = "cuda"
    N, K, KO, m, D, C, P = 6, 4, 64, 512, 4, 8, 4
    pool = 96                                          # candidate ids
    probe = 300
    idx = torch.stack([torch.cat([torch.tensor([probe]),
                                  torch.randperm(200, generator=g)[:K - 1]])
                       .sort().values for _ in range(N)]).to(torch.int32)
    val = (torch.rand(N, K, generator=g) + 0.2)
    gain = torch.ones(m)
    oi = torch.stack([torch.randperm(pool, generator=g)[:KO].sort().values
                      for _ in range(N)]).to(torch.int32)
    ddg = torch.rand(N, KO, generator=g) ** 2 + 0.01
    adj = torch.full((m, D), 511, dtype=torch.int32)   # never a survivor
    tr = torch.full((m, C), 511, dtype=torch.int32)
    idx, val, gain, oi, ddg, adj, tr = (t.to(dev) for t in
                                        (idx, val, gain, oi, ddg, adj, tr))
    gadj = torch.zeros(m, D, device=dev)
    xh = _gate_xhat(idx, val, gain)
    pr = (idx == probe).nonzero()
    W = torch.zeros(pool, dtype=torch.float64)
    for n, kp in pr.tolist():
        W.index_add_(0, oi[n].long().cpu(),
                     (xh[n, kp].abs() * ddg[n].abs()).double().cpu())
    cfg = _cfg(m=m, refresh_every=32, gate_admit_every=1, gate_props=P)
    base = rr.gate_args(cfg, 0, 0, 0, 0)
    # fix the bucket map (same bseed + window), vary only the draws
    b_of = None
    T = 6000
    wins = torch.zeros(pool, dtype=torch.float64)
    for trial in range(T):
        args = list(base)
        args[1] = rr.mix32(trial * 7919 + 13)
        res = torch.zeros(m, P, dtype=torch.int64, device=dev)
        gate_cuda.gate_bwd(idx, val, gain, gadj, adj, oi, ddg, tr,
                           torch.zeros(m, C, device=dev),
                           torch.zeros(m, C, device=dev), None, res,
                           race=args)
        j = (res[probe] & ((1 << 30) - 1)).cpu()
        wins.index_add_(0, j.long(), torch.ones(P, dtype=torch.float64))
        if b_of is None:
            ids = torch.arange(pool)
            w0 = rr.window(args, torch.tensor([probe]))
            salt = rr._salt(args, w0)
            b_of = (rr._tmix(ids ^ salt) % P).long()
    p = rr.expected_share(W, b_of, P)
    emp = wins / T
    sd = (p * (1 - p) / T).sqrt()
    z = ((emp - p).abs() / sd.clamp_min(1e-9))[W > 0]
    assert float(z.max()) < 5.0, float(z.max())
    assert float(emp[W == 0].sum()) == 0.0
