"""gate_bwd's V2 layout (kernels/cuda/gate_bwd.cu, the default) against V1
(SEAM_GATE_BWD_REF=1, the reference): dvh and the reservoirs (race and
legacy nomination) bit for bit; dgadj, ev and ev2 hold the same additions
in another atomic order, so they are compared at fp32 rounding."""

import pytest
import torch

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _problem(seed, N, K, KO, m, D, C, nid, dt=torch.float32):
    from seam.gate_rewire import sort_shadow
    g = torch.Generator().manual_seed(seed)
    dev = "cuda"
    idx = torch.stack([torch.randperm(m, generator=g)[:K].sort().values
                       for _ in range(N)]).to(torch.int32).to(dev)
    val = torch.randn(N, K, generator=g).to(dev)
    val[0, :5] = 0.0
    gain = (1 + 0.1 * torch.randn(m, generator=g)).to(dt).to(dev)
    adj = torch.randint(0, nid, (m, D), generator=g, dtype=torch.int32).to(dev)
    gadj = (torch.randn(m, D, generator=g) * 0.3).to(dt).to(dev)
    tr = torch.randint(0, nid, (m, C), generator=g, dtype=torch.int32).to(dev)
    tr[:, :D] = adj
    sort_shadow(D, tr)
    oi = torch.stack([torch.randperm(nid, generator=g)[:KO].sort().values
                      for _ in range(N)]).to(torch.int32).to(dev)
    ddg = torch.randn(N, KO, generator=g).to(dev)
    ddg[1, :7] = 0.0
    return idx, val, gain, adj, gadj, tr, oi, ddg


def _run(monkeypatch, ref, prob, m, C, P, ev, race, seed, diag_unit):
    from seam.kernels import gate_cuda
    if ref:
        monkeypatch.setenv("SEAM_GATE_BWD_REF", "1")
    else:
        monkeypatch.delenv("SEAM_GATE_BWD_REF", raising=False)
    idx, val, gain, adj, gadj, tr, oi, ddg = prob
    z = lambda: torch.zeros(m, C, device="cuda")
    e, e2 = (z(), z()) if ev else (None, None)
    res = torch.zeros(m, P, dtype=torch.int64, device="cuda")
    dg, dvh = gate_cuda.gate_bwd(idx, val, gain, gadj, adj, oi, ddg,
                                 tr if ev else None, e, e2, None, res,
                                 seed=seed, diag_unit=diag_unit, race=race)
    return dg, dvh, e, e2, res


def _close(a, b):
    if a is None:
        assert b is None
        return
    assert float((a - b).abs().max()) <= 1e-6 * float(a.abs().max())


@gpu
@pytest.mark.parametrize("case", [
    # (N, K, KO, m, D, C, nid, P, ev, race, diag_unit, dtype)
    (256, 128, 64, 8192, 8, 32, 8192, 24, True, True, False, "fp32"),
    (256, 128, 64, 8192, 8, 32, 512, 24, True, True, False, "fp32"),
    (256, 128, 64, 8192, 8, 32, 512, 24, True, False, False, "fp32"),
    (128, 96, 112, 4096, 8, 40, 300, 24, True, False, True, "bf16"),
    (128, 96, 128, 4096, 8, 40, 300, 24, True, True, True, "bf16"),
    (128, 128, 64, 4096, 8, 32, 400, 24, False, False, False, "fp32"),
    (64, 64, 256, 4096, 16, 64, 700, 32, True, True, False, "bf16"),
])
def test_gate_bwd_v2_matches_v1(monkeypatch, case):
    from seam import rw_race as rr
    from seam.config import SeamConfig
    from seam.kernels import gate_cuda
    if not gate_cuda.available():
        pytest.skip("gate ext")
    N, K, KO, m, D, C, nid, P, ev, race, diag_unit, dt = case
    dt = torch.bfloat16 if dt == "bf16" else torch.float32
    prob = _problem(N + K + nid, N, K, KO, m, D, C, nid, dt)
    args = None
    if race:
        cfg = SeamConfig(m=m, K=8, L=1, T=32, d=32, pool=8, nu=2,
                         mlp_delta=8, mlp="gated_sparse", gate_track=32,
                         gate_admit=2, vocab_size=64, vocab_size_padded=64,
                         embed_win=1, qk_delta=4, qk_k=4, C_chunk=32,
                         kv_evict_every=32, gate_props=P, refresh_every=32,
                         gate_admit_every=1)
        args = rr.gate_args(cfg, 48, 3, micro=1, rank=0)
    out1 = _run(monkeypatch, True, prob, m, C, P, ev, args, 7, diag_unit)
    out2 = _run(monkeypatch, False, prob, m, C, P, ev, args, 7, diag_unit)
    dg1, dvh1, e1, e21, res1 = out1
    dg2, dvh2, e2, e22, res2 = out2
    assert torch.equal(dvh1, dvh2)
    assert torch.equal(res1, res2)
    assert bool((res1 != 0).any())
    _close(dg1, dg2)
    _close(e1, e2)
    _close(e21, e22)
    # every slot that got evidence in one got it in the other
    if ev:
        assert torch.equal(e1 != 0, e2 != 0)
    assert bool((dg1 != 0).any())
