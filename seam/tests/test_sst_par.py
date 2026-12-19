"""The sparse MLP kernels' parallel layouts (kernels/cuda/sparse_mlp.cu)
against their reference layouts (env switches read per call):

  sst_tread_fwd PAR (SEAM_SST_TREAD_REF=1 = the single-owner walk):
      bit for bit, both lookups, fp32 and bf16 tables.
"""

import pytest
import torch

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _ext():
    from seam.kernels.sparse_mlp_ext import _load
    ext = _load()
    if ext is None:
        pytest.skip("sparse_mlp ext")
    return ext


def _read_problem(seed, N, K, D, m, NT, KH, dt):
    g = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(m, generator=g)[:K].sort().values
                       for _ in range(N)]).to(torch.int32).cuda()
    a = torch.randint(0, NT, (m, D), generator=g, dtype=torch.int32).cuda()
    w = torch.randn(m, D, generator=g).to(dt).cuda()
    nidx = torch.stack([torch.randperm(NT, generator=g)[:KH].sort().values
                        for _ in range(N)]).to(torch.int32)
    nidx[:, -5:] = NT                                  # sentinel padding
    nidx = nidx.cuda()
    h = torch.randn(N, KH, generator=g).cuda()
    h[0, :9] = 0.0
    return idx, a, w, nidx, h


@gpu
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("K,D,KH,NT", [(64, 32, 1024, 32768),
                                       (128, 16, 512, 4096),
                                       (96, 32, 1024, 2048),    # > the cap
                                       (64, 32, 4096, 100000)])
def test_tread_fwd_par_is_the_owner_walk(monkeypatch, dt, K, D, KH, NT):
    ext = _ext()
    idx, a, w, nidx, h = _read_problem(K + D + KH, 48, K, D, 4096, NT, KH,
                                       dt)
    outs = []
    for ref in (True, False):
        if ref:
            monkeypatch.setenv("SEAM_SST_TREAD_REF", "1")
        else:
            monkeypatch.delenv("SEAM_SST_TREAD_REF", raising=False)
        z0 = ext.sst_tread_fwd(idx, a, w, nidx, h)
        z1 = (ext.sst_tread_fwd_bm(idx, a, w, nidx, h, NT)
              if NT <= (1 << 17) else z0)
        outs.append((z0, z1))
    assert bool((outs[0][0] != 0).any())
    for x, y in zip(outs[0], outs[1]):
        assert torch.equal(x, y)


@gpu
@pytest.mark.parametrize("fuse", [True, False])
@pytest.mark.parametrize("S,D,KO,NT", [(128, 32, 1024, 32768),
                                       (96, 32, 512, 4096),
                                       (200, 16, 1024, 65536)])
def test_256_thread_builds_are_the_512_thread_ones(monkeypatch, fuse, S, D,
                                                   KO, NT):
    """SEAM_SST_T512=1 keeps the 512-thread sst_bwd / sst_tread_fwd /
    sst_tread_bwd (the reference of the 256-thread builds): the drive
    backward's source gradients, gain terms and d gamma bit for bit, the
    read bit for bit, the atomically summed outputs at fp32 rounding."""
    ext = _ext()
    g = torch.Generator().manual_seed(S + KO)
    N, m = 64, 4096
    idx = torch.stack([torch.randperm(m, generator=g)[:S].sort().values
                       for _ in range(N)]).to(torch.int32).cuda()
    val = torch.randn(N, S, generator=g).cuda()
    gain = (1 + 0.1 * torch.randn(m, generator=g)).cuda()
    a1 = torch.randint(0, NT, (m, D), generator=g, dtype=torch.int32).cuda()
    g1 = torch.randn(m, D, generator=g).cuda()
    nidx = torch.stack([torch.randperm(NT, generator=g)[:KO].sort().values
                        for _ in range(N)]).to(torch.int32).cuda()
    du = torch.randn(N, KO, generator=g).cuda()
    one = torch.ones(1, device="cuda")
    h = torch.randn(N, KO, generator=g).cuda()
    oi = idx[:, :64].contiguous()
    dz = torch.randn(N, 64, generator=g).cuda()
    outs = []
    for ref in (True, False):
        if ref:
            monkeypatch.setenv("SEAM_SST_T512", "1")
        else:
            monkeypatch.delenv("SEAM_SST_T512", raising=False)
        b = ext.sst_bwd_bm(idx, val, gain, a1, g1, None, nidx, du, one,
                           1e-6, True, NT, fuse)
        z = ext.sst_tread_fwd_bm(oi, a1, g1, nidx, h, NT)
        t = ext.sst_tread_bwd_bm(oi, a1, g1, nidx, h, dz, NT)
        outs.append((b, z, t))
    (b0, z0, t0), (b1, z1, t1) = outs
    for q in (1, 3, 4):                    # dsval, dgain_c, dgamma_tok
        assert torch.equal(b0[q], b1[q]), q
    assert (b0[0] - b1[0]).abs().max() <= 2e-6 * b0[0].abs().max()
    assert torch.equal(z0, z1)
    for x, y in zip(t0, t1):
        assert (x - y).abs().max() <= 2e-6 * x.abs().max().clamp_min(1e-9)
