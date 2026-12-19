"""GatedSparseMLP: fused site vs the fp64 oracle, both value
forms, plus the neuron-list padding contract."""

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _avail():
    if not torch.cuda.is_available():
        return False
    from seam.kernels import sparse_mlp_ext, gate_cuda
    return sparse_mlp_ext.available() and gate_cuda.available()


cuda_ext = pytest.mark.skipif(not _avail(), reason="needs the CUDA extensions")


def _shapes(N, K, m, Nh, Dg, D1, D2, seed=0, dev="cuda", prod=False):
    g = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(m, generator=g)[:K].sort().values
                       for _ in range(N)]).int().to(dev)
    val = torch.randn(N, K, generator=g).to(dev)
    gain = (1 + 0.1 * torch.randn(m, generator=g)).to(dev)
    adj_g = torch.randint(0, m, (m, Dg), generator=g, dtype=torch.int32)
    adj_g[:, 0] = torch.arange(m, dtype=torch.int32)          # identity slot
    gadj = torch.randn(m, Dg, generator=g) * 0.3
    gadj[:, 0] = 1.0
    a1 = torch.randint(0, Nh, (m, D1), generator=g, dtype=torch.int32)
    g1 = torch.randn(m, D1, generator=g) * 0.3
    a2 = torch.randint(0, Nh, (m, D2), generator=g, dtype=torch.int32)
    g2 = torch.randn(m, D2, generator=g) * 0.3
    gam = torch.tensor(0.5)
    gp = torch.tensor(0.7)
    out = [idx, val, gain, adj_g.to(dev), gadj.to(dev), a1.to(dev), g1.to(dev),
           a2.to(dev), g2.to(dev), gam.to(dev), gp.to(dev)]
    if prod:
        av = a1.clone()
        av[:, D1 // 2:] = torch.randint(0, Nh, (m, D1 - D1 // 2), generator=g,
                                        dtype=torch.int32)   # partly diverged
        vw = torch.randn(m, D1, generator=g) * 0.3
        out += [av.to(dev), vw.to(dev)]
    return out


@cuda_ext
@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("prod", [False, True])
@pytest.mark.parametrize("shape", [(32, 128, 8192, 8192, 8, 32, 32),
                                   (16, 128, 8192, 4096, 8, 16, 8),
                                   (32, 64, 8192, 4096, 8, 32, 32),
                                   (32, 32, 8192, 4096, 8, 32, 32),
                                   (32, 32, 8192, 4096, 32, 128, 32)])
def test_fused_matches_fp64_reference(shape, prod, gate):
    from seam.reference.gated_sparse_mlp import sparse_mlp2_site as ref
    from seam.kernels.gated_sparse_mlp import sparse_mlp2_site as fused
    N, K, m, Nh, Dg, D1, D2 = shape
    parts = _shapes(N, K, m, Nh, Dg, D1, D2, seed=3, prod=prod)
    idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gam, gp = parts[:11]
    av, vw = (parts[11], parts[12]) if prod else (None, None)
    learn = [val, gain, gadj, g1, g2, gam, gp] + ([vw] if prod else [])
    A = [t.clone().double().requires_grad_(True) for t in learn]
    B = [t.clone().requires_grad_(True) for t in learn]
    def call(f, L, **kw):
        return f(idx, L[0], L[1], adj_g, L[2], a1, L[3], a2, L[4], L[5], L[6],
                 av=av, vw=(L[7] if prod else None), n_h=Nh, gate=gate, **kw)
    oi_r, y_r = call(ref, A)
    oi_f, y_f = call(fused, B)
    assert torch.equal(oi_r.int(), oi_f.int())
    assert (y_r.float() - y_f).abs().max() < 2e-4, (y_r.float() - y_f).abs().max()
    gr = torch.randn_like(y_f)
    (y_r * gr.double()).sum().backward()
    (y_f * gr).sum().backward()
    names = ["val", "gain", "gadj", "g1", "g2", "gamma", "gamma_p"] + (["vw"] if prod else [])
    for nm, x, y in zip(names, A, B):
        s = x.grad.float().abs().max().clamp_min(1e-9)
        rel = ((x.grad.float() - y.grad).abs().max() / s).item()
        assert rel < 2e-4, (nm, rel)
        assert y.grad.abs().sum() > 0, nm


@cuda_ext
def test_soft_cap_matches_reference():
    """n_cap keeps the top-n_cap driven neurons by |u| in both implementations."""
    from seam.reference.gated_sparse_mlp import sparse_mlp2_site as ref
    from seam.kernels.gated_sparse_mlp import sparse_mlp2_site as fused
    N, K, m, Nh, Dg, D1, D2 = 16, 128, 8192, 8192, 8, 32, 32
    idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gam, gp = _shapes(
        N, K, m, Nh, Dg, D1, D2, seed=8)
    A = [t.clone().double().requires_grad_(True) for t in (val, g1, g2)]
    B = [t.clone().requires_grad_(True) for t in (val, g1, g2)]
    oi_r, y_r = ref(idx, A[0], gain, adj_g, gadj, a1, A[1], a2, A[2], gam, gp,
                    n_h=Nh, n_cap=1024)
    oi_f, y_f = fused(idx, B[0], gain, adj_g, gadj, a1, B[1], a2, B[2], gam, gp,
                      n_h=Nh, n_cap=1024)
    assert torch.equal(oi_r.int(), oi_f.int())
    assert (y_r.float() - y_f).abs().max() < 2e-4
    gr = torch.randn_like(y_f)
    (y_r * gr.double()).sum().backward(); (y_f * gr).sum().backward()
    for x, y in zip(A, B):
        s = x.grad.float().abs().max().clamp_min(1e-9)
        assert ((x.grad.float() - y.grad).abs().max() / s) < 2e-4


@cuda_ext
def test_neuron_list_is_every_driven_neuron():
    """k_out = K*D1 on the half-A kernel returns every driven neuron, sentinel
    padded, exact vs a dense segment sum."""
    from seam.kernels.sparse_mlp_ext import _load
    ext = _load()
    N, K, m, Nh, D = 16, 128, 65536, 65536, 32
    idx, val, gain, *_ = _shapes(N, K, m, Nh, 8, D, 8, seed=5)
    a1 = torch.randint(0, Nh, (m, D), device="cuda", dtype=torch.int32)
    g1 = torch.randn(m, D, device="cuda") * 0.1
    one = torch.ones(1, device="cuda")
    oi, ov = ext.sst_fwd(idx, val, gain, a1, g1, None, None, one, K * D, Nh,
                         0.0, True, 0.0)
    live = oi < Nh
    assert bool((ov[~live] == 0).all()) and bool((oi[:, 1:] >= oi[:, :-1]).all())
    il = idx.long()
    r = val.pow(2).mean(-1, keepdim=True).clamp_min(1e-30).rsqrt()
    xh = val * r * gain[il]
    tgt = a1.long()[il].reshape(N, K * D)
    u = torch.zeros(N, Nh, device="cuda").scatter_add_(
        1, tgt, g1[il].reshape(N, K * D) * xh.repeat_interleave(D, 1))
    assert int(live.sum()) == int((u != 0).sum())
    got = torch.zeros_like(u)
    rows = torch.arange(N, device="cuda").unsqueeze(1).expand_as(oi)
    got[rows[live], oi[live].long()] = ov[live]
    assert (got - u).abs().max() < 1e-5
    out = ext.sst_gather_sum(idx, a1, g1, oi.contiguous(), xh.contiguous())
    assert (out - ov).abs().max() < 1e-5


@cuda_ext
@pytest.mark.parametrize("n_live", [1, 4, 12, 40])
def test_tie_heavy_rows_keep_every_entry_above_threshold(n_live):
    """Rows with few nonzero entries (zero-valued fill
    entries) have fewer than K nonzero gate candidates, so the K-th gate is
    0 and most candidates TIE at the threshold. Every nonzero candidate
    must win and only the remaining slots go to the zero ties, smallest id
    first (regression: the >= thr emit let low-id zero ties evict nonzero
    candidates). Also exercises the sst neuron cap at ties."""
    from seam.reference.gated_sparse_mlp import sparse_mlp2_site as ref
    from seam.kernels.gated_sparse_mlp import sparse_mlp2_site as fused
    N, K, m, Nh, Dg, D1, D2 = 32, 128, 8192, 8192, 8, 32, 32
    idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gam, gp = _shapes(
        N, K, m, Nh, Dg, D1, D2, seed=11)
    g = torch.Generator().manual_seed(1)
    keep = torch.stack([torch.randperm(K, generator=g)[:n_live]
                        for _ in range(N)]).cuda()
    mask = torch.zeros(N, K, device="cuda").scatter_(1, keep, 1.0)
    val = val * mask
    for n_cap in (0, 1024):
        oi_r, y_r = ref(idx, val.double(), gain, adj_g, gadj, a1, g1, a2, g2,
                        gam, gp, n_h=Nh, n_cap=n_cap, gate=True)
        oi_f, y_f = fused(idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gam,
                          gp, n_h=Nh, n_cap=n_cap, gate=True)
        assert torch.equal(oi_r.int(), oi_f.int()), n_cap
        assert (y_r.float() - y_f).abs().max() < 2e-4, n_cap
        nz = (y_f != 0).sum(-1)
        assert (nz == (y_r != 0).sum(-1)).all()
        assert (nz >= min(K, n_live)).all()


@cuda_ext
@pytest.mark.parametrize("zeros", [False, True])
@pytest.mark.parametrize("n_cap", [0, 1024])
def test_sort_free_drive_is_the_same_site(n_cap, zeros):
    """cfg.sm_agg = bitmap (kernels/cuda/agg_select.cu) replaces the
    drive's sort: the site returns the same ids, and values and gradients
    at fp32 rounding, also on rows with zero-valued inputs."""
    from seam.kernels import agg_select
    from seam.kernels.gated_sparse_mlp import sparse_mlp2_site as fused
    if agg_select._load() is None:
        pytest.skip("agg_select extension unavailable")
    N, K, m, Nh, Dg, D1, D2 = 64, 128, 8192, 8192, 8, 32, 32
    idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gam, gp = _shapes(
        N, K, m, Nh, Dg, D1, D2, seed=21)
    if zeros:
        g = torch.Generator().manual_seed(2)
        live = torch.randint(1, K, (N, 1), generator=g)
        val = val * (torch.rand(N, K, generator=g).argsort(1) < live).cuda()
    outs = []
    for a in (("sort",), ("bitmap", 0)):
        L = [t.clone().requires_grad_(True) for t in (val, g1, g2, gadj)]
        oi, y = fused(idx, L[0], gain, adj_g, L[3], a1, L[1], a2, L[2], gam,
                      gp, n_h=Nh, n_cap=n_cap, gate=True, agg=a)
        gr = torch.randn(y.shape, generator=torch.Generator().manual_seed(5)
                         ).cuda()
        (y * gr).sum().backward()
        outs.append((oi, y, [t.grad for t in L]))
    (oi0, y0, g0), (oi1, y1, g1_) = outs
    assert torch.equal(oi0, oi1)
    assert (y0 - y1).abs().max() < 1e-5 * y0.abs().max().clamp_min(1.0)
    for x, y in zip(g0, g1_):
        assert (x - y).abs().max() <= 2e-5 * x.abs().max().clamp_min(1e-9)


@cuda_ext
@pytest.mark.parametrize("zeros", [False, True])
@pytest.mark.parametrize("n_cap", [0, 1024])
@pytest.mark.parametrize("Nh", [8192, 100000])
def test_bitmap_lookup_is_the_binary_search(Nh, n_cap, zeros):
    """lookup = "bitmap" (sparse_mlp.cu: a bitmap + rank over the neuron
    ids instead of a binary search in the kept list) finds the same
    positions. Kernel by kernel: the read, and the drive backward's
    single-owner outputs, are bit-identical; what both paths accumulate by
    fp32 atomics (the table gradients, the read backward's dh) is equal at
    rounding. Then the whole site: same outputs, gradients at rounding."""
    from seam.kernels.gated_sparse_mlp import sparse_mlp2_site as fused
    from seam.kernels.sparse_mlp_ext import _load
    ext = _load()
    N, K, m, Dg, D1, D2 = 64, 128, 8192, 8, 32, 32
    idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gam, gp = _shapes(
        N, K, m, Nh, Dg, D1, D2, seed=23)
    if zeros:
        g = torch.Generator().manual_seed(3)
        live = torch.randint(1, K, (N, 1), generator=g)
        val = val * (torch.rand(N, K, generator=g).argsort(1) < live).cuda()
    one = torch.ones(1, device="cuda")
    KO = n_cap or min(4096, K * D1)
    nidx, u = ext.sst_fwd(idx, val, gain, a1, g1, None, None, one, KO, Nh,
                          1e-6, True, 0.0)
    gen = torch.Generator().manual_seed(9)
    h = torch.randn(u.shape, generator=gen).cuda()
    du = torch.randn(u.shape, generator=gen).cuda()
    dz = torch.randn(N, K, generator=gen).cuda()
    oi = idx                                    # any [N, K] source rows
    z0 = ext.sst_tread_fwd(oi, a2, g2, nidx, h)
    z1 = ext.sst_tread_fwd_bm(oi, a2, g2, nidx, h, Nh)
    assert torch.equal(z0, z1)
    b0 = ext.sst_bwd(idx, val, gain, a1, g1, None, nidx, du, one, 1e-6, True)
    b1 = ext.sst_bwd_bm(idx, val, gain, a1, g1, None, nidx, du, one, 1e-6,
                        True, Nh, False)
    for q in (1, 3, 4):                         # dsval, dgain_c, dgamma_tok
        assert torch.equal(b0[q], b1[q]), q
    assert (b0[0] - b1[0]).abs().max() <= 2e-6 * b0[0].abs().max()
    # fused source gradients: a different fixed order, twice the same bits
    b2 = ext.sst_bwd_bm(idx, val, gain, a1, g1, None, nidx, du, one, 1e-6,
                        True, Nh, True)
    b3 = ext.sst_bwd_bm(idx, val, gain, a1, g1, None, nidx, du, one, 1e-6,
                        True, Nh, True)
    for q in (1, 3):
        assert torch.equal(b2[q], b3[q]), q
        assert (b0[q] - b2[q]).abs().max() <= 2e-5 * b0[q].abs().max(), q
    assert torch.equal(b0[4], b2[4])
    t0 = ext.sst_tread_bwd(oi, a2, g2, nidx, h, dz)
    t1 = ext.sst_tread_bwd_bm(oi, a2, g2, nidx, h, dz, Nh)
    for x, y in zip(t0, t1):
        assert (x - y).abs().max() <= 2e-6 * x.abs().max().clamp_min(1e-9)
    s0 = ext.sst_gather_sum(idx, a1, g1, nidx, val.contiguous())
    s1 = ext.sst_gather_sum_bm(idx, a1, g1, nidx, val.contiguous(), Nh)
    assert (s0 - s1).abs().max() <= 2e-6 * s0.abs().max().clamp_min(1e-9)
    outs = []
    for lk in ("search", "bitmap", "bitmap-fused"):
        L = [t.clone().requires_grad_(True) for t in (val, g1, g2, gadj)]
        oi_, y = fused(idx, L[0], gain, adj_g, L[3], a1, L[1], a2, L[2], gam,
                       gp, n_h=Nh, n_cap=n_cap, gate=True, lookup=lk)
        gr = torch.randn(y.shape, generator=torch.Generator().manual_seed(6)
                         ).cuda()
        (y * gr).sum().backward()
        outs.append((oi_, y, [t.grad for t in L]))
    oi0, y0, g0 = outs[0]
    for oi1, y1, g1_ in outs[1:]:
        assert torch.equal(oi0, oi1)
        assert torch.equal(y0, y1)
        for x, y in zip(g0, g1_):
            assert (x - y).abs().max() <= 2e-5 * x.abs().max().clamp_min(1e-9)


@cuda_ext
@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("lookup", ["search", "bitmap-fused"])
def test_fused_glue_is_the_torch_chain(lookup, dtype, gate, monkeypatch):
    """kernels/mlp_glue: the site's elementwise chains as fused kernels. The
    outputs and everything the rewiring evidence reads (x_hat, d z, du) are
    bit-identical to the torch chains (SEAM_MLP_GLUE_REF=1); the gradients
    agree at fp32 rounding."""
    from seam.kernels import mlp_glue
    from seam.kernels.gated_sparse_mlp import sparse_mlp2_site as fused
    if mlp_glue._load() is None:
        pytest.skip(f"mlp_glue extension unavailable: {mlp_glue._err}")
    N, K, m, Nh, Dg, D1, D2 = 96, 128, 8192, 8192, 8, 32, 32
    idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gam, gp = _shapes(
        N, K, m, Nh, Dg, D1, D2, seed=31)
    g = torch.Generator().manual_seed(3)
    # rows with few live inputs (an all-zero row overflows r^3 to nan in
    # the rmsnorm backward of either path)
    val[::7] = val[::7] * (torch.rand(N, K, generator=g)[::7] < 0.1).cuda()
    val[::7, 0] = 1.0
    val = val.to(dtype)

    class Stash:
        _sm_track_pack = None
    outs = []
    for ref in (True, False):
        if ref:
            monkeypatch.setenv("SEAM_MLP_GLUE_REF", "1")
        else:
            monkeypatch.delenv("SEAM_MLP_GLUE_REF")
        L = [t.clone().requires_grad_(True)
             for t in (val, g1, g2, gadj, gain, gam, gp)]
        st = Stash()
        oi, y = fused(idx, L[0], L[4], adj_g, L[3], a1, L[1], a2, L[2], L[5],
                      L[6], n_h=Nh, n_cap=1024, gate=gate, stash_to=st,
                      k_out=64, agg=("bitmap", 0), lookup=lookup)
        gr = torch.randn(y.shape, generator=torch.Generator().manual_seed(5)
                         ).cuda().to(y.dtype)
        (y.float() * gr.float()).sum().backward()
        outs.append((oi, y, [t.grad for t in L], st._sm_stash))
    (oi0, y0, g0, s0), (oi1, y1, g1_, s1) = outs
    assert torch.equal(oi0, oi1)
    assert y0.dtype == y1.dtype and torch.equal(y0, y1)
    for k in ("xhat", "dz", "h", "u", "og", "z"):
        assert torch.equal(s0[k], s1[k]), k
    # du = dh * gelu'(u): dh comes from the read backward's fp32 atomics
    # (not repeatable to the bit in either path); the kernel itself is
    # compared bitwise in test_gelu_grad_mul_bitwise
    assert (s0["du"] - s1["du"]).abs().max() \
        <= 1e-5 * s0["du"].abs().max().clamp_min(1e-9)
    for name, x, y in zip(("val", "g1", "g2", "gadj", "gain", "gamma",
                           "gamma_p"), g0, g1_):
        assert x.shape == y.shape and x.dtype == y.dtype, name
        tol = 3e-2 if (dtype == torch.bfloat16 and name == "val") else 3e-5
        assert (x.float() - y.float()).abs().max() \
            <= tol * x.float().abs().max().clamp_min(1e-9), name


@cuda_ext
def test_gelu_grad_mul_bitwise():
    """mlp_glue.gelu_grad_mul == dh * sparse_mlp_ext._gelu_grad(u), to the
    bit (du feeds the a1s rewiring evidence)."""
    from seam.kernels import mlp_glue
    from seam.kernels.sparse_mlp_ext import _gelu_grad
    ge = mlp_glue._load()
    if ge is None:
        pytest.skip("mlp_glue extension unavailable")
    g = torch.Generator().manual_seed(0)
    u = (torch.randn(1 << 20, generator=g) * 3).cuda()
    u[:8] = torch.tensor([0.0, -0.0, 1e-30, -1e-30, 40.0, -40.0, 6.0, -6.0])
    dh = torch.randn(1 << 20, generator=g).cuda()
    du = torch.empty_like(u)
    ge.gelu_grad_mul(dh, u, du)
    ref = dh * _gelu_grad(u)
    assert torch.equal(du, ref), (int((du != ref).sum()),
                                  (du - ref).abs().max().item())
