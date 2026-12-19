"""kernels/evict_dense: the eviction dump's densify at each token's own
deposit count (densify.py's counted kernels) against the padded path of
model._fused_evict_densify (top-k to a power-of-two width, _Densify) and
against the per-site definition (a densify over every slot)."""

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _stream(B, T, W, m, d, mean_nz, dtype, seed=0):
    from seam import hash as seam_hash
    g = torch.Generator().manual_seed(seed)
    ic = torch.randint(0, m, (B, T, W), generator=g, dtype=torch.int32)
    ec = torch.randn(B, T, W, generator=g)
    keep = torch.rand(B, T, W, generator=g) < mean_nz / W
    ec = ec * keep
    # evicted slots: every nonzero deposit, plus incumbents whose value is
    # exactly 0 (their deposit is 0 too)
    gone = keep | (torch.rand(B, T, W, generator=g) < 0.05)
    ec[0, 0] = 0                       # a token that evicted nothing
    gone[0, 0] = False
    ec[0, 1, :3] = torch.tensor([1.5, -2.0, 0.25])
    ec[0, 1, 3:] = 0                   # ... one with three deposits and
    gone[0, 1] = False                 #     two evicted zeros
    gone[0, 1, :5] = True
    ec[0, 2] = 0                       # ... and one with evicted zeros only
    gone[0, 2] = False
    gone[0, 2, 7:11] = True
    M = seam_hash.sample_M(3, d, max(1, (m - 1).bit_length()), m=m)
    table = seam_hash.packed_table(M, m)
    return ic.cuda(), ec.cuda().to(dtype), gone.cuda(), table.cuda()


def _padded(ic, ec, table, scale):
    """model._fused_evict_densify's padded path."""
    from seam.attention import _Densify
    nz = (ec != 0).sum(-1).max().item()
    kp = 128
    while kp < nz:
        kp *= 2
    if kp < ec.shape[-1]:
        sel = ec.detach().abs().topk(kp, dim=-1).indices
        ic, ec = ic.gather(-1, sel), ec.gather(-1, sel)
    return _Densify.apply(ic, ec, table, scale)


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(2, 64, 1536, 300), (2, 48, 768, 90),
                                   (1, 32, 512, 500)])
def test_counted_densify_is_the_definition(shape, dtype):
    """Output: the padded path's (rounding). Gradient: the per-site
    definition's (one densify over every slot) on EVERY evicted slot,
    zero-valued ones included; none on a survivor's slot."""
    from seam.attention import _Densify
    from seam.kernels import evict_dense
    B, T, W, mean_nz = shape
    m, d = 4096, 256
    ic, ec, gone, table = _stream(B, T, W, m, d, mean_nz, dtype)
    if not evict_dense.usable(ec, table):
        pytest.skip("counted densify unavailable")
    scale = 128 ** -0.5
    g = torch.Generator(device="cuda").manual_seed(1)
    dE = torch.randn(B, T, d, device="cuda", generator=g)
    outs = []
    for fn in (_padded,
               lambda i, e, t, s: evict_dense.evict_densify(i, e, gone, t, s),
               _Densify.apply):
        e = ec.clone().requires_grad_(True)
        E = fn(ic, e, table, scale)
        (E.float() * dE).sum().backward()
        outs.append((E.detach(), e.grad))
    (E0, g0), (E1, g1), (E2, g2) = outs
    assert E1.shape == E0.shape and E1.dtype == E0.dtype
    tol = 2e-2 if dtype == torch.bfloat16 else 2e-6
    den = E0.float().abs().max()
    assert (E0.float() - E1.float()).abs().max() <= tol * den
    assert (E2.float() - E1.float()).abs().max() <= tol * den
    assert (E1[0, 0] == 0).all() and (E1[0, 2] == 0).all()
    live = ec != 0
    assert bool((gone & ~live).any()) and bool((live <= gone).all())
    gden = g2.float().abs().max()
    # the padded path agrees on the nonzero deposits ...
    assert (g0.float() - g1.float())[live].abs().max() <= tol * gden
    # ... and the definition on every evicted slot, zeros included
    assert (g2.float() - g1.float())[gone].abs().max() <= tol * gden
    assert g1[live].float().abs().max() > 0
    assert (g1[gone & ~live] != 0).float().mean() > 0.99
    assert (g1[~gone] == 0).all()                 # survivors: none


@cuda
def test_counted_densify_no_deposits_and_switch(monkeypatch):
    from seam.kernels import evict_dense
    ic, ec, gone, table = _stream(1, 16, 256, 4096, 256, 40, torch.float32)
    if not evict_dense.usable(ec, table):
        pytest.skip("counted densify unavailable")
    assert evict_dense.evict_densify(ic, torch.zeros_like(ec),
                                     torch.zeros_like(gone), table,
                                     0.1) is None
    # evicted zeros only: a zero output that still carries their gradient
    e = torch.zeros_like(ec).requires_grad_(True)
    E = evict_dense.evict_densify(ic, e, gone, table, 0.1)
    assert E is not None and (E == 0).all()
    # a random cotangent: with all-ones, sum_d of d = 256 code signs is
    # exactly 0 for ~5% of the entries
    g = torch.Generator(device="cuda").manual_seed(3)
    (E.float() * torch.randn(E.shape, device="cuda", generator=g)).sum() \
        .backward()
    assert (e.grad[gone] != 0).float().mean() > 0.99
    assert (e.grad[~gone] == 0).all()
    monkeypatch.setenv("SEAM_EVICT_PADDED", "1")
    assert not evict_dense.usable(ec, table)


@cuda
def test_evicted_mask_matches_evicted_values(monkeypatch):
    """evict_dense.evicted: sparse.evicted_values and its mask."""
    from seam.kernels.evict_dense import evicted
    from seam.sparse import evicted_values
    g = torch.Generator().manual_seed(2)
    old = torch.rand(3, 20, 64, generator=g).argsort(-1)[..., :32] \
        .sort(-1).values.int().cuda()
    new = torch.rand(3, 20, 64, generator=g).argsort(-1)[..., :32] \
        .sort(-1).values.int().cuda()
    val = torch.randn(3, 20, 32, generator=g).cuda()
    val[..., ::5] = 0
    ref = (old[..., :, None] != new[..., None, :]).all(-1)
    dv = torch.randn(3, 20, 32, generator=g).cuda()
    for stream_ref in (False, True):     # the fused launch, the torch chain
        if stream_ref:
            monkeypatch.setenv("SEAM_STREAM_REF", "1")
        v = val.clone().requires_grad_(True)
        ev, gone = evicted(old, v, new)
        assert torch.equal(ev, evicted_values(old, val, new))
        assert torch.equal(gone, ref) and not gone.requires_grad
        assert bool((gone & (ev == 0)).any())
        ev.backward(dv)
        assert torch.equal(v.grad, dv * ref)


@cuda
def test_model_uses_the_counted_densify(monkeypatch):
    """The fused eviction dump of a CUDA head model: same loss and
    eviction-scale gradients with the counted densify (default), the
    padded path (SEAM_EVICT_PADDED=1) and the per-site definition
    (evict_fused off)."""
    import dataclasses
    from seam.config import SeamConfig
    from seam.model import SeamModel
    cfg = SeamConfig(
        attn_heads=3, m_core=8192, K=128, K_core=64, L=2, T=128, d=64,
        vocab_size=300, vocab_size_padded=320, embed_win=1, pool=32,
        key_attn=8, nu=4, qk_k=64, qk_delta=16, pos_window=32, pos_k=32,
        pos_out=64, out_kc=16, C_chunk=64, kv_evict_every=64, kv_cap=16,
        mlp="gated_sparse", sm_nh=4096, sm_delta=32, sm_d2=32, sm_ncap=1024,
        mlp_delta=8, gate_track=32, unembed_d=64, dtype="bf16",
        backend="cuda", rewire=False, evict_dump=True, evict_fused=True)
    calls = {"n": 0}
    from seam.kernels import evict_dense
    f0 = evict_dense.evict_densify

    def counted(*a, **k):
        calls["n"] += 1
        return f0(*a, **k)
    monkeypatch.setattr(evict_dense, "evict_densify", counted)
    res = []
    for mode in ("padded", "counted", "per-site"):
        padded = mode == "padded"
        if padded:
            monkeypatch.setenv("SEAM_EVICT_PADDED", "1")
        else:
            monkeypatch.delenv("SEAM_EVICT_PADDED", raising=False)
        torch.manual_seed(0)
        model = SeamModel(dataclasses.replace(
            cfg, evict_fused=mode != "per-site")).cuda()
        g = torch.Generator(device="cuda").manual_seed(5)
        tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda",
                            generator=g)
        out = model(tok, torch.roll(tok, -1, 1))
        out["loss"].backward()
        res.append((float(out["loss"]),
                    [b.evict_alpha.grad.float().clone()
                     for b in model.blocks]))
        assert calls["n"] == (0 if padded else 1)
    (l0, a0), (l1, a1), (l2, a2) = res
    assert abs(l0 - l1) <= 1e-4 * abs(l0)
    assert abs(l2 - l1) <= 1e-4 * abs(l2)
    for x, y, z in zip(a0, a1, a2):
        assert float(x.abs().max()) > 0
        assert float((x - y).abs().max()) <= 2e-2 * float(x.abs().max())
        assert float((z - y).abs().max()) <= 2e-2 * float(z.abs().max())


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_deposit_fused_matches_chain(monkeypatch, dtype):
    """evict_dense.deposit: one launch each way against the chain
    (evicted() then `* alpha[site].to(dtype)`): the deposit, the mask and
    d val_old bit for bit, d alpha at fp32 rounding."""
    from seam.kernels import evict_dense
    g = torch.Generator().manual_seed(4)
    B, T, Ko, Kn = 2, 50, 64, 64
    old = torch.rand(B, T, 256, generator=g).argsort(-1)[..., :Ko] \
        .sort(-1).values.int().cuda()
    new = torch.rand(B, T, 256, generator=g).argsort(-1)[..., :Kn] \
        .sort(-1).values.int().cuda()
    val = torch.randn(B, T, Ko, generator=g).to(dtype).cuda()
    val[..., ::9] = 0
    alpha0 = torch.tensor([0.1, -0.37]).cuda()
    dout = torch.randn(B, T, Ko, generator=g).to(dtype).cuda()
    outs = []
    for ref in (True, False):
        if ref:
            monkeypatch.setenv("SEAM_EVICT_DEP_REF", "1")
        else:
            monkeypatch.delenv("SEAM_EVICT_DEP_REF")
        a = alpha0.clone().requires_grad_(True)
        v = val.clone().requires_grad_(True)
        assert evict_dense.deposit_usable(old, v, new, a) == (not ref)
        dep, gone = evict_dense.deposit(old, v, new, a, 1)
        (dep.float() * dout.float()).sum().backward()
        outs.append((dep.detach(), gone, v.grad, a.grad))
    (d0, g0, v0, a0), (d1, g1, v1, a1) = outs
    assert d1.dtype == dtype and torch.equal(d0, d1) and torch.equal(g0, g1)
    assert bool(g1.any()) and bool((~g1).any())
    assert torch.equal(v0, v1)
    assert a1[0] == 0 and a0[0] == 0
    assert torch.allclose(a1, a0, rtol=2e-2 if dtype == torch.bfloat16
                          else 1e-5)


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("d", [1024, 4096])
def test_counted_cuda_pair_matches_triton(monkeypatch, dtype, d):
    """densify.py's counted pair as CUDA kernels (d a multiple of 1024)
    against the Triton kernels (SEAM_DENSIFY_COUNTED_TRITON=1) and an fp64
    sum: forward and backward at fp32 rounding (then the dtype's), zero
    past the count, deterministic."""
    from seam.kernels import densify as dz
    B, T, W, m = 2, 37, 300, 5000
    g = torch.Generator().manual_seed(d)
    idx = torch.randint(0, m, (B, T, W), generator=g).int().cuda()
    v = torch.randn(B, T, W, generator=g)
    cnt = torch.randint(0, W + 1, (B, T), generator=g).int()
    cnt[0, 0] = 0
    cnt[0, 1] = W
    v = (v * (torch.arange(W)[None, None] < cnt[..., None])).to(dtype).cuda()
    cnt = cnt.cuda()
    table = torch.randint(-2**31, 2**31 - 1, (m, d // 32), generator=g,
                          dtype=torch.int64).int().cuda()
    dh = torch.randn(B, T, d, generator=g).to(dtype).cuda()
    if not dz._dc_usable(table, d):
        pytest.skip("CUDA pair unavailable")
    f1 = dz.densify_fwd_counted(idx, v, cnt, table, 0.3)
    b1 = dz.densify_bwd_counted(idx, dh, cnt, table, 0.3)
    assert torch.equal(f1, dz.densify_fwd_counted(idx, v, cnt, table, 0.3))
    assert torch.equal(b1, dz.densify_bwd_counted(idx, dh, cnt, table, 0.3))
    monkeypatch.setenv("SEAM_DENSIFY_COUNTED_TRITON", "1")
    f0 = dz.densify_fwd_counted(idx, v, cnt, table, 0.3)
    b0 = dz.densify_bwd_counted(idx, dh, cnt, table, 0.3)
    # fp64 reference
    bits = (table.long()[:, :, None] >> torch.arange(32, device="cuda")) & 1
    sgn = (1 - 2 * bits).reshape(m, d).double()                 # [m, d]
    S = sgn[idx.long()]                                         # [B,T,W,d]
    live = (torch.arange(W, device="cuda")[None, None] < cnt[..., None])
    fr = 0.3 * (v.double()[..., None] * S).sum(2)
    br = 0.3 * (S * dh.double()[:, :, None, :]).sum(-1) * live
    tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    for x, ref in ((f1, fr), (f0, fr), (b1, br), (b0, br)):
        assert x.dtype == dtype
        assert float((x.double() - ref).abs().max()) <= \
            tol * float(ref.abs().max())
    assert bool((b1[~live] == 0).all())


@cuda
def test_ev_select_matches_topk(monkeypatch):
    """_select's per-token order by the CUDA block sort (ev_select)
    against the key + torch.topk path (SEAM_EVICT_SELECT_TOPK=1), with
    many equal keys (bf16 values from 8 magnitudes, evicted zeros,
    survivors): the same positions, bit for bit."""
    from seam.kernels import evict_dense
    from seam.kernels.densify import _dc_load
    if _dc_load() is None:
        pytest.skip("CUDA densify extension unavailable")
    g = torch.Generator().manual_seed(8)
    B, T, W = 2, 64, 6144
    gone = torch.rand(B, T, W, generator=g) < 0.15
    mag = torch.randint(1, 9, (B, T, W), generator=g).float() / 8
    sgn = torch.where(torch.rand(B, T, W, generator=g) < 0.5, -1.0, 1.0)
    ec = (mag * sgn * gone * (torch.rand(B, T, W, generator=g) < 0.9))
    ec = ec.to(torch.bfloat16).cuda()
    gone = gone.cuda()
    ic = torch.randint(0, 1000, (B, T, W), generator=g).int().cuda()
    a = evict_dense._select(ic, ec, gone)
    monkeypatch.setenv("SEAM_EVICT_SELECT_TOPK", "1")
    b = evict_dense._select(ic, ec, gone)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
