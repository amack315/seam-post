"""kernels/stream_ops (the stream's fused RMSNorm and proposal merge)
against the torch chains they replace: forwards bit for bit, backwards at
rounding. GPU only."""

import pytest
import torch

from seam import heads, sparse
from seam.config import SeamConfig

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
BF, F32 = torch.bfloat16, torch.float32


def _so():
    from seam.kernels import stream_ops
    if not stream_ops.available():
        pytest.skip(f"stream_ops unavailable: {stream_ops.load_error()}")
    return stream_ops


def _bits(x):
    return x.contiguous().view(torch.int16 if x.dtype == BF else torch.int32)


def _same_bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    ne = _bits(a) != _bits(b)
    assert not ne.any(), f"{int(ne.sum())} of {ne.numel()} elements differ"


def _stream(B, T, K, Kc, m_c, m, dt, gen, kind="rand"):
    """A stream with ascending distinct ids: K_c core ids < m_c, then K - K_c
    attention ids in [m_c, m)."""
    def rows(n, lo, hi):
        r = torch.rand(B, T, hi - lo, generator=gen, device="cuda")
        return (r.argsort(-1)[..., :n].sort(-1).values + lo).int()
    idx = torch.cat([rows(Kc, 0, m_c), rows(K - Kc, m_c, m)], -1)
    val = torch.randn(B, T, K, generator=gen, device="cuda")
    scale = torch.rand(B, T, 1, generator=gen, device="cuda") * 4
    val = val * scale
    if kind == "zeros":
        val[:, ::3] = 0
        val[..., ::5] = 0
    if kind == "tiny":
        val = val * 1e-18
    if kind == "ties":
        val = (val * 2).round() / 2            # few distinct magnitudes
    if kind == "huge":
        val[..., 3] = 3e18
    return idx.contiguous(), val.to(dt).contiguous()


# --------------------------------------------------------------------------
# torch.mean's summation order
# --------------------------------------------------------------------------

@cuda
@pytest.mark.parametrize("shape", [(8, 1024, 128), (16, 1024, 128),
                                   (8, 1024, 64), (16, 1024, 64),
                                   (2, 128, 128), (1, 3, 64), (5, 128),
                                   (64, 1024, 128)])
@pytest.mark.parametrize("dt", [BF, F32])
def test_tree_mean_is_torch_mean(shape, dt):
    """The kernels' mean of squares (tree_mean) against torch's
    x.float().pow(2).mean(-1), bit for bit, at the shapes the model uses
    and a few others; _tree_ok runs the same comparison before the kernels
    rely on it."""
    so = _so()
    ext = so._load()
    g = torch.Generator(device="cuda").manual_seed(21)
    for kind in ("rand", "tiny", "huge"):
        x = torch.randn(shape, generator=g, device="cuda") * \
            (4 * torch.rand(shape[:-1] + (1,), generator=g, device="cuda"))
        if kind == "tiny":
            x = x * 1e-15
        if kind == "huge":
            x[..., 5] = 1e15
        x = x.to(dt).contiguous()
        ref = x.float().pow(2).mean(-1, keepdim=True)
        _same_bits(ext.sq_mean(x), ref)
    assert so._tree_ok(x)


@cuda
def test_rms_and_merge_without_tree_mean(monkeypatch):
    """SEAM_STREAM_NO_TREE: the squares reduced by torch.mean (the path
    for other widths, or if _tree_ok fails) gives the same bits."""
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(22)
    K, Kc, Np, m_c, m = 128, 64, 64, 8192, 8192 + 8 * 4096
    idx, val = _stream(8, 1024, K, Kc, m_c, m, BF, g, "ties")
    pid, pval = _proposals(idx, Kc, Np, m_c, m, BF, g, "ties")
    gain = (1 + 0.3 * torch.randn(m, generator=g, device="cuda")).to(BF)
    gamma = torch.tensor(0.37, device="cuda").to(BF)
    assert so._tree_ok(val) and so._tree_ok(pval)
    a = so.rms_normalize(idx, val, gain, 0.0)
    ai, av, _ = so.merge_stream(idx, val, pid, pval, gamma, Kc)
    monkeypatch.setenv("SEAM_STREAM_NO_TREE", "1")
    assert not so._tree_ok(val)
    _same_bits(so.rms_normalize(idx, val, gain, 0.0), a)
    bi, bv, _ = so.merge_stream(idx, val, pid, pval, gamma, Kc)
    assert torch.equal(ai, bi)
    _same_bits(av, bv)


# --------------------------------------------------------------------------
# rms
# --------------------------------------------------------------------------

@cuda
@pytest.mark.parametrize("vdt,gdt", [(BF, BF), (F32, F32), (F32, BF),
                                     (BF, F32)])
@pytest.mark.parametrize("kind", ["rand", "zeros", "tiny", "ties", "huge"])
@pytest.mark.parametrize("eps", [0.0, 1e-5])
def test_rms_forward_is_bit_identical(vdt, gdt, kind, eps):
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(3)
    m = 20000
    idx, val = _stream(8, 1024, 128, 64, 8192, m, vdt, g, kind)
    gain = (1 + 0.3 * torch.randn(m, generator=g, device="cuda")).to(gdt)
    ref = sparse.rms_normalize_ref(idx, val, gain, eps)
    got = so.rms_normalize(idx, val, gain, eps)
    _same_bits(got, ref)
    assert so.rms_usable(idx, val, gain)
    _same_bits(sparse.rms_normalize(idx, val, gain, eps), ref)


@cuda
@pytest.mark.parametrize("shape", [(3, 7, 128), (5, 64), (1, 1, 32),
                                   (2, 1024, 96), (4096, 128)])
def test_rms_forward_other_shapes(shape):
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(4)
    m = 5000
    idx = torch.randint(0, m, shape, generator=g, device="cuda").int()
    val = torch.randn(shape, generator=g, device="cuda").to(BF)
    gain = (1 + 0.3 * torch.randn(m, generator=g, device="cuda")).to(BF)
    _same_bits(so.rms_normalize(idx, val, gain, 0.0),
               sparse.rms_normalize_ref(idx, val, gain, 0.0))


@cuda
@pytest.mark.parametrize("vdt,gdt", [(F32, F32), (BF, BF)])
@pytest.mark.parametrize("kind", ["rand", "zeros"])
def test_rms_backward_matches_autograd(vdt, gdt, kind):
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(5)
    m = 20000
    idx, val = _stream(8, 1024, 128, 64, 8192, m, vdt, g, kind)
    gain = (1 + 0.3 * torch.randn(m, generator=g, device="cuda")).to(gdt)
    w = torch.randn(8, 1024, 128, generator=g, device="cuda").to(vdt)
    res = []
    for fn in (sparse.rms_normalize_ref, so.rms_normalize):
        v = val.clone().requires_grad_(True)
        gn = gain.clone().requires_grad_(True)
        out = fn(idx, v, gn, 0.0)
        (out.float() * w.float()).sum().backward()
        res.append((v.grad.float(), gn.grad.float()))
    (dv0, dg0), (dv1, dg1) = res
    # fp32: rounding of the per-token sums; bf16: one bf16 ulp where the
    # fp32 result sits on a rounding boundary
    tol = 2e-5 if vdt == F32 else 1.0 / 128
    sv = dv0.abs().mean()
    assert (dv0 - dv1).abs().max() <= tol * dv0.abs().max().clamp_min(sv)
    assert ((dv0 - dv1).abs() <= tol * dv0.abs() + 1e-6 * sv).float().mean() \
        > 0.999
    assert torch.allclose(dg0, dg1, rtol=tol, atol=1e-5 * dg0.abs().max())
    if vdt == BF:
        # the same bf16 value except at rounding boundaries
        assert (_bits(dv0.to(BF)) == _bits(dv1.to(BF))).float().mean() > 0.98


@cuda
def test_rms_gain_gradient_is_reproducible():
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(6)
    m = 4000                                   # dense collisions per id
    idx, val = _stream(8, 1024, 128, 64, 2000, m, BF, g)
    gain = (1 + 0.3 * torch.randn(m, generator=g, device="cuda")).to(BF)
    w = torch.randn(8, 1024, 128, generator=g, device="cuda").to(BF)
    outs = []
    for _ in range(3):
        gn = gain.clone().requires_grad_(True)
        (so.rms_normalize(idx, val, gn, 0.0).float() * w.float()).sum() \
            .backward()
        outs.append(gn.grad.clone())
    _same_bits(outs[0], outs[1])
    _same_bits(outs[0], outs[2])


@cuda
@pytest.mark.parametrize("vdt,gdt", [(BF, BF), (F32, F32)])
@pytest.mark.parametrize("kind", ["rand", "zeros", "ties"])
@pytest.mark.parametrize("K,Kc,kp", [(128, 64, 32), (64, 32, 32),
                                     (128, 64, 5)])
def test_rms_top_matches_rms_then_window_inputs(vdt, gdt, kind, K, Kc, kp):
    """rms_normalize + the compiled heads._pos_window_inputs: the same
    (ids, x_hat) in the same order, ties included; gradients as
    rms_normalize's."""
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(15)
    m = 20000
    idx, val = _stream(8, 1024, K, Kc, 8192, m, vdt, g, kind)
    gain = (1 + 0.3 * torch.randn(m, generator=g, device="cuda")).to(gdt)
    assert so.rms_top_usable(idx, val, gain, Kc, kp)
    heads._COMPILED.clear()
    torch._dynamo.reset()
    heads._ON_CUDA[0] = True
    w = torch.randn(8, 1024, kp, generator=g, device="cuda").to(vdt)
    res = []
    for fused in (False, True):
        v = val.clone().requires_grad_(True)
        gn = gain.clone().requires_grad_(True)
        if fused:
            pid, pv = so.rms_top(idx, v, gn, 0.0, Kc, kp)
        else:
            xh = sparse.rms_normalize_ref(idx, v, gn, 0.0)
            pid, pv = heads._c(heads._pos_window_inputs)(
                idx[..., :Kc], xh[..., :Kc], kp)
        (pv.float() * w.float()).sum().backward()
        res.append((pid.detach(), pv.detach(), v.grad.float(),
                    gn.grad.float()))
    (i0, p0, dv0, dg0), (i1, p1, dv1, dg1) = res
    assert i1.dtype == torch.int32 and torch.equal(i0, i1)
    _same_bits(p1, p0)
    tol = 2e-5 if vdt == F32 else 1.0 / 128
    sv = dv0.abs().mean()
    assert ((dv0 - dv1).abs() <= tol * dv0.abs() + 1e-6 * sv).float().mean() \
        > 0.999
    assert (dv0 - dv1).abs().max() <= tol * dv0.abs().max().clamp_min(sv)
    assert torch.allclose(dg0, dg1, rtol=tol, atol=1e-5 * dg0.abs().max())


# --------------------------------------------------------------------------
# evicted values
# --------------------------------------------------------------------------

@cuda
@pytest.mark.parametrize("dt", [BF, F32])
@pytest.mark.parametrize("Kn", [128, 64, 1])
def test_evicted_values_is_bit_identical(dt, Kn):
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(12)
    m = 3000
    io, vo = _stream(8, 1024, 128, 64, 1000, m, dt, g, "zeros")
    inew, _ = _stream(8, 1024, 128, 64, 1000, m, dt, g)
    inew = inew[..., :Kn].contiguous()
    # some rows identical, some disjoint
    if Kn == 128:
        inew[0] = io[0]
        inew[1] = io[1] + m
    w = torch.randn(8, 1024, 128, generator=g, device="cuda").to(dt)
    res = []
    for fn in (sparse.evicted_values_ref, so.evicted_values,
               sparse.evicted_values):
        v = vo.clone().requires_grad_(True)
        out = fn(io, v, inew)
        (out.float() * w.float()).sum().backward()
        res.append((out.detach(), v.grad))
    assert so.evict_usable(io, vo, inew)
    for out, grad in res[1:]:
        _same_bits(out, res[0][0])
        _same_bits(grad, res[0][1])
    # a negative value evicted to "kept" is -0.0 in both
    assert (res[0][0] == 0).any() and (res[0][0] != 0).any()


# --------------------------------------------------------------------------
# masked value scores, decay rate
# --------------------------------------------------------------------------

@cuda
@pytest.mark.parametrize("sdt,cdt", [(BF, BF), (F32, BF), (F32, F32)])
def test_value_mask_is_bit_identical(sdt, cdt):
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(13)
    shape, m_c = (8, 1024, 32), 5000
    sv = torch.randn(shape, generator=g, device="cuda").to(sdt)
    c = torch.randn(shape, generator=g, device="cuda")
    c[..., ::3] = 0
    c[..., 1] = -0.0
    c = c.to(cdt)
    pid = torch.randint(0, 2 * m_c, shape, generator=g, device="cuda").int()
    w = torch.randn(shape, generator=g, device="cuda").to(sdt)
    res = []
    for fused in (False, True):
        s = sv.clone().requires_grad_(True)
        out = so.value_mask(s, c, pid, m_c) if fused else \
            s * ((c != 0) & (pid < m_c)).to(s.dtype)
        (out.float() * w.float()).sum().backward()
        res.append((out.detach(), s.grad))
    assert so.vmask_usable(sv, c, pid)
    _same_bits(res[1][0], res[0][0])
    _same_bits(res[1][1], res[0][1])


@cuda
def test_rho_is_bit_identical_and_backward_matches(monkeypatch):
    from seam.attention import hashed_rho
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(14)
    x = torch.randn(8, 1024, generator=g, device="cuda") * 6
    x[0, :8] = torch.tensor([0.0, -0.0, 20.0, 20.000002, 25.0, -40.0, 88.0,
                             -104.0], device="cuda")
    for lo in (0.0, 0.5, 0.9):
        ref = torch.exp(-torch.nn.functional.softplus(x)).clamp_min(lo)
        _same_bits(so.rho_clamped(x, lo), ref)
        w = torch.randn(8, 1024, generator=g, device="cuda")
        grads = []
        for fused in (False, True):
            xx = x.clone().requires_grad_(True)
            r = so.rho_clamped(xx, lo) if fused else \
                torch.exp(-torch.nn.functional.softplus(xx)).clamp_min(lo)
            (r * w).sum().backward()
            grads.append(xx.grad)
        # the kernel runs autograd's chain op for op (clamp_min passes no
        # gradient where rho == lo: x = 0 at lo = 0.5)
        assert torch.equal(grads[0], grads[1])
    # through hashed_rho's chain (bf16 pool hash, bf16 parameters); with a
    # floor hashed_rho otherwise runs the fused kernel pair, which is equal
    # at rounding and has its own test (tests/test_rho_fused.py)
    monkeypatch.setenv("SEAM_RHO_REF", "1")
    h = torch.randn(4, 256, 64, generator=g, device="cuda").to(BF)
    wr = (torch.randn(64, generator=g, device="cuda") * 0.3).to(BF)
    br = torch.tensor(1.5, device="cuda").to(BF)
    _same_bits(hashed_rho(h, wr, br, 0.25),
               hashed_rho(h, wr, br).clamp_min(0.25))


# --------------------------------------------------------------------------
# merge
# --------------------------------------------------------------------------

def _proposals(idx, Kc, Np, m_c, m, pdt, gen, kind):
    """Np proposals per token with ids in the attention range: a third copy
    incumbent ids, the rest fresh; `kind` adds the adversarial cases."""
    B, T, K = idx.shape
    Ki = K - Kc
    fresh = torch.randint(m_c, m, (B, T, Np), generator=gen, device="cuda")
    take = torch.randint(0, Ki, (B, T, Np), generator=gen, device="cuda")
    inc = idx[..., Kc:].long().gather(-1, take)
    use_inc = torch.rand(B, T, Np, generator=gen, device="cuda") < 0.33
    pid = torch.where(use_inc, inc, fresh)
    pval = torch.randn(B, T, Np, generator=gen, device="cuda") * \
        (torch.rand(B, T, 1, generator=gen, device="cuda") * 3)
    # distinct ids among the nonzero proposals (as the model's proposals):
    # a repeated id keeps its first occurrence's value, the rest are zero
    sid, order = pid.sort(dim=-1, stable=True)
    dup = torch.zeros_like(sid, dtype=torch.bool)
    dup[..., 1:] = sid[..., 1:] == sid[..., :-1]
    pval = pval.masked_fill(torch.zeros_like(dup).scatter(-1, order, dup), 0)
    if kind == "zeros":
        pval[:, ::4] = 0                        # all-zero proposal rows
        pval[..., ::3] = 0
    if kind == "ties":
        pval = (pval * 2).round() / 2
    if kind == "tiny":
        pval = pval * 1e-20
    return pid.contiguous(), pval.to(pdt).contiguous()


def _ref_live(idx2, Kc, pid, pval):
    a2 = idx2[..., Kc:].contiguous()
    p = pid.to(a2.dtype).contiguous()
    pos = torch.searchsorted(a2, p)
    hit = a2.gather(-1, pos.clamp(max=a2.shape[-1] - 1)) == p
    return ((pval != 0) & hit).sum(-1).int()


@cuda
@pytest.mark.parametrize("sdt,pdt", [(BF, BF), (BF, F32), (F32, F32)])
@pytest.mark.parametrize("kind", ["rand", "zeros", "ties", "tiny"])
def test_merge_forward_is_bit_identical(sdt, pdt, kind):
    """Against the torch.compile'd chain, the one the model runs on CUDA:
    ids, values and which of two equal |sum| keeps a slot (inductor's
    bitonic sort has no tie rule; the kernel runs the same network)."""
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(7)
    K, Kc, Np, m_c, m = 128, 64, 64, 8192, 8192 + 8 * 4096
    idx, val = _stream(8, 1024, K, Kc, m_c, m, sdt, g,
                       "ties" if kind == "ties" else
                       "zeros" if kind == "zeros" else "rand")
    pid, pval = _proposals(idx, Kc, Np, m_c, m, pdt, g, kind)
    gamma = torch.tensor(0.37, device="cuda").to(BF)
    assert so.merge_usable(idx, val, pid, pval, Kc)
    heads._ON_CUDA[0] = True
    ri, rv = heads.merge_stream_ref(idx, val, pid, pval, gamma, Kc,
                                    compiled=True)
    gi, gv, live = so.merge_stream(idx, val, pid, pval, gamma, Kc)
    assert gi.dtype == torch.int32 and torch.equal(gi, ri)
    _same_bits(gv, rv)
    assert torch.equal(live, _ref_live(ri, Kc, pid, pval))


@cuda
def test_merge_forward_matches_eager_without_ties():
    """fp32 values without exact ties: the eager chain (torch.sort, lower
    id first among equals) selects the same entries."""
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(17)
    K, Kc, Np, m_c, m = 128, 64, 64, 8192, 8192 + 8 * 4096
    idx, val = _stream(8, 1024, K, Kc, m_c, m, F32, g)
    pid, pval = _proposals(idx, Kc, Np, m_c, m, F32, g, "rand")
    gamma = torch.tensor(0.37, device="cuda")
    ri, rv = heads.merge_stream_ref(idx, val, pid, pval, gamma, Kc,
                                    compiled=False)
    gi, gv, _ = so.merge_stream(idx, val, pid, pval, gamma, Kc)
    assert torch.equal(gi, ri)
    _same_bits(gv, rv)


@cuda
@pytest.mark.parametrize("K,Kc,Np", [(32, 16, 16), (128, 64, 192),
                                     (128, 0, 128), (64, 32, 32),
                                     (32, 16, 8), (96, 32, 40)])
def test_merge_forward_other_widths(K, Kc, Np):
    """Other widths, including sort rows that are not a power of two
    (inductor pads them; padding sorts last)."""
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(8)
    m_c, m = 4096, 4096 + 3 * 2048
    idx, val = _stream(4, 256, K, Kc, m_c, m, BF, g, "ties")
    pid, pval = _proposals(idx, Kc, Np, m_c, m, BF, g, "ties")
    gamma = torch.tensor(1.7, device="cuda").to(BF)
    # a fresh compile per width: past dynamo's recompile limit the stage
    # silently runs eager, whose sort breaks ties by id
    heads._COMPILED.clear()
    torch._dynamo.reset()
    heads._ON_CUDA[0] = True
    ri, rv = heads.merge_stream_ref(idx, val, pid, pval, gamma, Kc,
                                    compiled=True)
    gi, gv, _ = so.merge_stream(idx, val, pid, pval, gamma, Kc)
    assert torch.equal(gi, ri)
    _same_bits(gv, rv)


@cuda
@pytest.mark.parametrize("sdt,pdt", [(F32, F32), (BF, BF), (BF, F32)])
@pytest.mark.parametrize("kind", ["rand", "zeros", "ties"])
def test_merge_backward_matches_autograd(sdt, pdt, kind):
    so = _so()
    g = torch.Generator(device="cuda").manual_seed(9)
    K, Kc, Np, m_c, m = 128, 64, 64, 8192, 8192 + 8 * 4096
    idx, val = _stream(8, 1024, K, Kc, m_c, m, sdt, g)
    pid, pval = _proposals(idx, Kc, Np, m_c, m, pdt, g, kind)
    gdt = F32 if sdt == F32 else BF
    gamma = torch.tensor(0.37, device="cuda").to(gdt)
    w = torch.randn(8, 1024, K, generator=g, device="cuda").to(sdt)
    res = []
    for fused in (False, True):
        v = val.clone().requires_grad_(True)
        pv = pval.clone().requires_grad_(True)
        gm = gamma.clone().requires_grad_(True)
        if fused:
            _, ov, _ = so.merge_stream(idx, v, pid, pv, gm, Kc)
        else:
            heads._ON_CUDA[0] = True
            _, ov = heads.merge_stream_ref(idx, v, pid, pv, gm, Kc,
                                           compiled=True)
        (ov.float() * w.float()).sum().backward()
        res.append((v.grad.float(), pv.grad.float(), gm.grad.float()))
    (dv0, dp0, dg0), (dv1, dp1, dg1) = res
    # the stream gradient is a routing of the output gradient: exact
    assert torch.equal(dv0, dv1)
    tol = 2e-5 if pdt == F32 else 1.0 / 128
    sp = dp0.abs().mean()
    assert ((dp0 - dp1).abs() <= tol * dp0.abs() + tol * sp).float().mean() \
        > 0.999
    assert (dp0 - dp1).abs().max() <= 4 * tol * dp0.abs().max()
    assert abs(float(dg0) - float(dg1)) <= (1e-4 if gdt == F32 else 1 / 128) \
        * abs(float(dg0)) + 1e-12


# --------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------

def _cfg(**kw):
    base = dict(attn_heads=3, m_core=8192, K=128, K_core=64, L=2, T=128,
                d=64, vocab_size=300, vocab_size_padded=320, embed_win=1,
                pool=32, key_attn=8, nu=4, qk_k=64, qk_delta=16,
                pos_window=32, pos_k=32, pos_out=64, out_kc=16, C_chunk=64,
                kv_evict_every=64, kv_cap=16, mlp="gated_sparse",
                sm_nh=4096, sm_delta=32, sm_d2=32, sm_ncap=1024,
                mlp_delta=8, gate_track=32, unembed_d=64, dtype="bf16",
                rewire=False, evict_dump=True, backend="cuda")
    base.update(kw)
    return SeamConfig(**base)


@cuda
@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_head_model_fused_stream_ops_match_torch(monkeypatch, dtype):
    """The model with the fused RMSNorm and merges vs the torch chains
    (SEAM_STREAM_REF): the forward is bit-identical, so the loss is; the
    parameter gradients agree at rounding."""
    _so()
    from seam.model import SeamModel
    cfg = _cfg(dtype=dtype)
    torch.manual_seed(1)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    res = []
    for ref in (True, False, True):
        with monkeypatch.context() as mp:
            if ref:
                mp.setenv("SEAM_STREAM_REF", "1")
            torch.manual_seed(0)
            m = SeamModel(cfg).cuda()
            out = m(tok, targets=tok)
            out["loss"].backward()
            res.append((out["loss"].detach().float().clone(),
                        {n: p.grad.float().clone()
                         for n, p in m.named_parameters()
                         if p.grad is not None}))
    (l0, g0), (l1, g1), (l2, g2) = res
    if torch.equal(l0, l2):
        # the reference forward repeats itself: then the fused one must too
        assert torch.equal(l0, l1), (float(l0), float(l1))
    assert abs(float(l0) - float(l1)) <= 1e-6 * abs(float(l0))
    assert g0.keys() == g1.keys()
    top = max(float(g.abs().max()) for g in g0.values())
    for n in g0:
        # the scale of run-to-run differences of the reference itself
        # (atomics in the read's backward), a relative term at rounding,
        # and a floor for gradients that are sums of cancelling terms (w_v
        # at init: |g| ~ 1e-9, a third of it run-to-run noise)
        noise = (g0[n] - g2[n]).abs().max()
        scale = g0[n].abs().max()
        tol = 8 * noise + (1e-4 if dtype == "fp32" else 3e-2) * scale \
            + 1e-6 * top
        assert (g0[n] - g1[n]).abs().max() <= tol, \
            (n, float((g0[n] - g1[n]).abs().max()), float(noise),
             float(scale), top)
