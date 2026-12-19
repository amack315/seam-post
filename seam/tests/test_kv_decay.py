"""kernels/kv_decay: the channel scan's decay factors and the value write's
selection as fused Functions. Forwards must equal the torch chains they
replace (attention._kv_sparse_decay, attention._topw_normalized_ref) bit
for bit; backwards at fp32 rounding."""

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _ext():
    from seam.kernels import kv_decay
    if kv_decay._load() is None:
        pytest.skip(f"kv_decay extension unavailable: {kv_decay._err}")
    return kv_decay


def _rho(B, T, seed, lo=0.9, extreme=False):
    g = torch.Generator().manual_seed(seed)
    r = torch.rand(B, T, generator=g) * (1 - lo) + lo
    r[:, 5::89] = 1.0                    # tokens that keep everything
    if extreme:                          # ... and that forget everything
        r[:, ::97] = 1e-30               # (lam underflows: inf / nan)
    return r.cuda()


def _same_bits(a, b):
    """Bitwise equal, with nan == nan (an underflowed lam gives 0 / 0 in
    both paths)."""
    return (a.shape == b.shape and a.dtype == b.dtype
            and torch.equal(a.isnan(), b.isnan())
            and torch.equal(torch.nan_to_num(a, nan=0.0),
                            torch.nan_to_num(b, nan=0.0)))


@cuda
@pytest.mark.parametrize("B,T,C", [(8, 1024, 512), (3, 1024, 128),
                                   (16, 512, 512), (2, 2048, 256)])
def test_decay_forward_bitwise(B, T, C):
    kd = _ext()
    from seam.attention import _kv_sparse_decay
    for seed in range(6):
        # seeds 0-1: the recipe's range (kv_rho_min = 0.97); 2-3: anywhere
        # in (0.05, 1] (lam underflows: inf / nan in both paths); 4-5: with
        # rho = 1e-30 tokens
        rho = _rho(B, T, seed, lo=0.97 if seed < 2 else 0.05,
                   extreme=seed >= 4)
        ref = _kv_sparse_decay(rho, B, T, C, rho.device, False)[1:]
        out = kd.KvDecayFn.apply(rho, C)
        for name, a, b in zip(("rscale", "winv", "lread", "lc"), out, ref):
            assert _same_bits(a, b), (
                name, seed, int((a != b).sum()),
                (a - b).abs().nan_to_num(0.0).max().item())
        if seed < 2:
            assert all(torch.isfinite(o).all() for o in out)


@cuda
@pytest.mark.parametrize("which", ["all", "rs", "wi", "l"])
def test_decay_backward(which):
    kd = _ext()
    from seam.attention import _kv_sparse_decay
    B, T, C = 4, 1024, 512
    g = torch.Generator().manual_seed(7)
    rho = (torch.rand(B, T, generator=g) * 0.03 + 0.97).cuda()  # the recipe's range
    ws = [torch.randn(s, generator=g).cuda()
          for s in ((B, T), (B, T), (B, T // C, C), (B, T // C, C))]
    use = dict(all=(0, 1, 2, 3), rs=(0,), wi=(1,), l=(2, 3))[which]

    def loss(outs):
        return sum((outs[i].double() * ws[i].double()).sum() for i in use)
    r1 = rho.clone().requires_grad_(True)
    loss(_kv_sparse_decay(r1, B, T, C, r1.device, False)[1:]).backward()
    r2 = rho.clone().requires_grad_(True)
    loss(kd.KvDecayFn.apply(r2, C)).backward()
    den = r1.grad.abs().max().item()
    err = (r1.grad - r2.grad).abs().max().item()
    assert err <= 2e-4 * den, (which, err, den)
    # the clamp at log(rho) = -60 passes no gradient below it
    r3 = rho.clone()
    r3[:, 3] = 1e-30
    r3.requires_grad_(True)
    loss(kd.KvDecayFn.apply(r3, C)).backward()
    assert torch.isfinite(r3.grad).all()
    assert (r3.grad[:, 3] == 0).all()


def _topw_inputs(N, P, seed, dtype, ties=False, zeros=False):
    g = torch.Generator().manual_seed(seed)
    # ascending distinct ids per row
    ids = (torch.arange(P)[None, :] * 3000
           + torch.randint(0, 3000, (N, P), generator=g)).int()
    pay = torch.randn(N, P, generator=g)
    if ties:
        pay = torch.randint(-2, 3, (N, P), generator=g).float()
    if zeros:
        pay = pay * (torch.rand(N, P, generator=g) < 0.1)
        pay[::3] = 0
    return ids.cuda(), pay.cuda().to(dtype)


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ties,zeros", [(False, False), (True, False),
                                        (False, True)])
def test_topw_forward_bitwise(dtype, ties, zeros):
    kd = _ext()
    from seam.attention import _topw_normalized_ref
    for P, w in ((32, 4), (32, 1), (32, 2), (24, 3), (64, 4), (32, 5),
                 (32, 8)):
        ids, pay = _topw_inputs(4096, P, P + w, dtype, ties, zeros)
        ri, rc = _topw_normalized_ref(ids, pay, w)
        oi, oc = kd.TopwFn.apply(ids, pay, w)
        assert oi.dtype == ri.dtype and oc.dtype == rc.dtype
        assert torch.equal(oi, ri), (P, w)
        assert torch.equal(oc, rc), (P, w, (oc.float() - rc.float())
                                     .abs().max().item())
    # a leading [B, T] shape and int64 ids, as the model calls it
    ids, pay = _topw_inputs(8 * 64, 32, 3, dtype)
    ids, pay = ids.long().reshape(8, 64, 32), pay.reshape(8, 64, 32)
    ri, rc = _topw_normalized_ref(ids, pay, 4)
    oi, oc = kd.TopwFn.apply(ids, pay, 4)
    assert torch.equal(oi, ri) and torch.equal(oc, rc) and oi.dtype == ri.dtype


@cuda
def test_topw_wide_rounding():
    kd = _ext()
    from seam.attention import _topw_normalized_ref
    ids, pay = _topw_inputs(4096, 64, 11, torch.float32)
    ri, rc = _topw_normalized_ref(ids, pay, 16)
    oi, oc = kd.TopwFn.apply(ids, pay, 16)
    assert torch.equal(oi, ri)
    assert (oc - rc).abs().max().item() <= 4e-7


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_topw_backward(dtype):
    kd = _ext()
    from seam.attention import _topw_normalized_ref
    ids, pay = _topw_inputs(2048, 32, 5, torch.float32)
    pay[::5] = 0                                     # the clamped norm
    g = torch.Generator().manual_seed(1)
    wgt = torch.randn(2048, 4, generator=g).cuda()
    p1 = pay.clone().to(dtype).requires_grad_(True)
    (_topw_normalized_ref(ids, p1, 4)[1].float() * wgt).sum().backward()
    p2 = pay.clone().to(dtype).requires_grad_(True)
    (kd.TopwFn.apply(ids, p2, 4)[1].float() * wgt).sum().backward()
    a, b = p1.grad.float(), p2.grad.float()
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    live = pay.abs().sum(1) > 0
    den = a[live].abs().max().item()
    assert (a[live] - b[live]).abs().max().item() <= tol * den
    assert torch.isfinite(b).all()
    # the guard: a token whose selected payloads are all 0 gets no gradient
    # (it was wgt * 1e15), in the chain and in the kernel
    assert (~live).sum().item() >= 400
    assert not a[~live].any() and not b[~live].any()


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32,
                                   torch.bfloat16])
def test_topw_guard_reference(dtype):
    """The reference chain's guard (CPU; fp64 is the oracle's dtype): where
    the sum of squares of the selected payloads is at the 1e-30 floor the
    coefficients carry no gradient; everywhere else the gradient is the
    unguarded chain's, bit for bit, and the forward never changes."""
    from seam.attention import _TINY, _topw_normalized_ref
    g = torch.Generator().manual_seed(3)
    N, P, w = 512, 24, 4
    pay = torch.randn(N, P, generator=g)
    pay[::4] = 0                          # every selected payload exactly 0
    pay[1::4] = pay[1::4] * 1e-17         # below the floor, not 0
    ids = torch.arange(P).repeat(N, 1)
    wgt = torch.randn(N, w, generator=g).to(
        torch.float64 if dtype == torch.float64 else torch.float32)

    def unguarded(p):
        o = torch.argsort(p.detach().abs().float() if p.dtype != torch.float64
                          else p.detach().abs(), dim=-1, descending=True,
                          stable=True)[..., :w]
        c = torch.gather(p, -1, o)
        acc = torch.float64 if c.dtype == torch.float64 else torch.float32
        n = c.to(acc).pow(2).sum(-1, keepdim=True).clamp_min(_TINY).sqrt()
        return (c.to(acc) / n).to(p.dtype)

    p1 = pay.clone().to(dtype).requires_grad_(True)
    c1 = _topw_normalized_ref(ids, p1, w)[1]
    (c1.to(wgt.dtype) * wgt).sum().backward()
    p0 = pay.clone().to(dtype).requires_grad_(True)
    c0 = unguarded(p0)
    (c0.to(wgt.dtype) * wgt).sum().backward()
    assert torch.equal(c1, c0)
    floor = torch.zeros(N, dtype=torch.bool)
    floor[::4] = True
    floor[1::4] = True
    assert not p1.grad[floor].any()
    assert p0.grad[floor].abs().max().item() > 1e12     # what it guards
    assert torch.equal(p1.grad[~floor], p0.grad[~floor])
    assert torch.isfinite(p1.grad).all()


@cuda
def test_model_paths_use_the_fused_functions(monkeypatch):
    """attention._topw_normalized and heads' decay dispatch to the fused
    Functions on CUDA and to the torch chains under SEAM_KV_DECAY_REF."""
    kd = _ext()
    from seam.attention import _topw_normalized
    ids, pay = _topw_inputs(64, 32, 2, torch.bfloat16)
    pay.requires_grad_(True)
    _, c = _topw_normalized(ids, pay, 4)
    assert type(c.grad_fn).__name__ == "TopwFnBackward"
    rho = _rho(2, 1024, 0).requires_grad_(True)
    out = kd.chan_decay(rho, 2, 1024, 512, rho.device)
    assert type(out[0].grad_fn).__name__ == "KvDecayFnBackward"
    monkeypatch.setenv("SEAM_KV_DECAY_REF", "1")
    _, c = _topw_normalized(ids, pay, 4)
    assert type(c.grad_fn).__name__ != "TopwFnBackward"
    out = kd.chan_decay(rho, 2, 1024, 512, rho.device)
    assert type(out[0].grad_fn).__name__ != "KvDecayFnBackward"
