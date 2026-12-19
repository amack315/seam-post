"""kernels/ce_cuda: the fused mean cross-entropy against
F.cross_entropy(logits.float(), targets), loss and gradient."""

import pytest
import torch
import torch.nn.functional as F


def _ref(logits, targets, w=1.0):
    lg = logits.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(lg.float(), targets)
    (loss * w).backward()
    return loss.detach(), lg.grad


def _new(logits, targets, w=1.0):
    from seam.reference.unembed import ce_loss
    lg = logits.detach().clone().requires_grad_(True)
    loss = ce_loss(lg, targets)
    (loss * w).backward()
    return loss.detach(), lg.grad


def _case(N, V, dtype, seed, ignore=False):
    g = torch.Generator().manual_seed(seed)
    # logits with a few confident rows and a wide spread, as a trained
    # model's
    lg = torch.randn(N, V, generator=g) * (
        1 + 6 * torch.rand(N, 1, generator=g))
    tg = torch.randint(0, V, (N,), generator=g)
    if ignore:
        tg[::5] = -100
    return lg.to(dtype).cuda(), tg.cuda()


def test_ce_loss_cpu_is_the_torch_expression():
    from seam.reference.unembed import ce_loss
    g = torch.Generator().manual_seed(0)
    lg = torch.randn(2, 7, 31, generator=g)
    tg = torch.randint(0, 31, (2, 7), generator=g)
    assert torch.equal(ce_loss(lg, tg),
                       F.cross_entropy(lg.reshape(-1, 31), tg.reshape(-1)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ce_loss_kernel_matches_torch(dtype):
    from seam.kernels import ce_cuda
    if ce_cuda.ext() is None:
        pytest.skip(f"ce_loss extension unavailable: {ce_cuda._err}")
    for N, V, seed, ign in ((64, 50304, 1, False), (37, 1000, 2, True),
                            (5, 3, 3, False), (300, 257, 4, True),
                            (1, 1, 5, False)):
        lg, tg = _case(N, V, dtype, seed, ign)
        assert ce_cuda.usable(lg, tg)
        l0, d0 = _ref(lg, tg, 0.37)
        l1, d1 = _new(lg, tg, 0.37)
        assert l1.dtype == torch.float32 and l1.shape == ()
        assert d1.dtype == dtype and d1.shape == lg.shape
        assert abs(float(l1) - float(l0)) <= 2e-6 * max(1.0, abs(float(l0)))
        a, b = d1.float().double(), d0.float().double()
        if dtype == torch.float32:
            # fp32 rounding of each element (the row's sum order and one
            # exp differ)
            assert float((a - b).abs().max()) <= 1e-5 * float(b.abs().max())
            assert bool(((a - b).abs() <= 4e-6 * b.abs() + 1e-12).all())
        else:
            # the fp32 value rounded to bf16: identical except where the
            # fp32-rounding difference straddles a bf16 rounding boundary
            # (one bf16 step, 2^-8 relative, on a small share of elements)
            diff = (a - b).abs()
            assert bool((diff <= 2.0 ** -7 * b.abs() + 1e-30).all())
            assert float((diff > 0).double().mean()) < 0.02
        if ign:
            assert bool((d1[::5] == 0).all())
        # each row's gradient sums to ~0 (softmax minus one-hot)
        assert float(a.sum(1).abs().max()) <= 1e-2 * float(a.abs().max())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_ce_loss_edge_cases_and_the_reference_switch(monkeypatch):
    from seam.kernels import ce_cuda
    from seam.reference.unembed import ce_loss
    if ce_cuda.ext() is None:
        pytest.skip(f"ce_loss extension unavailable: {ce_cuda._err}")
    lg, tg = _case(16, 100, torch.float32, 9)
    # [B, T, V] logits and [B, T] targets, as the model passes them
    l3 = ce_loss(lg.view(4, 4, 100), tg.view(4, 4))
    assert abs(float(l3) - float(F.cross_entropy(lg, tg))) < 1e-5
    # a NaN or an infinite logit: NaN, as torch
    bad = lg.clone()
    bad[3, 7] = float("nan")
    assert torch.isnan(ce_loss(bad, tg))
    bad = lg.clone()
    bad[3, 7] = float("inf")
    assert torch.isnan(ce_loss(bad, tg)) and torch.isnan(
        F.cross_entropy(bad, tg))
    # a target outside the vocabulary: NaN (torch raises a device assert)
    t2 = tg.clone()
    t2[0] = 100
    assert torch.isnan(ce_loss(lg, t2))
    # every target ignored: NaN, as torch's mean over no targets
    assert torch.isnan(ce_loss(lg, torch.full_like(tg, -100)))
    # dtypes the kernel does not take use the torch expression
    assert not ce_cuda.usable(lg.half(), tg)
    assert not ce_cuda.usable(lg, tg.int())
    monkeypatch.setenv("SEAM_CE_REF", "1")
    assert ce_cuda.ext() is None and not ce_cuda.usable(lg, tg)
    assert torch.equal(ce_loss(lg, tg), F.cross_entropy(lg, tg))
