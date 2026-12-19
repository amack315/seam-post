"""kernels/rho_fused: hashed_rho + clamp in one launch each way, against
the torch chain (SEAM_RHO_REF=1): rho and the gradients of h, w_rho and
b_rho at fp32 rounding; deterministic."""

import pytest
import torch

from seam.attention import hashed_rho

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("hdt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("B,T,D", [(2, 100, 1024), (1, 37, 256)])
def test_rho_fused_matches_chain(monkeypatch, hdt, B, T, D):
    from seam.kernels import rho_fused
    g = torch.Generator(device="cuda").manual_seed(B * T + D)
    h0 = (torch.randn(B, T, D, device="cuda", generator=g) * 0.5).to(hdt)
    w0 = torch.randn(D, device="cuda", generator=g) * 0.05
    b0 = torch.tensor(-3.0, device="cuda")
    h0[0, :3] *= 40                      # some tokens clamped at rho_min
    lo = 0.02
    dr = torch.randn(B, T, device="cuda", generator=g)
    outs = []
    for ref in (True, False, False):
        if ref:
            monkeypatch.setenv("SEAM_RHO_REF", "1")
        else:
            monkeypatch.delenv("SEAM_RHO_REF", raising=False)
        assert rho_fused.usable(h0, w0, b0, lo) == (not ref)
        h = h0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        rho = hashed_rho(h, w, b, lo)
        (rho * dr).sum().backward()
        outs.append((rho.detach(), h.grad, w.grad, b.grad))
    (r0, h0g, w0g, b0g), (r1, h1g, w1g, b1g), r2 = outs
    assert r1.dtype == torch.float32 and r1.shape == (B, T)
    assert bool((r1 == lo).any()) and bool((r1 > lo).any())
    assert torch.allclose(r1, r0, rtol=1e-5, atol=1e-7)
    tol = 2e-2 if hdt == torch.bfloat16 else 1e-5
    assert h1g.dtype == hdt
    assert torch.allclose(h1g.float(), h0g.float(), rtol=tol, atol=1e-6)
    assert torch.allclose(w1g, w0g, rtol=1e-4, atol=1e-6)
    assert torch.allclose(b1g, b0g, rtol=1e-4, atol=1e-6)
    for a, c in zip(outs[1], r2):                    # deterministic
        assert torch.equal(a, c)
