"""Signed selections (cfg.pos_sel, kernels/selmode.py) against the fp64
reference. One process holds one selection mode (a compile-time macro of
the kernels), so tests/test_pos_sel.py runs this file in its own process
with SEAM_POS_SEL set; collected directly it skips."""

import os

import pytest
import torch

from test_gated_sparse_mlp import _shapes, cuda_ext

MODE = os.environ.get("SEAM_POS_SEL", "")
need = pytest.mark.skipif(not MODE, reason="run through tests/test_pos_sel.py")


@need
@cuda_ext
@pytest.mark.parametrize("nonneg", [True, False])
@pytest.mark.parametrize("lookup", ["search", "bitmap-fused"])
@pytest.mark.parametrize("agg", ["bitmap", "sort"])
@pytest.mark.parametrize("n_cap,D1", [(1024, 32), (256, 32), (1024, 4)])
def test_mlp_site_matches_reference(n_cap, D1, agg, lookup, nonneg):
    """Neuron cap by max(u, 0) and output selection by max(gate, 0) with
    clamped outputs: supports equal, values and gradients at rounding.
    (1024, 4): fewer driven neurons than the cap (nothing trimmed);
    nonneg: a non-negative input stream, as the model's is in this mode."""
    from seam.reference.gated_sparse_mlp import sparse_mlp2_site as ref
    from seam.kernels.gated_sparse_mlp import sparse_mlp2_site as fused
    N, K, m, Nh, Dg, D2 = 16, 128, 8192, 8192, 8, 32
    idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gam, gp = _shapes(
        N, K, m, Nh, Dg, D1, D2, seed=11)
    if nonneg:
        val = val.abs()
    else:
        gam = gam * 12      # neuron reads large enough to flip outputs
    learn = [val, gain, gadj, g1, g2, gam, gp]
    A = [t.clone().double().requires_grad_(True) for t in learn]
    B = [t.clone().requires_grad_(True) for t in learn]

    def call(f, L, **kw):
        return f(idx, L[0], L[1], adj_g, L[2], a1, L[3], a2, L[4], L[5],
                 L[6], n_h=Nh, n_cap=n_cap, gate=True, k_out=64, **kw)
    # a [B, T, K] stream, as the model passes it
    idx = idx.view(4, N // 4, K)
    A[0] = A[0].detach().view(4, N // 4, K).requires_grad_(True)
    B[0] = B[0].detach().view(4, N // 4, K).requires_grad_(True)
    oi_r, y_r = call(ref, A)
    oi_f, y_f = call(fused, B, agg=(agg, 0), lookup=lookup)
    assert torch.equal(oi_r.int(), oi_f.int())
    assert (y_r.float() - y_f).abs().max() < 2e-4
    if "gate" in MODE:
        assert (y_f >= 0).all() and (y_f > 0).any()
        if not nonneg:
            assert (y_f == 0).any()        # clamped outputs exist
    gr = torch.randn_like(y_f)
    (y_r * gr.double()).sum().backward()
    (y_f * gr).sum().backward()
    for nm, x, y in zip(["val", "gain", "gadj", "g1", "g2", "gamma",
                         "gamma_p"], A, B):
        s = x.grad.float().abs().max().clamp_min(1e-9)
        rel = ((x.grad.float() - y.grad).abs().max() / s).item()
        assert rel < 2e-4, (nm, rel)
