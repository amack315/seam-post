"""kernels/gated_sparse_mlp GRAD_DIRECT: on micro-batches after the first
(the table parameters' .grad exists) the backward adds the gate, a1 and a2
table gradients straight into .grad and returns None for them; the grads
accumulated over several micro-batches equal the normal path's at fp32
rounding, as are the other inputs' (whose sums run through atomics in
either path).
SEAM_GRAD_DIRECT_REF=1 keeps the normal path."""

import pytest
import torch

from tests.test_gated_sparse_mlp import _shapes, cuda_ext


@cuda_ext
@pytest.mark.parametrize("ref_env", [False, True])
def test_grad_direct_is_the_accumulated_grad(monkeypatch, ref_env):
    from seam.kernels import gated_sparse_mlp as G
    N, K, m, Nh, Dg, D1, D2 = 64, 128, 8192, 8192, 8, 32, 32
    base = _shapes(N, K, m, Nh, Dg, D1, D2, seed=31)
    idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gam, gp = base
    calls = {"n": 0}
    into0 = G._grad_into

    def spy(ctx, p):
        r = into0(ctx, p)
        calls["n"] += r is not None
        return r
    monkeypatch.setattr(G, "_grad_into", spy)
    if ref_env:
        monkeypatch.setenv("SEAM_GRAD_DIRECT_REF", "1")
    outs = []
    for direct in (False, True):
        monkeypatch.setattr(G, "GRAD_DIRECT", direct)
        P = [t.clone().requires_grad_(True) for t in (gadj, g1, g2, val)]
        gen = torch.Generator().manual_seed(8)
        for mb in range(3):
            v = (P[3] * (1.0 + 0.1 * mb))
            oi, y = G.sparse_mlp2_site(idx, v, gain, adj_g, P[0], a1, P[1],
                                       a2, P[2], gam, gp, n_h=Nh, n_cap=1024,
                                       gate=True, lookup="bitmap-fused")
            gr = torch.randn(y.shape, generator=gen).cuda()
            (y * gr).sum().backward()
        outs.append([p.grad.clone() for p in P])
    # direct path taken on micro-batches 2 and 3 for the three tables
    assert calls["n"] == (0 if ref_env else 6)
    # (the read backward's dh is a shared-memory atomic sum, so even the
    # input's gradient is equal at rounding between two runs of one path)
    for i, (a, b) in enumerate(zip(*outs)):
        assert float((a - b).abs().max()) <= 2e-6 * float(a.abs().max()), i
