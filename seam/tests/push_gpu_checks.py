"""The push MLP's fused site against the fp64 oracle (values, every
gradient), for the static 0, beta = 0 given and beta > 0. One process
holds one selection mode (a compile-time macro of the kernels), so
tests/test_push_mlp.py runs this file in its own process with
SEAM_POS_SEL set; collected directly it skips."""

import os

import pytest
import torch

from test_gated_sparse_mlp import _shapes, cuda_ext
from test_push_mlp import _push_table

MODE = os.environ.get("SEAM_POS_SEL", "")
need = pytest.mark.skipif("gate" not in MODE,
                          reason="run through tests/test_push_mlp.py")


@need
@cuda_ext
@pytest.mark.parametrize("mode", ["static0", "beta0", "beta", "switch"])
@pytest.mark.parametrize("ncap", [0, 256])
def test_fused_matches_reference(mode, ncap, monkeypatch):
    # every push offered to the proposals: the fused selection is then
    # exact (push_mlp.push_aggregate; its default offer is an
    # approximation, measured in the commit notes)
    from seam import push_mlp
    monkeypatch.setattr(push_mlp, "PROP_TOP", 64)
    monkeypatch.setattr(push_mlp, "PROP_MIN", 1 << 20)
    from seam.reference.gated_sparse_mlp import sparse_mlp2_site as ref
    from seam.kernels.gated_sparse_mlp import sparse_mlp2_site as fused
    N, K, m, Nh, Dg, D1, C = 32, 128, 8192, 4096, 8, 16, 16
    parts = _shapes(N, K, m, Nh, Dg, D1, 2, seed=3)
    idx, val, gain, adj_g, gadj, a1, g1, _a2, _g2, gam, gp = parts
    pb, pw = _push_table(Nh, C, m, seed=4, dev="cuda")
    r = 16
    gq = torch.Generator().manual_seed(11)
    q = (torch.randn(N, r, generator=gq) * 0.3).cuda()
    R = (torch.randn(m, r, generator=gq) * 0.3).cuda()
    beta = {"static0": None, "beta0": torch.tensor(0.0),
            "beta": torch.tensor(1.5), "switch": None}[mode]
    # the switched roles (seam/push_mlp.py "SWITCHED ROLES"): pushes
    # scaled up so that some outputs enter by pushes alone
    sw = {"switch": 1.0}.get(mode)
    if sw is not None:
        pw = pw * 4
    learn = [val, gain, gadj, g1, gam, gp, q, R, pw]
    if beta is not None:
        learn.append(beta.cuda())
    A = [t.clone().double().requires_grad_(True) for t in learn]
    B = [t.clone().requires_grad_(True) for t in learn]

    def call(f, L, **kw):
        return f(idx, L[0], L[1], adj_g, L[2], a1, L[3], None, None, L[4],
                 L[5], n_h=Nh, n_cap=ncap, gate=True, k_out=64, ws_q=L[6],
                 ws_R=L[7], push_b=pb, push_w=L[8],
                 beta=L[9] if beta is not None else None, switch=sw, **kw)
    oi_r, y_r = call(ref, A)
    oi_f, y_f = call(fused, B, m_out=m)
    assert torch.equal(oi_r.int(), oi_f.int())
    assert (y_r.float() - y_f).abs().max() < 2e-4
    gr = torch.randn_like(y_f)
    (y_r * gr.double()).sum().backward()
    (y_f * gr).sum().backward()
    names = ["val", "gain", "gadj", "g1", "gamma", "gamma_p", "q", "R",
             "push_w", "beta"]
    for nm, x, y in zip(names, A, B):
        s = x.grad.float().abs().max().clamp_min(1e-9)
        rel = ((x.grad.float() - y.grad).abs().max() / s).item()
        assert rel < 2e-4, (nm, rel)
