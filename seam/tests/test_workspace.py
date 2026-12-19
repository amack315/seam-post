"""Linear workspace (seam/workspace.py, cfg.ws_rank): the dense code and
the site term against explicit loops (values and gradients), the
reference site's added term, the fused site against the fp64 reference
(values and gradients incl. dq / dR), R = 0 leaving the fused site's
values bit for bit unchanged (gradients at rounding), and a model-level
CPU check (R = 0 at init = the same model without the workspace; every
workspace parameter gets gradient)."""

import pytest
import torch

from seam import workspace as ws
from tests.test_gated_sparse_mlp import _shapes, cuda_ext


def test_code_matches_loop():
    g = torch.Generator().manual_seed(0)
    m_core, m_head, nh, r, N, K = 40, 12, 3, 5, 7, 9
    m = m_core + nh * m_head
    idx = torch.stack([torch.randperm(m, generator=g)[:K].sort().values
                       for _ in range(N)])
    xh = torch.randn(N, K, generator=g, dtype=torch.float64)
    E = torch.randn(m_core, r, generator=g, dtype=torch.float64)
    s = torch.randn(nh, generator=g, dtype=torch.float64)
    c = ws.code(idx, xh, E, s, m_core, m_head)
    ref = torch.zeros(N, r, dtype=torch.float64)
    for n in range(N):
        for k in range(K):
            i = int(idx[n, k])
            if i < m_core:
                ref[n] += xh[n, k] * E[i]
            else:
                h, core = divmod(i - m_core, m_head)
                ref[n] += xh[n, k] * s[h] * E[core]
    assert torch.allclose(c.double(), ref, atol=1e-5), (c.double() - ref).abs().max()


def test_site_term_matches_loop_and_grads():
    g = torch.Generator().manual_seed(1)
    N, KO, r, mw = 6, 5, 4, 30
    oi = torch.randint(0, mw, (N, KO), generator=g)
    q = torch.randn(N, r, generator=g, dtype=torch.float64, requires_grad=True)
    R = torch.randn(mw, r, generator=g, dtype=torch.float64, requires_grad=True)
    w = ws.site_term(oi, q, R)
    ref = torch.stack([torch.stack([(R[oi[n, j]] * q[n]).sum()
                                    for j in range(KO)]) for n in range(N)])
    assert torch.allclose(w.double(), ref.detach(), atol=1e-5)
    dw = torch.randn(N, KO, generator=g, dtype=torch.float64)
    gq, gR = torch.autograd.grad((ref * dw).sum(), (q, R))
    dq, dR = ws.site_grads(oi, q.detach(), R.detach(), dw)
    assert torch.allclose(dq.double(), gq, atol=1e-5)
    assert torch.allclose(dR.double(), gR, atol=1e-5)


@pytest.mark.parametrize("gate", [False, True])
def test_reference_site_ws_term(gate):
    """y(with ws) - y(without) = og * gamma * w (gate form) / gamma * w,
    og read off a third call with gamma_p moved."""
    from seam.reference.gated_sparse_mlp import sparse_mlp2_site as ref
    N, K, m, Nh, Dg, D1, D2 = 8, 16, 256, 128, 4, 4, 4
    parts = _shapes(N, K, m, Nh, Dg, D1, D2, seed=5, dev="cpu")
    idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gam, gp = parts
    val, gain, gadj, g1, g2 = (t.double() for t in (val, gain, gadj, g1, g2))
    gam, gp = gam.double(), gp.double()
    r = 6
    g = torch.Generator().manual_seed(7)
    q = torch.randn(N, r, generator=g, dtype=torch.float64)
    R = torch.randn(m, r, generator=g, dtype=torch.float64)
    call = lambda gpv, **kw: ref(idx, val, gain, adj_g, gadj, a1, g1, a2, g2,
                                 gam, gpv, n_h=Nh, gate=gate, **kw)
    oi0, y0 = call(gp)
    oi1, y1 = call(gp, ws_q=q, ws_R=R)
    assert torch.equal(oi0, oi1)
    w = torch.einsum("nkr,nr->nk", R[oi0.long()], q)
    if gate:
        _, y2 = call(gp + 1.0)
        og = y2 - y0
        assert torch.allclose(y1 - y0, og * gam * w, atol=1e-9)
    else:
        assert torch.allclose(y1 - y0, gam * w, atol=1e-9)


@cuda_ext
@pytest.mark.parametrize("gate", [False, True])
def test_fused_matches_reference_with_ws(gate):
    from seam.reference.gated_sparse_mlp import sparse_mlp2_site as ref
    from seam.kernels.gated_sparse_mlp import sparse_mlp2_site as fused
    N, K, m, Nh, Dg, D1, D2 = 32, 128, 8192, 4096, 8, 16, 8
    parts = _shapes(N, K, m, Nh, Dg, D1, D2, seed=3)
    idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gam, gp = parts
    r = 16
    g = torch.Generator().manual_seed(11)
    q = (torch.randn(N, r, generator=g) * 0.3).cuda()
    R = (torch.randn(m, r, generator=g) * 0.3).cuda()
    learn = [val, gain, gadj, g1, g2, gam, gp, q, R]
    A = [t.clone().double().requires_grad_(True) for t in learn]
    B = [t.clone().requires_grad_(True) for t in learn]

    def call(f, L):
        return f(idx, L[0], L[1], adj_g, L[2], a1, L[3], a2, L[4], L[5], L[6],
                 n_h=Nh, gate=gate, ws_q=L[7], ws_R=L[8])
    oi_r, y_r = call(ref, A)
    oi_f, y_f = call(fused, B)
    assert torch.equal(oi_r.int(), oi_f.int())
    assert (y_r.float() - y_f).abs().max() < 2e-4
    gr = torch.randn_like(y_f)
    (y_r * gr.double()).sum().backward()
    (y_f * gr).sum().backward()
    names = ["val", "gain", "gadj", "g1", "g2", "gamma", "gamma_p", "q", "R"]
    for nm, x, y in zip(names, A, B):
        s = x.grad.float().abs().max().clamp_min(1e-9)
        rel = ((x.grad.float() - y.grad).abs().max() / s).item()
        assert rel < 2e-4, (nm, rel)
        assert y.grad.abs().sum() > 0, nm


@cuda_ext
def test_fused_r_zero_is_unchanged():
    from seam.kernels.gated_sparse_mlp import sparse_mlp2_site as fused
    N, K, m, Nh, Dg, D1, D2 = 32, 128, 8192, 4096, 8, 16, 8
    parts = _shapes(N, K, m, Nh, Dg, D1, D2, seed=4)
    idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gam, gp = parts
    q = torch.randn(N, 16, device="cuda")
    R = torch.zeros(m, 16, device="cuda")
    outs = []
    for kw in ({}, {"ws_q": q, "ws_R": R}):
        L = [t.clone().requires_grad_(True) for t in (val, gain, g1, g2)]
        oi, y = fused(idx, L[0], L[1], adj_g, gadj, a1, L[2], a2, L[3], gam,
                      gp, n_h=Nh, gate=True, **kw)
        y.sum().backward()
        outs.append((oi, y, [t.grad for t in L]))
    (o0, y0, g0), (o1, y1, g1_) = outs
    assert torch.equal(o0, o1) and torch.equal(y0, y1)
    # gradients: equal at fp32 rounding only -- the backward kernels' atomic
    # sums are not order-fixed, so two calls of the SAME site differ too
    for a, b in zip(g0, g1_):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-6)


def _cfg(**kw):
    from tests.test_heads import _small_cfg
    return _small_cfg(**kw)


def test_model_r_zero_equals_base_and_grads_flow():
    from seam.model import SeamModel
    torch.manual_seed(0)
    m0 = SeamModel(_cfg())
    torch.manual_seed(0)
    m1 = SeamModel(_cfg(ws_rank=8))            # asserts the analytic count
    sd0 = m0.state_dict()
    for k, v in m1.state_dict().items():
        if k in sd0:
            assert torch.equal(sd0[k], v), k
    tok = torch.randint(0, 300, (2, 64), generator=torch.Generator().manual_seed(3))
    tgt = torch.randint(0, 300, (2, 64), generator=torch.Generator().manual_seed(4))
    l0 = m0(tok, targets=tgt)["loss"]
    l1 = m1(tok, targets=tgt)["loss"]
    assert torch.equal(l0, l1), (l0, l1)
    # R moved off zero: every workspace parameter gets gradient
    with torch.no_grad():
        m1.ws_R.normal_(0, 0.1)
    out = m1(tok, targets=tgt)
    assert not torch.equal(out["loss"], l0)
    out["loss"].backward()
    for p in (m1.ws_E, m1.ws_R, m1.ws_s, m1.blocks[0].ws_A,
              m1.blocks[1].ws_A):
        assert p.grad is not None and p.grad.abs().sum() > 0


# ---- the kernels (kernels/workspace_ops.py) against the plain-torch path
# (SEAM_WS_REF=1): values and gradients

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _zipf_stream(N, K, m, g):
    """[N, K] ascending distinct ids in [0, m), Zipf-heavy (hot ids shared
    by most tokens, as in the real stream)."""
    p = 1.0 / torch.arange(1, m + 1, dtype=torch.float64)
    rows = [torch.multinomial(p, K, replacement=False, generator=g).sort()
            .values for _ in range(N)]
    return torch.stack(rows).int()


def _rel(a, b):
    return ((a.double() - b.double()).abs().max()
            / b.double().abs().max().clamp_min(1e-30)).item()


def _set_ref(monkeypatch, ref):
    if ref:
        monkeypatch.setenv("SEAM_WS_REF", "1")
    else:
        monkeypatch.delenv("SEAM_WS_REF", raising=False)


@_gpu
@pytest.mark.parametrize("heads", [True, False])
@pytest.mark.parametrize("vdt", [torch.float32, torch.bfloat16])
def test_code_stream_kernel_matches_ref(monkeypatch, heads, vdt):
    """code_stream (x_hat formed in the kernel, its rmsnorm backward fused)
    against xhat + code on the plain-torch path: c, d val, d gain, dE, ds."""
    g = torch.Generator().manual_seed(23)
    m_core, m_head, nh, r, N, K = 4096, 2048, 8, 128, 777, 128
    m = m_core + nh * m_head if heads else m_core
    idx = _zipf_stream(N, K, m, g).cuda()
    val0 = torch.randn(N, K, generator=g).cuda().to(vdt)
    gain0 = (1 + 0.1 * torch.randn(m, generator=g)).cuda()
    E0 = (torch.randn(m_core, r, generator=g) / r ** 0.5).cuda()
    s0 = (1 + 0.3 * torch.rand(nh, generator=g)).cuda() if heads else None
    dc = torch.randn(N, r, generator=g).cuda()
    # all-zero stream rows (norm_eps = 0: r = 1e15, r^3 overflows fp32),
    # one with a zero and one with a live upstream gradient
    val0[0] = 0
    val0[1] = 0
    dc[0] = 0
    outs = []
    for ref in (True, False):
        _set_ref(monkeypatch, ref)
        val = val0.clone().requires_grad_(True)
        gain = gain0.clone().requires_grad_(True)
        E = E0.clone().requires_grad_(True)
        s = s0.clone().requires_grad_(True) if heads else None
        c = ws.code_stream(idx, val, gain, E, s, 0.0, m_core,
                           m_head if heads else 0)
        (c * dc).sum().backward()
        assert torch.isfinite(val.grad).all() and torch.isfinite(
            gain.grad).all() and torch.isfinite(E.grad).all()
        outs.append([c.detach(), val.grad.float(), gain.grad, E.grad]
                    + ([s.grad] if heads else []))
    # d val in bf16 is one rounding of the same fp32 number: compare at
    # bf16 resolution there
    tol = {"dval": 1e-5 if vdt == torch.float32 else 8e-3}
    for nm, a, b in zip(["c", "dval", "dgain", "dE", "ds"], outs[0],
                        outs[1]):
        assert _rel(b, a) < tol.get(nm, 1e-5), (nm, _rel(b, a))


@_gpu
def test_site_kernels_match_ref(monkeypatch):
    g = torch.Generator().manual_seed(22)
    m, r, N, KO = 4096, 128, 999, 64
    oi = _zipf_stream(N, KO, m, g).cuda()
    q = torch.randn(N, r, generator=g).cuda()
    R = (0.02 * torch.randn(m, r, generator=g)).cuda()
    dw = torch.randn(N, KO, generator=g).cuda()
    res = []
    for ref in (True, False):
        _set_ref(monkeypatch, ref)
        res.append((ws.site_terms(oi, q, R),) + ws.site_grads(oi, q, R, dw))
    for nm, a, b in zip(["w", "dq", "dR"], res[0], res[1]):
        assert _rel(b, a) < 1e-5, (nm, _rel(b, a))


@cuda_ext
def test_model_fused_ws_matches_ref(monkeypatch):
    """The whole model on the cuda backend: loss and the workspace's and
    the MLP gains' gradients at fp32 rounding, kernels against
    SEAM_WS_REF."""
    from seam.model import SeamModel
    torch.manual_seed(0)
    m1 = SeamModel(_cfg(ws_rank=16, backend="cuda", mlp_delta=8)).cuda()
    with torch.no_grad():
        m1.ws_R.normal_(0, 0.1)
        m1.ws_s.mul_(1.3)
    gen = torch.Generator().manual_seed(3)
    tok = torch.randint(0, 300, (2, 64), generator=gen).cuda()
    tgt = torch.randint(0, 300, (2, 64), generator=gen).cuda()
    got = []
    for ref in (True, False):
        _set_ref(monkeypatch, ref)
        m1.zero_grad(set_to_none=True)
        loss = m1(tok, targets=tgt)["loss"]
        loss.backward()
        got.append((loss.detach(),
                    {n: p.grad.detach().clone()
                     for n, p in m1.named_parameters()
                     if p.grad is not None
                     and ("ws_" in n or "gain_mlp" in n)}))
    (l0, g0), (l1, g1) = got
    assert abs(l0.item() - l1.item()) <= 1e-5 * abs(l0.item())
    assert g0.keys() == g1.keys() and "ws_E" in g0
    for k in g0:
        assert _rel(g1[k], g0[k]) < 1e-4, (k, _rel(g1[k], g0[k]))


@cuda_ext
def test_model_ws_grad_direct(monkeypatch):
    """Three micro-batches with the direct accumulation of dE / dR into
    .grad (SeamModel._grad_direct, kernels/gated_sparse_mlp GRAD_DIRECT)
    equal the normal path at fp32 rounding, and the direct path is taken
    (2 layers x 2 later micro-batches x (E, R))."""
    from seam.model import SeamModel
    from seam.kernels import gated_sparse_mlp as G
    torch.manual_seed(0)
    m1 = SeamModel(_cfg(ws_rank=16, backend="cuda", mlp_delta=8)).cuda()
    with torch.no_grad():
        m1.ws_R.normal_(0, 0.1)
    gen = torch.Generator().manual_seed(5)
    batches = [(torch.randint(0, 300, (2, 64), generator=gen).cuda(),
                torch.randint(0, 300, (2, 64), generator=gen).cuda())
               for _ in range(3)]
    calls = {"n": 0}
    into0 = G._grad_into

    def spy(ctx, p):
        r = into0(ctx, p)
        calls["n"] += r is not None and p.shape == m1.ws_E.shape
        return r
    monkeypatch.setattr(G, "_grad_into", spy)
    got = []
    for direct in (False, True):
        m1.zero_grad(set_to_none=True)
        m1._grad_direct = direct
        for tok, tgt in batches:
            m1(tok, targets=tgt)["loss"].backward()
        got.append({k: m1.get_parameter(k).grad.clone()
                    for k in ("ws_E", "ws_R", "ws_s")})
    assert calls["n"] == 2 * 2 * 2
    for k in got[0]:
        assert _rel(got[1][k], got[0][k]) < 1e-5, (k, _rel(got[1][k],
                                                         got[0][k]))
