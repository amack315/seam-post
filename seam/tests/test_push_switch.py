"""The SWITCHED push MLP (seam/push_mlp.py "SWITCHED ROLES",
cfg.push_switch): the neurons select (key z_push + lam s_self) and give the
linear term, the gate multiplies.

  * the fp64 oracle against a per-token brute force of the rule (loops
    over ids): selection, values, and every gradient (val, gain, gate,
    drive, gamma's, push weights, workspace) against autograd through the
    brute-force values;
  * the fused site's torch selection (push_mlp.select_switch) against the
    brute force, on CPU;
  * a CPU model with push_switch (forward, backward) and the default mode
    unchanged by the new argument (switch=None is today's site);
  * on a GPU: tests/push_gpu_checks.py "switch" (fused vs oracle).
"""

import pytest
import torch

from seam import push_mlp
from tests.test_gated_sparse_mlp import _shapes
from tests.test_push_mlp import _push_table


@pytest.fixture(autouse=True)
def _pos_sel(monkeypatch):
    monkeypatch.setenv("SEAM_POS_SEL", "ncap,gate")
    yield


def _h(idx, val, gain, a1, g1, Nh):
    from seam.sparse import rms_normalize
    N = idx.shape[0]
    xh = rms_normalize(idx, val, gain)
    u = torch.zeros(N, Nh, dtype=val.dtype).scatter_add(
        1, a1.long()[idx.long()].reshape(N, -1),
        (g1[idx.long()] * xh[..., None]).reshape(N, -1))
    return xh, torch.nn.functional.gelu(u)


def _brute(idx, val, gain, adj_g, gadj, a1, g1, pb, pw, gam, gp, q, R, lam,
           k_out, Nh):
    """(oi [N, k_out], y [N, k_out]) by loops over ids; y differentiable."""
    N, K = idx.shape
    xh, h = _h(idx, val, gain, a1, g1, Nh)
    ois, ys = [], []
    for t in range(N):
        p, s = {}, {}
        for k in range(K):
            i = int(idx[t, k])
            for sl in range(adj_g.shape[1]):
                j = int(adj_g[i, sl])
                c = gadj[i, sl] * xh[t, k]
                p[j] = p.get(j, 0.0) + c
                if sl == 0:
                    s[j] = s.get(j, 0.0) + c
        z = {}
        for n in range(Nh):
            if h[t, n] != 0:
                for sl in range(pb.shape[1]):
                    j = int(pb[n, sl])
                    z[j] = z.get(j, 0.0) + pw[n, sl] * h[t, n]
        ent = []
        for j, sj in s.items():
            zj = float(z.get(j, 0.0))
            ent.append((max(zj + lam * float(sj), 0.0), j))
        for j, zj in z.items():
            if j not in s and float(zj) > 0:
                ent.append((float(zj), j))
        ent.sort(key=lambda kv: (-kv[0], kv[1]))
        sel = sorted(ent[:k_out], key=lambda kv: kv[1])
        oi = [j for _, j in sel]
        row = []
        for key, j in sel:
            zj = z.get(j, torch.zeros((), dtype=val.dtype))
            zj = zj + (R[j] * q[t]).sum()
            pj = p.get(j, torch.zeros((), dtype=val.dtype))
            res = torch.zeros((), dtype=val.dtype)
            for k in range(K):
                if int(idx[t, k]) == j:
                    res = val[t, k]
            y = res + zj * (gp + gam * pj)
            row.append(y if (key > 0 and float(y) > 0)
                       else torch.zeros((), dtype=val.dtype))
        ois.append(oi)
        ys.append(torch.stack(row))
    return torch.tensor(ois), torch.stack(ys)


@pytest.mark.parametrize("lam", [1.0, 0.3])
def test_oracle_switch_brute_force(lam):
    from seam.reference.gated_sparse_mlp import sparse_mlp2_site as ref
    N, K, m, Nh, Dg, D1, C, KO = 6, 12, 96, 32, 4, 4, 6, 8
    parts = _shapes(N, K, m, Nh, Dg, D1, 2, seed=2, dev="cpu")
    idx, val, gain, adj_g, gadj, a1, g1, _a2, _g2, gam, gp = parts
    pb, pw = _push_table(Nh, C, m, seed=3)
    gq = torch.Generator().manual_seed(4)
    q = torch.randn(N, 3, generator=gq) * 0.3
    R = torch.randn(m, 3, generator=gq) * 0.3
    learn = [val, gain, gadj, g1, gam, gp, q, R, pw * 3]
    A = [t.clone().double().requires_grad_(True) for t in learn]
    B = [t.clone().double().requires_grad_(True) for t in learn]
    oi, y = ref(idx, A[0], A[1], adj_g, A[2], a1, A[3], None, None, A[4],
                A[5], n_h=Nh, gate=True, k_out=KO, ws_q=A[6], ws_R=A[7],
                push_b=pb, push_w=A[8], switch=lam)
    oib, yb = _brute(idx, B[0], B[1], adj_g, B[2], a1, B[3], pb, B[8], B[4],
                     B[5], B[6], B[7], lam, KO, Nh)
    assert torch.equal(oi.long(), oib)
    assert (y - yb).abs().max() < 1e-12
    assert (y != 0).any()
    # some selected ids got in by pushes alone (no self vote)
    sv = adj_g.long()[idx.long(), 0]
    isself = (oi.long()[:, :, None] == sv[:, None, :]).any(-1)
    assert ((~isself) & (y != 0)).any()
    gr = torch.randn_like(y)
    (y * gr).sum().backward()
    (yb * gr).sum().backward()
    names = ["val", "gain", "gadj", "g1", "gamma", "gamma_p", "q", "R",
             "push_w"]
    for nm, x, w in zip(names, A, B):
        assert x.grad is not None and w.grad is not None, nm
        assert torch.allclose(x.grad, w.grad, atol=1e-11, rtol=1e-9), nm
    assert A[8].grad.abs().sum() > 0 and A[2].grad.abs().sum() > 0


def test_select_switch_matches_brute():
    """The fused site's torch selection (select_switch) on CPU."""
    N, K, m, Nh, Dg, D1, C, KO = 7, 12, 96, 32, 4, 4, 6, 8
    parts = _shapes(N, K, m, Nh, Dg, D1, 2, seed=7, dev="cpu")
    idx, val, gain, adj_g, gadj, a1, g1, _a2, _g2, gam, gp = parts
    pb, pw = _push_table(Nh, C, m, seed=5)
    pw = pw * 3
    _xh, h = _h(idx, val.double(), gain.double(), a1, g1.double(), Nh)
    # the kept list: every neuron (ascending, no sentinel)
    nidx = torch.arange(Nh, dtype=torch.int32).expand(N, Nh).contiguous()
    for lam in (1.0, 0.3):
        oi, og, ores, key, s = push_mlp.select_switch(
            idx, val, gain, adj_g, gadj, 0.0, nidx, h.float(), pb, pw, lam,
            KO, Nh, m)
        zero = torch.zeros(m, 1)
        oib, _ = _brute(idx, val.double(), gain.double(), adj_g,
                        gadj.double(), a1, g1.double(), pb, pw.double(),
                        gam.double(), gp.double(),
                        torch.zeros(N, 1, dtype=torch.float64),
                        zero.double(), lam, KO, Nh)
        assert torch.equal(oi.long(), oib)
        # og = the full gate score, ores = the residual, s = the self vote
        from seam.reference.gate import gate_scores
        cand, p, res, _ = gate_scores(idx, val, gain, adj_g, gadj)
        for t in range(N):
            for c in range(KO):
                j = int(oi[t, c])
                hit = cand[t] == j
                pj = float(p[t][hit][0]) if hit.any() else 0.0
                assert og[t, c].item() == pytest.approx(pj, abs=1e-5)
                hv = idx[t] == j
                rj = float(val[t][hv][0]) if hv.any() else 0.0
                assert ores[t, c].item() == pytest.approx(rj, abs=1e-6)
        assert (s == 0).any() and (s != 0).any()


def _model(**kw):
    from tests.conftest import tiny_cfg
    from seam.model import SeamModel
    base = dict(mlp="gated_sparse", mlp_out="push", pos_sel="gate,ncap",
                sm_nh=64, sm_delta=4, push_c=6)
    base.update(kw)
    cfg = tiny_cfg(**base)
    torch.manual_seed(0)
    return cfg, SeamModel(cfg)


def test_model_cpu_switch():
    cfg, model = _model(push_switch=True, push_switch_lam=1.0)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    out = model(tok, torch.roll(tok, -1, 1))
    out["loss"].backward()
    b = model.blocks[0]
    assert b.push_w.grad is not None and b.push_w.grad.abs().sum() > 0
    assert b.gadj.grad is not None and b.gadj.grad.abs().sum() > 0
    # a different model from the unswitched one on the same init
    cfg0, model0 = _model()
    l0 = model0(tok, torch.roll(tok, -1, 1))["loss"]
    assert float(l0) != float(out["loss"])


def test_switch_config_checks():
    from tests.conftest import tiny_cfg
    with pytest.raises(ValueError):
        tiny_cfg(mlp="gated_sparse", pos_sel="gate,ncap", sm_nh=64,
                 sm_delta=4, push_switch=True)
    with pytest.raises(ValueError):
        tiny_cfg(mlp="gated_sparse", mlp_out="push", pos_sel="gate,ncap",
                 sm_nh=64, sm_delta=4, push_c=6, push_switch=True,
                 push_beta_init=0.5)


def test_default_unchanged_by_switch_none():
    """switch=None is today's oracle bit for bit (static 0 and beta)."""
    from seam.reference.gated_sparse_mlp import sparse_mlp2_site as ref
    N, K, m, Nh, Dg, D1, C = 6, 12, 96, 32, 4, 4, 6
    parts = _shapes(N, K, m, Nh, Dg, D1, 2, seed=2, dev="cpu")
    idx, val, gain, adj_g, gadj, a1, g1, _a2, _g2, gam, gp = parts
    pb, pw = _push_table(Nh, C, m, seed=3)
    for beta in (None, torch.tensor(1.5)):
        a = ref(idx, val, gain, adj_g, gadj, a1, g1, None, None, gam, gp,
                n_h=Nh, gate=True, k_out=8, push_b=pb, push_w=pw, beta=beta)
        b = ref(idx, val, gain, adj_g, gadj, a1, g1, None, None, gam, gp,
                n_h=Nh, gate=True, k_out=8, push_b=pb, push_w=pw, beta=beta,
                switch=None)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
