"""The push MLP (seam/push_mlp.py, cfg.mlp_out = "push").

  * the EQUIVALENCE CHECK (README.md "Correctness protocol"): on the fp64 oracle, a push table and
    the read table holding the same edges (its transpose, rows padded with
    zero-weight slots to a fixed width) give the same selection, values
    and gradients (x, gains, gate, drive, gamma's, the workspace and every
    edge weight), with beta absent (the static 0) and with beta = 0 given;
  * beta > 0 on the oracle against a per-token brute force of the rule;
  * the torch pieces of the fused site (pull_plan / pull_fwd / pull_bwd,
    push_aggregate + select_union) against dense forms, on CPU;
  * the starting wiring (drivers, tied, the tied gate rows), the evidence
    (track_ref through accumulate) and a CPU refresh;
  * a CPU model with the push table (forward, backward, beta's gradient);
  * on a GPU: the fused site against the oracle (values, gradients).
"""

import math

import pytest
import torch

from seam import push_mlp
from tests.test_gated_sparse_mlp import _shapes, cuda_ext


@pytest.fixture(autouse=True)
def _pos_sel(monkeypatch):
    monkeypatch.setenv("SEAM_POS_SEL", "ncap,gate")
    yield


def _push_table(Nh, C, m, seed, dev="cpu", lo=0):
    g = torch.Generator().manual_seed(seed)
    b = torch.randint(lo, m, (Nh, C), generator=g, dtype=torch.int32)
    w = torch.randn(Nh, C, generator=g) * 0.5
    return b.to(dev), w.to(dev)


def _transpose(push_b, push_w, m):
    """The read table holding push_b / push_w's edges: a2 [m, D2] (neuron
    ids), g2 [m, D2] (weights, 0 on padding), and slot [Nh, C] -> the flat
    index j * D2 + k of each push edge in g2."""
    Nh, C = push_b.shape
    tb = push_b.reshape(-1).long()
    cnt = torch.bincount(tb, minlength=m)
    D2 = max(1, int(cnt.max()))
    a2 = torch.zeros(m, D2, dtype=torch.int32)
    g2 = torch.zeros(m, D2, dtype=push_w.dtype)
    fill = torch.zeros(m, dtype=torch.int64)
    slot = torch.empty(Nh * C, dtype=torch.int64)
    for e in range(Nh * C):
        j = int(tb[e])
        k = int(fill[j])
        fill[j] += 1
        a2[j, k] = e // C
        g2[j, k] = push_w.reshape(-1)[e]
        slot[e] = j * D2 + k
    return a2, g2, slot.view(Nh, C)


@pytest.mark.parametrize("beta0", [None, "zero"])
@pytest.mark.parametrize("ncap", [0, 24])
def test_oracle_push_equals_transposed_read(beta0, ncap):
    from seam.reference.gated_sparse_mlp import sparse_mlp2_site as ref
    N, K, m, Nh, Dg, D1, C = 12, 16, 256, 64, 4, 4, 6
    parts = _shapes(N, K, m, Nh, Dg, D1, 2, seed=5, dev="cpu")
    idx, val, gain, adj_g, gadj, a1, g1, _a2, _g2, gam, gp = parts
    pb, pw = _push_table(Nh, C, m, seed=9)
    a2, g2, slot = _transpose(pb, pw, m)
    r = 5
    gq = torch.Generator().manual_seed(4)
    q = torch.randn(N, r, generator=gq) * 0.3
    R = torch.randn(m, r, generator=gq) * 0.3
    common = [val, gain, gadj, g1, gam, gp, q, R]
    A = [t.clone().double().requires_grad_(True) for t in common + [pw]]
    B = [t.clone().double().requires_grad_(True) for t in common + [g2]]
    beta = None if beta0 is None else torch.zeros((), dtype=torch.float64)
    oi_p, y_p = ref(idx, A[0], A[1], adj_g, A[2], a1, A[3], None, None, A[4],
                    A[5], n_h=Nh, n_cap=ncap, gate=True, k_out=8,
                    ws_q=A[6], ws_R=A[7], push_b=pb, push_w=A[8], beta=beta)
    oi_r, y_r = ref(idx, B[0], B[1], adj_g, B[2], a1, B[3], a2, B[8], B[4],
                    B[5], n_h=Nh, n_cap=ncap, gate=True, k_out=8,
                    ws_q=B[6], ws_R=B[7])
    assert torch.equal(oi_p, oi_r)
    assert (y_p - y_r).abs().max() < 1e-12
    assert (y_p != 0).any()
    gr = torch.randn_like(y_p)
    (y_p * gr).sum().backward()
    (y_r * gr).sum().backward()
    names = ["val", "gain", "gadj", "g1", "gamma", "gamma_p", "q", "R"]
    for nm, x, y in zip(names, A, B):
        assert torch.allclose(x.grad, y.grad, atol=1e-12, rtol=1e-10), nm
    # the edge weights: push_w[n, s] against g2 at the edge's read slot
    gp_w = A[8].grad.reshape(-1)
    g2_at = B[8].grad.reshape(-1)[slot.reshape(-1)]
    assert torch.allclose(gp_w, g2_at, atol=1e-12, rtol=1e-10)
    assert gp_w.abs().sum() > 0


def _brute(idx, val, gain, adj_g, gadj, h, pb, pw, beta, k_out, m):
    """The push rule per token, by plain loops over ids (beta > 0)."""
    from seam.sparse import rms_normalize
    N, K = idx.shape
    xh = rms_normalize(idx, val, gain)
    out = []
    for t in range(N):
        p = {}
        for k in range(K):
            i = int(idx[t, k])
            for s in range(adj_g.shape[1]):
                j = int(adj_g[i, s])
                p[j] = p.get(j, 0.0) + float(gadj[i, s]) * float(xh[t, k])
        z = {}
        for n in range(h.shape[1]):
            if h[t, n] != 0:
                for s in range(pb.shape[1]):
                    j = int(pb[n, s])
                    z[j] = z.get(j, 0.0) + float(pw[n, s]) * float(h[t, n])
        ent = []
        for j, pj in p.items():
            ent.append((max(pj + beta * z.get(j, 0.0), 0.0), j))
        for j, zj in z.items():
            if j not in p and beta * zj > 0:
                ent.append((beta * zj, j))
        ent.sort(key=lambda kv: (-kv[0], kv[1]))
        out.append(sorted(j for _, j in ent[:k_out]))
    return torch.tensor(out)


def test_oracle_beta_positive_brute_force():
    from seam.reference.gated_sparse_mlp import sparse_mlp2_site as ref
    N, K, m, Nh, Dg, D1, C = 6, 16, 128, 32, 4, 4, 6
    parts = _shapes(N, K, m, Nh, Dg, D1, 2, seed=2, dev="cpu")
    idx, val, gain, adj_g, gadj, a1, g1, _a2, _g2, gam, gp = parts
    val, gain, gadj, g1 = (t.double() for t in (val, gain, gadj, g1))
    pb, pw = _push_table(Nh, C, m, seed=3)
    pw = (pw.double() * 3).requires_grad_(True)
    beta = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    oi, y = ref(idx, val, gain, adj_g, gadj, a1, g1, None, None, gam.double(),
                gp.double(), n_h=Nh, gate=True, k_out=8, push_b=pb,
                push_w=pw, beta=beta)
    # h of the oracle (n_cap 0: every driven neuron)
    from seam.sparse import rms_normalize
    xh = rms_normalize(idx, val, gain)
    u = torch.zeros(N, Nh, dtype=torch.float64).scatter_add_(
        1, a1.long()[idx.long()].reshape(N, -1),
        (g1[idx.long()] * xh[..., None]).reshape(N, -1))
    h = torch.nn.functional.gelu(u)
    bf = _brute(idx, val, gain, adj_g, gadj, h, pb, pw.detach(), 2.0, 8, m)
    assert torch.equal(oi.long(), bf)
    # some outputs got in by pushes alone, and they carry beta's gradient
    y.sum().backward()
    assert beta.grad is not None and beta.grad.abs() > 0
    assert pw.grad.abs().sum() > 0


def _lists(N, KO, KN, m, Nh, seed):
    g = torch.Generator().manual_seed(seed)
    oi = torch.stack([torch.randperm(m, generator=g)[:KO].sort().values
                      for _ in range(N)])
    nl = []
    for _ in range(N):
        k = int(torch.randint(KN // 2, KN + 1, (1,), generator=g))
        ids = torch.randperm(Nh, generator=g)[:k].sort().values
        nl.append(torch.cat([ids, torch.full((KN - k,), Nh)]))
    nidx = torch.stack(nl)
    h = torch.randn(N, KN, generator=g, dtype=torch.float64) \
        * (nidx < Nh)
    return oi, nidx, h


@pytest.mark.parametrize("form", ["pull", "push"])
def test_pull_matches_dense(form, monkeypatch):
    if form == "push":
        monkeypatch.setattr(push_mlp, "PULL_MAX", 0)
        monkeypatch.setattr(push_mlp, "PUSH_CHUNK", 3)
    N, KO, KN, m, Nh, C = 10, 12, 20, 96, 40, 5
    oi, nidx, h = _lists(N, KO, KN, m, Nh, 1)
    pb, pw = _push_table(Nh, C, m, seed=2)
    pw = pw.double()
    plan = push_mlp.pull_plan(oi, nidx, pb, Nh, m)
    z = push_mlp.pull_fwd(plan, pw, h, N * KO, dtype=torch.float64) \
        .view(N, KO)
    # dense: h over all neurons, W [Nh, m]
    hd = torch.zeros(N, Nh + 1, dtype=torch.float64).scatter_(1, nidx, h)
    hd = hd[:, :Nh].clone().requires_grad_(True)
    pwr = pw.clone().requires_grad_(True)
    W = torch.zeros(Nh * m, dtype=torch.float64).scatter_add(
        0, torch.arange(Nh).repeat_interleave(C) * m + pb.long().reshape(-1),
        pwr.reshape(-1)).view(Nh, m)
    zd = (hd @ W).gather(1, oi)
    assert torch.allclose(z, zd.detach(), atol=1e-12)
    dz = torch.randn(N, KO, dtype=torch.float64)
    (zd * dz).sum().backward()
    dw, dh = push_mlp.pull_bwd(plan, pw, h, dz)
    assert torch.allclose(dw, pwr.grad, atol=1e-12)
    dh_d = hd.grad.gather(1, nidx.clamp(max=Nh - 1)) * (nidx < Nh)
    assert torch.allclose(dh, dh_d, atol=1e-12)


@pytest.mark.parametrize("agg", ["push_aggregate", "push_aggregate_exact"])
def test_aggregate_and_union_match_dense(agg):
    from seam.reference.gate import gate_scores
    N, K, m, Nh, Dg, C, KN, KO = 9, 16, 128, 48, 4, 6, 24, 8
    parts = _shapes(N, K, m, Nh, Dg, 4, 2, seed=8, dev="cpu")
    idx, val, gain, adj_g, gadj = parts[:5]
    _, nidx, h = _lists(N, 1, KN, m, Nh, 4)
    h = h.abs() * 2
    pb, pw = _push_table(Nh, C, m, seed=6)
    cand, p, res, is_last = gate_scores(idx, val, gain, adj_g, gadj)
    for beta in (0.0, 0.7, 5.0):
        bt = torch.tensor(beta)
        zc, pid, pz = getattr(push_mlp, agg)(cand, nidx, h.float(), pb, pw,
                                              Nh, m, KO, chunk=4)
        res_p = push_mlp.residual_at(pid, idx, val)
        oi, og, ores, key = push_mlp.select_union(cand, p, res, is_last, zc,
                                                  pid, pz, res_p, bt, KO)
        hd = torch.zeros(N, Nh + 1).scatter_(1, nidx, h.float())[:, :Nh]
        W = torch.zeros(Nh, m).index_put_(
            (torch.arange(Nh).repeat_interleave(C), pb.long().reshape(-1)),
            pw.reshape(-1), accumulate=True)
        zall = hd @ W
        # (a run of equal candidates: its last slot holds z)
        assert torch.allclose(zc[is_last], zall.gather(1, cand.long())[is_last],
                              atol=1e-5)
        bf = _brute(idx, val, gain, adj_g, gadj, hd.double(), pb,
                    pw.double(), beta, KO, m) if beta > 0 else None
        if bf is not None:
            assert torch.equal(oi.long(), bf)
        else:
            # beta 0: today's selection, the gate alone
            key0 = p.clamp_min(0).masked_fill(~is_last, -1.0)
            o = torch.argsort(key0, dim=1, descending=True,
                               stable=True)[:, :KO]
            assert torch.equal(oi.long(), cand.gather(1, o).sort(1).values)


def test_init_drivers_and_tied():
    from tests.conftest import tiny_cfg
    cfg = tiny_cfg(mlp="gated_sparse", mlp_out="push", pos_sel="gate,ncap",
                   sm_nh=32, sm_delta=8, push_c=6)
    g = torch.Generator().manual_seed(0)
    a1 = torch.randint(0, 32, (cfg.m, 8), generator=g, dtype=torch.int32)
    b, w, pref = push_mlp.init_tables(cfg, 0, a1)
    assert pref is None and b.shape == (32, 6)
    for n in range(32):
        drivers = set((a1 == n).any(1).nonzero().reshape(-1).tolist())
        row = b[n].tolist()
        if len(drivers) >= 6:
            assert set(row) <= drivers and len(set(row)) == 6
    assert abs(float(w.std()) - 1 / math.sqrt(6)) < 0.15
    cfg2 = tiny_cfg(mlp="gated_sparse", mlp_out="push", pos_sel="gate,ncap",
                    sm_nh=32, sm_delta=8, push_c=6, push_init="tied",
                    push_tie_slots=3, push_tie_lambda=2.0)
    cfg2.embed_n_ids = 100
    b2, w2, pref2 = push_mlp.init_tables(cfg2, 1, a1)
    assert torch.equal(b2[:, 0], pref2)
    assert int(pref2.min()) >= 100 and int(pref2.max()) < cfg2.m
    assert torch.allclose(w2[:, 0], torch.full((32,), 1 / math.sqrt(6)))
    g1 = torch.randn(cfg.m, 8, generator=g)
    adj = torch.randint(0, cfg.m, (cfg.m, 4), generator=g, dtype=torch.int32)
    adj[:, 0] = torch.arange(cfg.m, dtype=torch.int32)
    gadj = torch.randn(cfg.m, 4, generator=g)
    adj0, gadj0 = adj.clone(), gadj.clone()
    push_mlp.tie_gate(cfg2, adj, gadj, a1, g1, pref2)
    assert torch.equal(adj[:, 0], adj0[:, 0])
    sel = g1.abs().topk(3, dim=1).indices
    want = pref2.long()[a1.long().gather(1, sel)]
    wv = 2.0 * g1.gather(1, sel)
    tied = adj[:, 1:4].long() == want
    assert tied.float().mean() > 0.9
    assert torch.allclose(gadj[:, 1:4][tied], wv[tied])
    assert torch.equal(adj[:, 1:4][~tied], adj0[:, 1:4][~tied])


def test_accumulate_evidence_on_cpu():
    """The live slot (n -> j) collects sum_t h_n dz_j over the tokens where
    n is kept and j selected."""
    N, KO, KN, m, Nh, C = 6, 8, 12, 64, 20, 4
    oi, nidx, h = _lists(N, KO, KN, m, Nh, 3)
    pb, _ = _push_table(Nh, C, m, seed=5)
    trk = torch.cat([pb, torch.randint(0, m, (Nh, C), dtype=torch.int32)], 1)
    trk = torch.cat([trk, torch.zeros(1, 2 * C, dtype=torch.int32)])
    from seam.gate_rewire import sort_shadow
    sort_shadow(C, trk)
    ev = torch.zeros(Nh + 1, 2 * C)
    ev2 = torch.zeros_like(ev)
    dz = torch.randn(N, KO)
    push_mlp.accumulate((trk, ev, ev2, None, C, None, 0), nidx, h.float(),
                        oi, dz, m)
    want = torch.zeros(Nh + 1, 2 * C)
    for t in range(N):
        for a in range(KN):
            n = int(nidx[t, a])
            for c in range(2 * C):
                j = int(trk[n, c])
                hit = (oi[t] == j).nonzero()
                if len(hit):
                    want[n, c] += float(h[t, a]) * float(dz[t, int(hit[0])])
    assert torch.allclose(ev[:Nh], want[:Nh], atol=1e-5)


def _model(**kw):
    from tests.conftest import tiny_cfg
    from seam.model import SeamModel
    base = dict(mlp="gated_sparse", mlp_out="push", pos_sel="gate,ncap",
                sm_nh=64, sm_delta=4, push_c=6)
    base.update(kw)
    cfg = tiny_cfg(**base)
    torch.manual_seed(0)
    return cfg, SeamModel(cfg)


@pytest.mark.parametrize("kw", [{}, {"push_init": "tied"},
                                {"push_init": "tied", "push_beta_learn": True,
                                 "push_beta_init": 0.3,
                                 "push_beta_floor": 0.1}])
def test_model_cpu(kw):
    cfg, model = _model(**kw)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    model(tok, torch.roll(tok, -1, 1))["loss"].backward()
    b = model.blocks[0]
    assert b.push_w.grad is not None and b.push_w.grad.abs().sum() > 0
    assert getattr(b, "a2s", None) is None
    if cfg.push_beta_learn:
        assert b.push_beta.grad is not None
        with torch.no_grad():
            b.push_beta.fill_(-1.0)
        push_mlp.clamp_beta(model)
        assert float(b.push_beta) == pytest.approx(0.1)
    if cfg.push_init == "tied":
        assert hasattr(b, "push_pref")
        assert torch.equal(b.adj_track[:, :cfg.mlp_delta], b.adj)
        assert 0.0 < float(push_mlp.tie_rate(b)) <= 1.0


def test_refresh_cpu_keeps_mirror():
    cfg, model = _model()
    g = torch.Generator().manual_seed(1)
    for b in model.blocks:
        b.push_ev.copy_(torch.randn(b.push_ev.shape, generator=g))
        b.push_ev2.copy_(b.push_ev.abs() * 0.01 + 1e-6)
        b.push_age.fill_(8)
    model._total_steps = 1000
    model._tok_scale = 1.0
    w0 = [b.push_w.detach().clone() for b in model.blocks]
    n = 0
    for step in range(cfg.refresh_every):
        n += push_mlp.refresh(model, step, None, 1, None)
    assert n > 0
    changed = False
    for b, w in zip(model.blocks, w0):
        assert torch.equal(b.push_track[:-1, :cfg.push_c], b.push_b)
        changed |= not torch.equal(b.push_w.detach(), w)
    assert changed


# ---------------------------------------------------------------------------
# GPU: the fused site against the oracle (tests/push_gpu_checks.py in a
# process of its own: the kernels take the selection mode at compile time)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fused_site_in_pos_sel_process():
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-x", "-q",
         "tests/push_gpu_checks.py"], cwd=root,
        env={**os.environ, "SEAM_POS_SEL": "ncap,gate"},
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]


def test_beta_floor_master():
    """clamp_beta with the optimizer puts the floor into MasterAdamW's fp32
    master (step() copies the masters over the params): beta stays at the
    floor under a gradient pushing it down. Without the optimizer (an
    earlier call) the master drifts below and the next step writes
    it back over the param."""
    from types import SimpleNamespace
    from train.optim import MasterAdamW

    class _B(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.push_beta = torch.nn.Parameter(torch.tensor(0.1))

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([_B(), _B()])
            self.cfg = SimpleNamespace(mlp_out="push", push_beta_learn=True,
                                       push_beta_floor=0.08)

    for with_opt in (True, False):
        m = _M()
        opt = MasterAdamW(m, 1e-2, 1, 1000)
        for step in range(20):
            for b in m.blocks:
                b.push_beta.grad = torch.ones(())     # pushes beta down
            opt.step(step)
            # train.py: the clamp right after opt.step (with the optimizer)
            if with_opt:
                push_mlp.clamp_beta(m, opt)
            seen = [float(b.push_beta) for b in m.blocks]  # the readout
            # model.rewire_step's call (no optimizer): after the readout
            push_mlp.clamp_beta(m)
        if with_opt:
            assert min(seen) >= 0.08 - 1e-7
            assert all(float(mp) >= 0.08 - 1e-7 for mp in opt.masters)
        else:
            assert min(seen) < 0.0                    # the master drifted


def test_push_free_only_shadows_and_reservoir():
    """cfg.push_free_only: the starting shadows of every neuron row are free
    ids; reservoir nominees on token / category ids are discarded before
    admission (half of the planted nominees are token ids: none tracked
    after a full sweep, the free half admitted); without the flag the same
    plant puts token ids into the shadows."""
    def run(fo):
        cfg, model = _model(push_free_only=fo)
        nE = cfg.embed_n_ids
        nh, C = cfg.sm_nh_eff, cfg.push_c
        assert 0 < nE < push_mlp.out_ids(cfg)
        init_tok = sum(int((b.push_track[:nh, C:] < nE).sum())
                       for b in model.blocks)
        planted = []
        with torch.no_grad():
            for b in model.blocks:
                P = b.push_res.shape[1]
                ids = torch.randint(0, nE, (nh + 1, P))
                ids[:, 1::2] = torch.randint(nE, push_mlp.out_ids(cfg),
                                             (nh + 1, P // 2))
                mag = torch.full(ids.shape, 1.0).view(torch.int32).long()
                b.push_res.copy_((mag << 31) | ids)
                planted.append(ids)
        model._total_steps, model._tok_scale = 1000, 1.0
        for step in range(cfg.refresh_every):
            push_mlp.refresh(model, step, None, 1, None)
        tok = sum(int((b.push_track[:nh, C:] < nE).sum())
                  for b in model.blocks)
        hit = sum(int((b.push_track[:nh, C:, None]
                       == p[:nh, None, 1::2]).any(-1).sum())
                  for b, p in zip(model.blocks, planted))
        mirror = all(torch.equal(b.push_track[:nh, :C], b.push_b)
                     for b in model.blocks)
        return init_tok, tok, hit, mirror

    i0, t0, h0, m0 = run(False)
    i1, t1, h1, m1 = run(True)
    assert i0 > 0 and t0 > 0        # unrestricted: token shadows present
    assert i1 == 0 and t1 == 0      # restricted: none at init, none after
    assert h1 > 0                   # the free half was admitted
    assert m0 and m1


def test_free_home_sets():
    """cfg.free_home: each layer's home set is exactly S free ids, sorted,
    the same on every call, different across layers; every starting gate
    target outside slot 0 (live and shadow) and, with free_home_push,
    every starting push target and push shadow of a neuron row lies in its
    layer's set; slot 0 and the live mirrors unchanged; rewiring afterwards
    may leave the set (not tested: no restriction is added)."""
    from seam import init
    cfg0, _ = _model(gate_free_only=True, push_free_only=True)
    lo, hi = cfg0.embed_n_ids, cfg0.m_write
    S = (hi - lo) // 2
    cfg, model = _model(gate_free_only=True, push_free_only=True,
                        free_home=S, free_home_push=True)
    sets = [init.home_ids(cfg, l) for l in range(cfg.L)]
    for h in sets:
        assert h.numel() == S and bool((h >= lo).all() and (h < hi).all())
        assert torch.equal(h, h.sort().values) and h.unique().numel() == S
    assert torch.equal(sets[0], init.home_ids(cfg, 0))
    assert not torch.equal(sets[0], sets[1])
    nh, C, D = cfg.sm_nh_eff, cfg.push_c, cfg.mlp_delta
    ref = _model(gate_free_only=True, push_free_only=True)[1]
    for l, (b, br) in enumerate(zip(model.blocks, ref.blocks)):
        home = sets[l]
        inh = lambda t: bool(torch.isin(t.long(), home).all())
        assert inh(b.adj[:, 1:]) and inh(b.adj_track[:, 1:])
        assert torch.equal(b.adj[:, 0], br.adj[:, 0])
        assert torch.equal(b.adj_track[:, :D], b.adj)
        assert inh(b.push_b) and inh(b.push_track[:nh, C:])
        for t in (b.adj, b.push_b):        # live tables: distinct per row
            srt = t.long().sort(1).values
            assert not bool((srt[:, 1:] == srt[:, :-1]).any())
        assert torch.equal(b.push_track[:nh, :C], b.push_b)
    # gate only: push targets stay unrestricted free ids
    cfg2, m2 = _model(gate_free_only=True, push_free_only=True, free_home=S)
    assert not bool(torch.isin(m2.blocks[0].push_b.long(),
                               init.home_ids(cfg2, 0)).all())
    with pytest.raises(ValueError):
        _model(free_home=S)                          # needs gate_free_only
    with pytest.raises(ValueError):
        _model(gate_free_only=True, free_home=S, free_home_push=True)


def test_gate_on_edge_adam():
    """--gate-opt edge: EdgeAdam steps the gate on its gradient (the gate's
    own Adam then sees no gradient and leaves gadj_m / gadj_v alone); a
    rewiring sweep that swaps slots zeroes exactly the swapped slots'
    EdgeAdam momentum and keeps every other slot's."""
    from train.optim import EdgeAdam
    cfg, model = _model()
    eg = EdgeAdam([(b.gadj, b.adj, cfg.m) for b in model.blocks], 5e-3, 1,
                  100)
    model._edge_gate_opt = eg
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    model(tok, torch.roll(tok, -1, 1))["loss"].backward()
    g0 = [b.gadj.detach().clone() for b in model.blocks]
    assert all(b.gadj.grad is not None for b in model.blocks)
    eg.step(1)
    assert any(not torch.equal(b.gadj.detach(), g) for b, g in
               zip(model.blocks, g0))
    assert all(b.gadj.grad is None for b in model.blocks)
    for b in model.blocks:                     # every slot carries momentum
        b.gadj_m.zero_(); b.gadj_v.zero_()
    for k in range(len(eg.mom)):
        eg.mom[k].fill_(1.0)
    D = cfg.mlp_delta
    with torch.no_grad():
        for b in model.blocks:                 # strong shadows -> swaps
            b.age_track.fill_(5.0)
            b.ev_track.zero_(); b.ev2_track.fill_(1e-4)
            b.ev_track[:, D:] = 1.0
    adj0 = [b.adj.clone() for b in model.blocks]
    model._total_steps = 1000
    for step in range(cfg.refresh_every):
        model._gate_rewire_step(step)
    n_sw = 0
    for b, a0, mom in zip(model.blocks, adj0, eg.mom):
        sw = b.adj != a0
        n_sw += int(sw.sum())
        assert bool((mom[sw] == 0).all())
        assert bool((mom[~sw] == 1.0).all())
        assert float(b.gadj_m.abs().sum()) == 0.0   # own Adam untouched
        assert torch.equal(b.adj_track[:, :D], b.adj)
    assert n_sw > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_edge_adam_all_short_tables_step_rows():
    """EdgeAdam whose every table is short (W_Q under head attention, the
    push table under --push-tiers): step_rows with a row list and its short
    cut steps exactly the short rows on the fused path (no empty group), as
    the torch path does."""
    import os
    from train.optim import EdgeAdam

    def run(ref):
        if ref:
            os.environ["SEAM_EDGE_ADAM_REF"] = "1"
        else:
            os.environ.pop("SEAM_EDGE_ADAM_REF", None)
        g = torch.Generator().manual_seed(0)
        ns, D, nt = 64, 4, 50
        tabs = []
        for _ in range(2):
            p = torch.randn(ns, D, generator=g).cuda()
            a = torch.randint(0, nt, (ns, D), generator=g,
                              dtype=torch.int32).cuda()
            tabs.append((p, a, nt))
        opt = EdgeAdam(tabs, 1e-2, 1, 100, short_rows=ns)
        for p, _, _ in tabs:
            p.grad = torch.randn(p.shape, generator=g).cuda()
        opt.step(1)
        for p, _, _ in tabs:
            p.grad = torch.randn(p.shape, generator=g).cuda()
        before = [p.clone() for p, _, _ in tabs]
        rows = torch.tensor([3, 10, 70, 90], device="cuda")   # 2 beyond ns
        rows_s = rows[rows < ns]
        assert opt.step_rows(rows, 2, rows_short=rows_s)
        return before, [p.clone() for p, _, _ in tabs]

    b0, a0 = run(False)
    b1, a1 = run(True)
    os.environ.pop("SEAM_EDGE_ADAM_REF", None)
    for b, a, ar in zip(b0, a0, a1):
        ch = (a != b).any(1)
        assert ch[3] and ch[10] and int(ch.sum()) == 2
        assert torch.allclose(a, ar, atol=1e-6)


def test_free_home_auto_size():
    """--free-home -1: each layer's home set holds free ids // L."""
    from seam import init
    cfg, _ = _model(gate_free_only=True, push_free_only=True, free_home=-1,
                    free_home_push=True)
    F = cfg.m_write - cfg.embed_n_ids
    assert init.home_ids(cfg, 0).numel() == F // cfg.L
