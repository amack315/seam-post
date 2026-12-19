"""cfg.sm_read_core_rows (seam/sm_read.py): the read table a2 / g2 and
everything that shadows its rows keep only the rows an MLP output can be
(core ids under head attention). A memory change: every test here is
bitwise against the untrimmed model.

  * construction: the kept rows are the untrimmed model's, the ghost is
    its inert rows' sums, the parameter count is the analytic one;
  * an m-row state dict (every checkpoint written before the switch)
    loads into the trimmed model and gives the same outputs; a trimmed
    one loads back into an untrimmed model;
  * the a1 / a2 refresh (sm_rewire.refresh) over several phases: the same
    swaps, wiring, weights, buffers, momentum zeroing and counters;
  * EdgeAdam: the full step and the tier micro-steps of a trimmed table
    set, and its m-row state loading by slicing;
  * GPU: the fused site's forward and gradients.
"""

import importlib.util
import sys
import os

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_gate_residual import _head_cfg, _trained_like  # noqa: E402

from seam.model import SeamModel  # noqa: E402
from seam import sm_read  # noqa: E402

CUDA = torch.cuda.is_available()
TRITON = importlib.util.find_spec("triton") is not None


def _pair(**kw):
    a = SeamModel(_head_cfg(**kw))
    b = SeamModel(_head_cfg(sm_read_core_rows=True, **kw))
    return a, b


def _perturb_core(model, seed=1):
    """Trained-like core rows of the read table (init is the easy case)."""
    g = torch.Generator().manual_seed(seed)
    mc = model.cfg.m_core
    with torch.no_grad():
        for b in model.blocks:
            b.g2s[:mc] += torch.randn(b.g2s[:mc].shape, generator=g) * 0.5
            b.a2s[:mc] = torch.randint(0, model.cfg.sm_nh_eff,
                                       b.a2s[:mc].shape, generator=g,
                                       dtype=b.a2s.dtype)


def test_construction():
    a, b = _pair(rewire=True)
    mc, m = a.cfg.m_core, a.cfg.m
    assert b.cfg.sm_read_rows == mc and a.cfg.sm_read_rows == m
    sa, sb = a.state_dict(), b.state_dict()
    for k, v in sb.items():
        if k.endswith(sm_read.GHOST_KEYS):
            continue
        u = sa[k]
        if u.shape != v.shape:
            assert k.split(".")[-1] in sm_read.ROW_KEYS, k
            assert u.shape[0] == m and v.shape[0] == mc
            u = u[:mc]
        assert torch.equal(u, v), k
    for i, blk in enumerate(a.blocks):
        s, c, n = sm_read.ghost_of(blk.a2s[mc:], blk.g2s[mc:],
                                   a.cfg.sm_nh_eff)
        assert torch.equal(b.blocks[i].a2_ghost_s, s)
        assert torch.equal(b.blocks[i].a2_ghost_c, c)
        assert torch.equal(b.blocks[i].a2_ghost_n, n)
    na = sum(p.numel() for p in a.parameters())
    nb = sum(p.numel() for p in b.parameters())
    assert na - nb == a.cfg.L * (m - mc) * a.cfg.sm_d2_eff
    # without head attention every id can be an output: nothing to trim
    from conftest import tiny_cfg
    c = tiny_cfg(mlp="gated_sparse", sm_read_core_rows=True)
    assert c.sm_read_rows == c.m


def test_old_state_dict_loads():
    """An m-row state dict into the trimmed model (strict), the same loss
    bit for bit; and the trimmed state back into an untrimmed model."""
    a, b = _pair(rewire=True)
    _trained_like(a)
    _perturb_core(a)
    b.load_state_dict(a.state_dict(), strict=True)
    tok = torch.randint(0, 300, (2, 64),
                        generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        la = a(tok, torch.roll(tok, -1, 1))["loss"]
        lb = b(tok, torch.roll(tok, -1, 1))["loss"]
        ga = a(tok)["logits"]
        gb = b(tok)["logits"]
    assert torch.equal(la, lb) and torch.equal(ga, gb)
    mc = a.cfg.m_core
    for i, blk in enumerate(a.blocks):
        assert torch.equal(b.blocks[i].g2s, blk.g2s[:mc])
        s, c, n = sm_read.ghost_of(blk.a2s[mc:], blk.g2s[mc:],
                                   a.cfg.sm_nh_eff)
        assert torch.equal(b.blocks[i].a2_ghost_s, s)
    a2 = SeamModel(a.cfg)
    a2.load_state_dict(b.state_dict(), strict=True)
    sa, s2 = a.state_dict(), a2.state_dict()
    for k in sa:
        assert torch.equal(sa[k], s2[k]), k


def test_mean_abs_ghost():
    """The install-weight cap's per-neuron mean over the trimmed table
    plus the ghost is the full table's, bit for bit."""
    from seam.swap_test import mean_abs_by_target
    a, b = _pair(rewire=True)
    _perturb_core(a)
    b.load_state_dict(a.state_dict(), strict=True)
    nh = a.cfg.sm_nh_eff
    for ba, bb in zip(a.blocks, b.blocks):
        full = mean_abs_by_target(ba.a2s, ba.g2s.data, nh)
        cut = mean_abs_by_target(bb.a2s, bb.g2s.data, nh, 0,
                                 sm_read.ghost(bb))
        bare = mean_abs_by_target(bb.a2s, bb.g2s.data, nh)
        assert torch.equal(full, cut)
        assert not torch.equal(full, bare)     # the ghost is not idle


def _seed_evidence(a, b, seed=5):
    """The same random evidence, ages, reservoirs and weights on the rows
    both models hold."""
    cfg = a.cfg
    mc, nh = cfg.m_core, cfg.sm_nh_eff
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for ba, bb in zip(a.blocks, b.blocks):
            for half in ("a1", "a2"):
                n = mc if half == "a2" else cfg.m
                C, P = cfg.sm_track, cfg.sm_res_p
                ev = torch.randn(n, C, generator=g)
                ev2 = ev * ev * torch.rand(n, C, generator=g) * 0.2 + 1e-3
                age = torch.rand(n, C, generator=g) * 10
                ids = torch.randint(0, nh, (n, P), generator=g)
                mag = torch.rand(n, P, generator=g).view(torch.int32).long()
                res = (mag << 31) | ids
                res[torch.rand(n, P, generator=g) < 0.3] = 0
                wn = "g1s" if half == "a1" else "g2s"
                w = torch.randn(n, getattr(ba, wn).shape[1], generator=g)
                for blk in (ba, bb):
                    d = blk.a1s.device
                    getattr(blk, half + "_ev")[:n] = ev.to(d)
                    getattr(blk, half + "_ev2")[:n] = ev2.to(d)
                    getattr(blk, half + "_age")[:n] = age.half().to(d)
                    getattr(blk, half + "_res")[:n] = res.to(d)
                    getattr(blk, wn).data[:n] += w.to(d) * 0.1


def _tsum(tgt, g2, nt):
    """The per-target g^2 sum in fp64 (the fp32 atomic scatter's order
    differs between calls on CUDA: tests/test_edge_adam.py)."""
    return torch.zeros(nt, dtype=torch.float64, device=g2.device) \
        .index_add_(0, tgt, g2.reshape(-1).double()).float()


def _edge_opt(model):
    from train.optim import EdgeAdam
    nh = model.cfg.sm_nh_eff
    r = model.cfg.sm_read_rows
    o = EdgeAdam([(t, adj, nh) for blk in model.blocks
                  for t, adj in ((blk.g1s, blk.a1s), (blk.g2s, blk.a2s))],
                 1e-3, 1, 10, upd_clip=5.0,
                 short_rows=r if r < model.cfg.m else None)
    o._target_sum = _tsum
    return o


@pytest.mark.skipif(not TRITON, reason="the refresh imports Triton modules")
@pytest.mark.parametrize("dev", ["cpu"] + (["cuda"] if CUDA else []))
def test_refresh_equivalence(dev):
    """Two phases of the a1 / a2 refresh, every row due once per phase:
    the same swaps, wiring, weights, buffers, zeroed momentum and logged
    counters as the untrimmed model (on CUDA: the rows_io kernels)."""
    from seam import sm_rewire
    a, b = _pair(rewire=True, rw_stats_every=1)
    a, b = a.to(dev), b.to(dev)
    _seed_evidence(a, b)
    oa, ob = _edge_opt(a), _edge_opt(b)
    for o in (oa, ob):
        for k, mm in enumerate(o.mom):
            mm.copy_(torch.randn(mm.shape,
                                 generator=torch.Generator().manual_seed(k))
                     .to(dev))
    for mdl in (a, b):
        mdl._total_steps = 1000
    swaps = 0
    for step in range(2 * a.cfg.refresh_every):
        sa, sb = {}, {}
        na = sm_rewire.refresh(a, step, edge_opt=oa, stats=sa)
        nb = sm_rewire.refresh(b, step, edge_opt=ob, stats=sb)
        assert na == nb, step
        swaps += na
        fa = {h: {k: float(v) for k, v in d.items()} for h, d in sa.items()}
        fb = {h: {k: float(v) for k, v in d.items()} for h, d in sb.items()}
        assert fa == fb, step
    assert swaps > 0
    for ba, bb in zip(a.blocks, b.blocks):
        for half in ("a1", "a2"):
            for nm in ("s", "_track", "_ev", "_ev2", "_res", "_age",
                       "_grace"):
                x, y = getattr(ba, half + nm), getattr(bb, half + nm)
                assert torch.equal(x[:y.shape[0]], y), half + nm
        assert torch.equal(ba.g1s, bb.g1s)
        assert torch.equal(ba.g2s[:bb.g2s.shape[0]], bb.g2s)
    for x, y in zip(oa.mom, ob.mom):
        assert torch.equal(x[:y.shape[0]], y)


def _grads(model, seed, dev):
    """Gradient-like tensors: every row of g1s, the core rows of g2s (the
    rest zero in the untrimmed model, as in training)."""
    g = torch.Generator().manual_seed(seed)
    mc = model.cfg.m_core
    out = []
    for blk in model.blocks:
        for p in (blk.g1s, blk.g2s):
            x = torch.randn(p.shape, generator=g)
            x[torch.rand(p.shape[0], generator=g) < 0.3] = 0
            if p.shape[0] > mc and p is blk.g2s:
                x[mc:] = 0
            out.append(x.to(dev))
    return out


def _edge_adam_case(dev):
    a, b = _pair(rewire=False)
    if dev != "cpu":
        a, b = a.to(dev), b.to(dev)
    oa, ob = _edge_opt(a), _edge_opt(b)
    mc = a.cfg.m_core

    def give(o, gs):
        for (p, _, _), x in zip(o.tables, gs):
            p.grad = x[:p.shape[0]].clone()

    for st in range(3):
        gs = _grads(a, st, dev)
        give(oa, gs)
        give(ob, gs)
        oa.step(st)
        ob.step(st)
        # a tier micro-step on a row list across both id ranges
        gs = _grads(a, 100 + st, dev)
        give(oa, gs)
        give(ob, gs)
        rows = torch.randperm(a.cfg.m, generator=torch.Generator()
                              .manual_seed(st))[:500].sort().values.to(dev)
        assert oa.step_rows(rows, st) == ob.step_rows(rows, st)
        for (p, _, _), (q, _, _) in zip(oa.tables, ob.tables):
            assert torch.equal(p.grad[:q.shape[0]], q.grad)
        # and the tail form (g_override slices over each table's rows)
        rs = rows[rows < mc]
        ov_a = [x.index_select(0, rows) for x in _grads(a, 200 + st, dev)]
        ov_b = [x if p.shape[0] == a.cfg.m else
                x[(rows < mc).nonzero().squeeze(1)]
                for x, (p, _, _) in zip(ov_a, ob.tables)]
        assert oa.step_rows(rows, st, g_override=ov_a) \
            == ob.step_rows(rows, st, g_override=ov_b, rows_short=rs)
    for (p, _, _), (q, _, _) in zip(oa.tables, ob.tables):
        assert torch.equal(p.data[:q.shape[0]], q.data)
    for name in ("mom", "R", "n_src", "C", "n_tgt", "G"):
        for x, y in zip(getattr(oa, name), getattr(ob, name)):
            assert torch.equal(x[:y.shape[0]] if x.dim() else x, y), name
    # the m-row optimizer state loads into the trimmed tables by slicing
    oc = _edge_opt(b)
    oc.load_state_dict(oa.state_dict())
    for name in ("mom", "R", "n_src", "C", "n_tgt", "G"):
        for x, y in zip(getattr(ob, name), getattr(oc, name)):
            assert torch.equal(x, y), name


def test_edge_adam_cpu():
    _edge_adam_case("cpu")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_edge_adam_cuda():
    _edge_adam_case("cuda")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_site_cuda():
    """The cuda backend, forward and backward, from an m-row state dict.
    The model's backward is not bitwise repeatable on CUDA (fp32 atomics,
    e.g. the embedding's and the attention's gradient scatters), so the
    untrimmed model runs twice and every gradient of the trimmed model
    must differ from the first run's by no more than the two untrimmed
    runs differ (x 4, + 1e-4 of its scale). The MLP site alone is
    bitwise in the forward (bench: the step-26,000 checkpoint, 48 sites)
    and its backward is not repeatable either (its fp32 atomics)."""
    a, b = _pair(rewire=True, backend="cuda")
    _trained_like(a)
    _perturb_core(a)
    b.load_state_dict(a.state_dict(), strict=True)
    a2 = SeamModel(a.cfg)
    a2.load_state_dict(a.state_dict(), strict=True)
    a, a2, b = a.cuda(), a2.cuda(), b.cuda()
    tok = torch.randint(0, 300, (2, 64),
                        generator=torch.Generator().manual_seed(3)).cuda()
    ls = []
    for mdl in (a, a2, b):
        lo = mdl(tok, torch.roll(tok, -1, 1))["loss"]
        lo.backward()
        ls.append(lo.detach())
    assert torch.equal(ls[0], ls[2]) or \
        (ls[0] - ls[2]).abs() <= 4 * (ls[0] - ls[1]).abs()
    pa, p2 = dict(a.named_parameters()), dict(a2.named_parameters())
    worst = []
    for n, q in b.named_parameters():
        p, r = pa[n], p2[n]
        if p.grad is None:
            assert q.grad is None, n
            continue
        g, g2 = p.grad, r.grad
        if p.shape != q.shape:
            assert not g[q.shape[0]:].any(), n
            g, g2 = g[:q.shape[0]], g2[:q.shape[0]]
        d_rerun = float((g - g2).abs().max())
        d_trim = float((g - q.grad).abs().max())
        scale = float(g.abs().max())
        # (+ 1e-4 of the gradient's scale: two runs of the untrimmed
        # model can land close, or equal, by chance)
        assert d_trim <= 4 * d_rerun + 1e-4 * scale, \
            (n, d_trim, d_rerun, scale)
        worst.append((d_trim / max(scale, 1e-30), n))
    print("largest trimmed-vs-untrimmed gradient difference / scale:",
          max(worst))
