"""The swap test's gradient units (seam/swap_test.py), on the fused CUDA
backward: after one backward from zero evidence, every table's LIVE-slot
evidence must be its edge weights' own gradient (times the per-table
factor 1 / k the test undoes), or the test's install weight |G| / F and its
saliency w^2 F / 2 are in the wrong units.

    gate:       ev_track[:, s]  == d loss / d gadj[:, s]   (s >= 1; the
                identity slot's gradient uses the unit diagonal)
    a1s / a2s:  a1_ev[:, :D]    == d loss / d g1s,   a2_ev[:, :D2] == g2s
    K/Q:        qk_ev[:, :D]    == sqrt(pool) d loss / d g_k (untied key
                stack), qk_ev_q == sqrt(pool) d loss / d g_q
"""

import math

import pytest
import torch

from seam.model import SeamModel
from tests.conftest import tiny_cfg

CUDA = torch.cuda.is_available()
cuda = pytest.mark.skipif(not CUDA, reason="needs CUDA")
SHAPE = dict(K=128, pool=32, mlp_delta=8, gate_track=16, sm_track=8,
             qk_track=8)


def _close(ev, grad, factor=1.0, tol=1e-4):
    ev, grad = ev.float(), grad.float() * factor
    sc = float(grad.abs().max())
    assert sc > 0, "no gradient reached the table"
    err = float((ev - grad).abs().max())
    assert err <= tol * sc, (err, sc)


@cuda
def test_live_evidence_is_the_edge_gradient():
    cfg = tiny_cfg(L=2, dtype="fp32", backend="cuda", qk_rewire=True,
                   qk_tied=False, **SHAPE)
    torch.manual_seed(0)
    model = SeamModel(cfg).cuda()
    with torch.no_grad():
        for b in model.blocks:
            for nm in ("ev_track", "ev2_track", "a1_ev", "a2_ev", "qk_ev",
                       "qk_ev_q"):
                getattr(b, nm).zero_()
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    model(tok, torch.roll(tok, -1, 1), step=0)["loss"].backward()
    D, Dg, Dq = cfg.sm_delta, cfg.mlp_delta, cfg.qk_delta
    D2 = cfg.sm_d2_eff
    n_qk = 0
    for li, b in enumerate(model.blocks):
        _close(b.ev_track[:, 1:Dg], b.gadj.grad[:, 1:])
        _close(b.a1_ev[:, :D], b.g1s.grad)
        _close(b.a2_ev[:, :D2], b.g2s.grad)
        # K/Q evidence rides the FUSED selection backward only (pool x
        # qk_delta a power of two in [128, 4096]; attention._qk_selection):
        # this config's layer 0 (pool = the 2-wide embedding) falls back
        pool = cfg.layer_attn_cfg(li).pool
        if pool * Dq not in (128, 256, 512, 1024, 2048, 4096):
            continue
        sp = math.sqrt(pool)
        _close(b.qk_ev[:, :Dq], b.g_k.grad, factor=sp)
        _close(b.qk_ev_q[:, :Dq], b.g_q.grad, factor=sp)
        n_qk += 1
    assert n_qk >= 1


@cuda
def test_full_refresh_cycle_keeps_invariants():
    """Gate, K/Q and a1s / a2s refreshes on the CUDA path over a few steps:
    the live mirrors hold, shadows stay sorted, swaps happen."""
    cfg = tiny_cfg(L=2, dtype="fp32", backend="cuda", qk_rewire=True,
                   qk_tied=False, refresh_every=2, qk_rewire_every=2,
                   qk_refresh_batch=1, rw_trial=0.0, **SHAPE)
    torch.manual_seed(0)
    model = SeamModel(cfg).cuda()
    model._total_steps = 1000
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    swaps = {"gate": 0, "qk": 0, "sm": 0}
    for st in range(8):
        out = model(tok, torch.roll(tok, -1, 1), step=st)
        out["loss"].backward()
        rw = model.rewire_step(st)
        qrw = model.qk_rewire_step(st)
        swaps["gate"] += rw.get("gate_swapped", 0)
        swaps["sm"] += rw.get("sm_swapped", 0)
        swaps["qk"] += qrw.get("qk_swapped", 0)
        model.zero_grad(set_to_none=True)
    Dg, Dq = cfg.mlp_delta, cfg.qk_delta
    for b in model.blocks:
        assert torch.equal(b.adj_track[:, :Dg], b.adj)
        assert torch.equal(b.qk_adj_track[:, :Dq], b.adj_qk)
        assert torch.equal(b.qk_adj_track_q[:, :Dq], b.adj_qk_q)
        assert torch.equal(b.a1_track[:, :cfg.sm_delta], b.a1s)
        for tr, d in ((b.adj_track, Dg), (b.qk_adj_track, Dq),
                      (b.a1_track, cfg.sm_delta)):
            sh = tr[:, d:]
            assert bool((sh[:, 1:] >= sh[:, :-1]).all())
        assert (b.adj[:, 0].long() == torch.arange(cfg.m,
                                                   device="cuda")).all()
    assert all(v > 0 for v in swaps.values()), swaps
