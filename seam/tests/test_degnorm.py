"""Degree normalisation of the drive table's rewiring:
--rw-sal-floor (swap_test.decide sal_floor) and --rw-deg-race
(sm_rewire.race_weights, packs, accumulate_pair). Pinned:

  1. the floor (CPU): an edge with no evidence (F = 0) is no longer the
     row's weakest; sal_floor = 0 is the test without it, bit for bit;
  2. the weights: 1 everywhere on a flat profile, < 1 on hubs;
  3. packs: an 8th a1 entry only with the race on and rw_deg_race > 0;
  4. (GPU) accumulate_pair with the weights: the evidence is the plain
     path's, unit weights give a bit-identical reservoir, others change it.
"""

import types

import pytest
import torch

from seam import sm_rewire
from seam import swap_test as stt

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")


def _rows(n=3, D=4, C=8):
    ev = torch.zeros(n, C)
    ev2 = torch.zeros(n, C)
    age = torch.full((n, C), 5.0)
    w = torch.full((n, D), 0.5)
    wb = torch.full((n, C - D), 0.3)
    ev2[:, 1:D] = 1.0               # slot 0: target never kept, F = 0
    w[:, 2] = 0.3                   # slot 2: the weakest edge with evidence
    ev[:, 5], ev2[:, 5] = 4.0, 1.0  # a significant shadow
    return ev, ev2, age, w, wb


def _decide(ev, ev2, age, w, wb, **kw):
    return stt.decide(ev, ev2, age, w, wb, D=w.shape[1], world=1, scale=1.0,
                      t0=2.0, trial=2.0, **kw)


def test_floor_protects_evidence_less_edge():
    ev, ev2, age, w, wb = _rows()
    do, drop, grow, _ = _decide(ev, ev2, age, w, wb)
    assert bool(do.all()) and bool((drop == 0).all())
    st = {}
    do1, drop1, grow1, _ = _decide(ev, ev2, age, w, wb, sal_floor=1.0,
                                   stats=st)
    # floored F of slot 0 = mean live F = 0.75: 0.5 * 0.25 * 0.75 > 0.5 *
    # 0.09 * 1, so slot 2 goes
    assert bool(do1.all()) and bool((drop1 == 2).all())
    assert int(st["floored"]) == 3 * 1 + 0   # slot 0 of each row (F 0 <
    # 0.75); slots 1-3 have F = 1 >= 0.75
    a = _decide(ev, ev2, age, w, wb)
    b = _decide(ev, ev2, age, w, wb, sal_floor=0.0)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_race_weights():
    flat = torch.full((2, 10), 7, dtype=torch.int64)
    assert torch.equal(sm_rewire.race_weights(flat, 0.5),
                       torch.ones(2, 10))
    cnt = torch.tensor([[99, 0, 0, 1, 0, 0, 0, 0, 0, 0]])
    w = sm_rewire.race_weights(cnt, 0.5)
    assert abs(float(w[0, 0]) - (11.0 / 100.0) ** 0.5) < 1e-6
    assert abs(float(w[0, 1]) - 11.0 ** 0.5) < 1e-5
    assert float(w[0, 0]) < 1.0 < float(w[0, 3])


def _blk(nh=64, m=16, D=4):
    g = torch.Generator().manual_seed(0)
    return types.SimpleNamespace(
        a1_track=1, a1_ev=2, a1_ev2=3, a1_res=4, a2_track=5, a2_ev=6,
        a2_ev2=7, a2_res=8,
        a1s=torch.randint(0, nh, (m, D), generator=g, dtype=torch.int32))


def _cfg(a, every=1):
    return types.SimpleNamespace(
        sm_race_every=every, sm_delta=4, sm_d2_eff=4, refresh_every=32,
        sm_lookup="bitmap", rw_deg_race=a, sm_nh_eff=64)


def test_packs_carry_the_weights():
    from seam import rw_race as rr
    blk = _blk()
    rr.set_micro(0)
    assert len(sm_rewire.packs(blk, _cfg(0.0), 3, 0)["a1"]) == 7
    pk = sm_rewire.packs(blk, _cfg(0.5), 3, 0)
    assert len(pk["a1"]) == 8 and len(pk["a2"]) == 7
    from seam import rw_price
    want = sm_rewire.race_weights(rw_price.indegree([blk.a1s], 64)[0], 0.5)
    assert torch.equal(pk["a1"][7], want)
    rr.set_micro(1)                  # race off on this micro-batch
    assert len(sm_rewire.packs(blk, _cfg(0.5, every=4), 3, 0)["a1"]) == 7
    rr.set_micro(0)


@gpu
def test_accumulate_pair_weighted_race():
    from seam.kernels import sm_track_cuda
    if not sm_track_cuda.available():
        pytest.skip("sm_track ext")
    torch.manual_seed(3)
    dev = "cuda"
    N, R, T, m, nh, C, D, P = 512, 6, 24, 256, 4096, 16, 4, 8
    rows = torch.randint(0, m, (N, R), device=dev, dtype=torch.int32)
    rval = torch.randn(N, R, device=dev)
    tgt = torch.sort(torch.randint(0, nh, (N, T), device=dev,
                                   dtype=torch.int32), 1).values
    tgt[:, -3:] = nh + 5                 # sentinels
    tval = torch.randn(N, T, device=dev)
    trk = torch.randint(0, nh, (m, C), device=dev, dtype=torch.int32)
    race = [1, 12345, 678, 9, 32, 1]

    def run(w):
        z = lambda: torch.zeros(m, C, device=dev)
        ea, e2a, eb, e2b = z(), z(), z(), z()
        ra = torch.zeros(m, P, dtype=torch.int64, device=dev)
        rb = torch.zeros_like(ra)
        pa = (trk, ea, e2a, ra, D, race, 1) + (() if w is None else (w,))
        pb = (trk, eb, e2b, rb, D, race, 1)
        sm_rewire.accumulate_pair(pa, rows, rval, tval, pb, rows, rval,
                                  tval, tgt, nh)
        return ea, e2a, ra, eb, rb

    base = run(None)
    one = run(torch.ones(nh, device=dev))
    w = torch.rand(nh, device=dev) * 4
    wt = run(w)
    close = lambda a, b: float((a - b).abs().max()) <= 2e-6 * float(
        b.abs().max())
    for r in (one, wt):
        assert close(r[0], base[0]) and close(r[1], base[1])
        assert close(r[3], base[3]) and torch.equal(r[4], base[4])
    assert int((base[2] != 0).sum()) > 0
    assert torch.equal(one[2], base[2])
    assert not torch.equal(wt[2], base[2])


def test_refresh_runs_with_degnorm():
    """The degree-normalisation flags through a CPU refresh: the floor's counter and
    the race weight readout appear, the weights are cleared for the next
    backward, the live region keeps mirroring a1s."""
    from seam.model import SeamModel
    from tests.test_sm_rewire import _tiny, _Opt
    cfg = _tiny(rw_sal_floor=1.0, rw_deg_race=0.5, rw_price_kind="util",
                rw_price_beta=0.5, rw_price_sig=False, rw_price_tables="a1")
    model = SeamModel(cfg)
    for b in model.blocks:
        b.a1_ev2.uniform_(0, 1)
        b.a1_ev.normal_()
        b._a1_racew = torch.ones(1)
    st = {}
    sm_rewire.refresh(model, 5, edge_opt=_Opt(model), stats=st)
    assert "floored" in st["a1"] and "racew_top" in st["a1"]
    assert "floored" not in st["a2"]
    for b in model.blocks:
        assert b._a1_racew is None
        assert torch.equal(b.a1_track[:, :cfg.sm_delta], b.a1s)
