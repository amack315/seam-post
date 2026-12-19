"""The drive table's in-degree cap (cfg.sm_indeg_cap; seam/sm_rewire.py
refresh). CPU, torch paths only. Pinned:

  1. cap 0 never builds a veto or touches the reservoir, and a cap that
     no neuron reaches gives bitwise the buffers of cap 0 (so the capped
     path with nothing capped is the uncapped refresh);
  2. on a toy table where every due row holds a significant shadow on one
     neuron (a hub forms without the cap), a neuron at or over the cap
     before a refresh never gains an edge in it, the overshoot is at most
     one refresh's admissions, and edges out of it are still dropped;
  3. nominees into a capped neuron are not admitted to the tracked set;
  4. the readout: indeg_top1pct / indeg_max_x, cap on or off.

admit_nominees imports unpack_reservoir from a module that imports triton;
where triton is missing the tests put a stand-in with that one function
(the same five lines) in its place.
"""

import importlib.util
import sys
import types

import pytest
import torch

from seam import sm_rewire
from seam import swap_test as stt
from seam.config import SeamConfig
from seam.model import SeamModel, _rw_stats

M, NH, D, C, R, L = 512, 64, 4, 8, 32, 2
MEAN = M * D / NH                                        # 32 edges / neuron
HUB = 7


@pytest.fixture(autouse=True)
def _reservoir_unpack(monkeypatch):
    if importlib.util.find_spec("triton") is not None:
        return
    stub = types.ModuleType("seam.kernels.nominate")

    def unpack_reservoir(res):
        ids = (res & ((1 << 30) - 1)).to(torch.int32)
        mag = ((res >> 31) & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
        sign = torch.where((res >> 30) & 1 == 1, -1.0, 1.0)
        ids = torch.where(res > 0, ids, torch.full_like(ids, -1))
        return ids, mag * sign
    stub.unpack_reservoir = unpack_reservoir
    monkeypatch.setitem(sys.modules, "seam.kernels.nominate",
                        stub)


def _model(**kw):
    base = dict(m=M, K=8, L=L, T=16, d=32, pool=8, nu=2, mlp_delta=4,
                mlp="gated_sparse", sm_delta=D, sm_d2=D, sm_nh=NH,
                gate_track=8, gate_props=4, vocab_size=64,
                vocab_size_padded=64, embed_win=1, qk_delta=4, qk_k=4,
                C_chunk=16, kv_evict_every=16, sm_track=C, sm_res_p=4,
                rw_worthless_t=1.0, rw_grace_steps=32, refresh_every=R,
                gate_admit_every=1)
    base.update(kw)
    torch.manual_seed(0)
    return SeamModel(SeamConfig(**base))


def _pack(key, j):
    import struct
    return (struct.unpack("<I", struct.pack("<f", key))[0] << 31) | j


def _due(step):
    ids = torch.arange(M)
    return ids[(ids * 2654435761) % R == step % R]


def _indeg(model):
    return sm_rewire.a1_indegree(list(model.blocks), NH)


def _state(model):
    return {f"{li}.{n}": t.clone() for li, b in enumerate(model.blocks)
            for n, t in b.state_dict().items()}


def _drive_random(model, steps, stats_every=8):
    """Random evidence and nominees on both tables, then the refresh."""
    g = torch.Generator().manual_seed(5)
    for b in model.blocks:
        b.a1_age.fill_(5.0); b.a2_age.fill_(5.0)        # out of trial
    n = 0
    with torch.no_grad():
        for step in range(steps):
            for b in model.blocks:
                for half in ("a1", "a2"):
                    ev = getattr(b, half + "_ev")
                    ev2 = getattr(b, half + "_ev2")
                    res = getattr(b, half + "_res")
                    ev += torch.randn(ev.shape, generator=g) * 2
                    ev2 += torch.rand(ev2.shape, generator=g)
                    ids = torch.randint(0, NH, res.shape, generator=g)
                    key = torch.rand(res.shape, generator=g).add(0.1) \
                        .view(torch.int32).long()
                    res.copy_(torch.maximum(res, (key << 31) | ids))
            st = {} if step % stats_every == 0 else None
            n += sm_rewire.refresh(model, step, stats=st)
    return n


def test_cap_zero_is_the_uncapped_refresh(monkeypatch):
    seen = []
    real = stt.decide

    def spy(*a, **kw):
        seen.append(kw.get("veto"))
        return real(*a, **kw)
    monkeypatch.setattr(stt, "decide", spy)
    off = _model()
    assert off.cfg.sm_indeg_cap == 0.0                   # the default
    n_off = _drive_random(off, 100)
    assert n_off > 1000                                  # the test swaps
    assert seen and all(v is None for v in seen)         # no veto built
    # a cap no neuron reaches: the capped path, nothing capped
    seen.clear()
    big = _model(sm_indeg_cap=1e6)
    n_big = _drive_random(big, 100)
    assert any(v is not None for v in seen)
    assert not any(bool(v.any()) for v in seen if v is not None)
    assert n_big == n_off
    a, b = _state(off), _state(big)
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def _plant_hub(model, step):
    """Every due row of every layer gets a significant shadow on HUB (in
    its first shadow slot, unless it already tracks HUB) and one weak live
    edge out of its trial: without a cap each such row swaps HUB in."""
    rows = _due(step)
    with torch.no_grad():
        for b in model.blocks:
            tr = b.a1_track[rows]
            has = (tr == HUB).any(1)
            r = rows[~has]
            b.a1_track[r, D] = HUB
            b.a1_ev[r] = 0.0
            b.a1_ev2[r] = 0.0
            b.a1_ev[r, D] = 4.0
            b.a1_ev2[r, D] = 1.0                         # G^2 / F = 16
            b.a1_ev2[r, :D] = 1.0
            b.a1_age[r] = 5.0
            b.g1s[r] = torch.tensor([0.5, 0.3, 0.2, 0.4])
            # the weak slot: never the one that holds HUB already
            b.g1s[r, 0] = 1e-3


@pytest.mark.parametrize("cap", [0.0, 2.0])
def test_cap_stops_a_hub(cap):
    model = _model(sm_indeg_cap=cap, rw_worthless_t=0.0)
    limit = cap * MEAN                                   # 64 edges
    per_refresh = M // R                                 # 16 due rows
    grew_capped = 0
    for step in range(2 * R):
        _plant_hub(model, step)
        before = _indeg(model)
        n = sm_rewire.refresh(model, step)
        after = _indeg(model)
        if cap:
            closed = before >= limit
            grew_capped += int((after > before)[closed].sum())
            # a neuron under the cap passes it by at most one refresh
            assert int(after[before < limit].max()) < limit + per_refresh
        for b in model.blocks:                           # live mirror kept
            assert torch.equal(b.a1_track[:, :D], b.a1s)
    hub = _indeg(model)[:, HUB]
    if not cap:
        # the control: the hub forms (every row ends up driving HUB)
        assert int(hub.min()) > 8 * MEAN
        return
    assert grew_capped == 0
    assert int(hub.min()) >= limit                       # it did reach it
    assert int(hub.max()) < limit + per_refresh


def test_swaps_out_of_a_capped_neuron_still_happen():
    model = _model(sm_indeg_cap=2.0, rw_worthless_t=0.0)
    step = 3
    rows = _due(step)
    b = model.blocks[0]
    with torch.no_grad():
        for blk in model.blocks:
            blk.a1s[:, 0] = HUB                          # in-degree m
            blk.a1_track[:, 0] = HUB
        other = int((_indeg(model)[0] < MEAN).nonzero()[0])
        assert other != HUB
        r = rows[~(b.a1_track[rows] == other).any(1)]
        b.a1_track[r, D] = other
        b.a1_ev[r] = 0.0; b.a1_ev2[r] = 0.0
        b.a1_ev[r, D] = 4.0; b.a1_ev2[r, D] = 1.0
        b.a1_ev2[r, :D] = 1.0
        b.a1_age[r] = 5.0
        b.g1s[r] = torch.tensor([1e-3, 0.5, 0.3, 0.4])   # HUB's slot weakest
    before = _indeg(model)[0]
    sm_rewire.refresh(model, step)
    after = _indeg(model)[0]
    assert int(before[HUB] - after[HUB]) == r.numel() > 0
    assert bool((b.a1s[r, 0] == other).all())


def test_capped_nominees_are_not_admitted():
    for cap, expect in ((0.0, True), (2.0, False)):
        model = _model(sm_indeg_cap=cap, rw_swap_end=1e-9)   # no swaps
        step = 3
        rows = _due(step)
        b = model.blocks[1]
        with torch.no_grad():
            for blk in model.blocks:
                blk.a1s[:, 0] = HUB
                blk.a1_track[:, 0] = HUB
            free = [j for j in range(NH) if j != HUB][:2]
            r = [int(x) for x in rows
                 if not any(j in b.a1_track[x, D:].tolist()
                            for j in [HUB + 1] + free)
                 and HUB + 1 not in b.a1_track[x].tolist()][0]
            # HUB is live in row r; make HUB + 1 a second capped neuron
            for blk in model.blocks:
                blk.a1s[:, 1] = HUB + 1
                blk.a1_track[:, 1] = HUB + 1
            b.a1s[r, 1] = free[0]; b.a1_track[r, 1] = free[0]
            b.a1_track[r, D:] = torch.tensor(
                [j for j in range(NH)
                 if j not in (HUB, HUB + 1, free[0], free[1])][:C - D],
                dtype=b.a1_track.dtype)
            b.a1_res[r, 0] = _pack(3.0, HUB + 1)
            b.a1_res[r, 1] = _pack(2.0, free[1])
        st = {}
        sm_rewire.refresh(model, step, stats=st)
        tracked = b.a1_track[r].tolist()
        assert free[1] in tracked                        # the uncapped one
        assert (HUB + 1 in tracked) is expect
        assert int(b.a1_res[r].abs().sum()) == 0         # reservoir cleared
        if cap:
            assert int(st["a1"]["adm_refused"]) >= 1


def test_readout_keys():
    for cap in (0.0, 2.0):
        model = _model(sm_indeg_cap=cap)
        with torch.no_grad():
            for blk in model.blocks:
                blk.a1s[:, 0] = HUB
                blk.a1_track[:, 0] = HUB
        st = {}
        sm_rewire.refresh(model, 0, stats=st)
        out = _rw_stats(st["a1"], "a1", L)
        cnt = _indeg(model)
        k = max(1, NH // 100)
        assert k == 1 and int(cnt[0].max()) >= M
        assert out["a1_rw/indeg_max_x"] == pytest.approx(
            float(cnt.max()) / MEAN, abs=1e-4)
        assert out["a1_rw/indeg_top1pct"] == pytest.approx(
            float(cnt.max(1).values.double().div(M * D).mean()), abs=1e-4)
        assert ("a1_rw/icap_neurons" in out) is bool(cap)
        assert "indeg_top1pct" in st["a2"]         # every table: rw_price
        assert not any("icap" in k_
                       for k_ in _rw_stats(st["a2"], "a2", L))
    # no stats and no cap: the in-degree is not counted at all
    model = _model()
    calls = []
    from seam import rw_price
    real = rw_price.indegree
    rw_price.indegree = lambda *a: calls.append(1) or real(*a)
    try:
        sm_rewire.refresh(model, 0)
    finally:
        rw_price.indegree = real
    assert not calls
