"""Wiring balance by prices (seam/rw_price.py; cfg.rw_price_*). CPU, torch
paths only. Pinned:

  1. off (the default): no price argument reaches the swap test, no price
     buffer exists, nothing is seeded;
  2. swap_test.decide: zero prices are the unpriced decisions; a price on
     a shadow's target stops or re-directs its promotion, a price on a
     live edge's target makes that edge the one dropped; significance is
     never created;
  3. the profile: mid-ranks from counts alone, a Zipf profile is priced
     at 0 by the zipf target with s = 1 and positively at the top by
     s = 0, the readout's slope;
  4. on the toy table where a hub forms, both kinds hold the hub's
     in-degree below the unpriced run's, through sm_rewire.refresh and
     the gate's refresh alike;
  5. the integral state exists only with eta, stays in [0, max] unsigned,
     and two models fed the same evidence hold bitwise the same prices
     and wiring (determinism of everything a decision reads);
  6. seed_nominees: only empty buckets, at most k per row, only
     under-used targets, deterministic.
"""

import importlib.util
import sys
import types

import pytest
import torch

from seam import rw_price as rwp
from seam import sm_rewire
from seam import swap_test as stt
from seam.config import SeamConfig
from seam.model import SeamModel, _rw_stats

M, NH, D, C, R, L = 512, 64, 4, 8, 32, 2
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


def _hub_drive(model, steps, stats_every=8):
    """Every row holds a strongly significant shadow on neuron HUB (a1)
    and weaker ones elsewhere: without prices HUB takes every due row."""
    g = torch.Generator().manual_seed(5)
    out = []
    with torch.no_grad():
        for b in model.blocks:
            b.a1_age.fill_(5.0); b.a2_age.fill_(5.0)
            b.a1_track[:, D] = HUB
        for step in range(steps):
            for b in model.blocks:
                for half in ("a1", "a2"):
                    ev = getattr(b, half + "_ev")
                    ev2 = getattr(b, half + "_ev2")
                    ev += torch.randn(ev.shape, generator=g) * 2
                    ev2 += torch.rand(ev2.shape, generator=g)
                hubs = b.a1_track == HUB
                b.a1_ev[hubs] += 1.5
            st = {} if step % stats_every == 0 else None
            sm_rewire.refresh(model, step, stats=st)
            if st:
                out.append(st)
    return out


def _deg(model):
    return rwp.indegree([b.a1s for b in model.blocks], NH)


def test_off_is_off(monkeypatch):
    seen = []
    real = stt.decide

    def spy(*a, **kw):
        seen.append(kw.get("price"))
        return real(*a, **kw)
    monkeypatch.setattr(stt, "decide", spy)
    m = _model()
    assert m.cfg.rw_price_kind == ""
    st = _hub_drive(m, 40)
    assert seen and all(p is None for p in seen)
    assert not any("price" in k for k in m.state_dict())
    for half in ("a1", "a2"):
        assert "indeg_slope" in st[0][half] and "indeg_zero" in st[0][half]
        assert not any(k.startswith("price") or k == "seeded"
                       for k in st[0][half])


def _toy(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    ev = torch.randn(n, C, generator=g) * 6
    ev2 = torch.rand(n, C, generator=g) + 0.5
    age = torch.full((n, C), 5.0)
    w = torch.rand(n, D, generator=g) * 0.3
    wb = torch.full((n, C - D), 0.5)
    return ev, ev2, age, w, wb


def _dec(price=None, stats=None, **kw):
    ev, ev2, age, w, wb = _toy(**kw)
    return stt.decide(ev, ev2, age, w, wb, D=D, world=1, scale=1.0, t0=2.0,
                      trial=2.0, stats=stats, price=price)


def test_zero_price_is_the_unpriced_test():
    a = _dec()
    z = (torch.zeros(64, D), torch.zeros(64, C - D))
    st = {}
    b = _dec(price=z, stats=st)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    assert int(a[0].sum()) > 5
    assert float(st["price_veto"]) == 0 and float(st["price_new"]) == 0
    assert float(st["price_shift"]) == 0
    assert float(st["price_base"]) == int(a[0].sum())


def test_price_stops_redirects_and_picks_the_drop():
    do0, drop0, grow0, _ = _dec()
    n = 64
    # an unaffordable price on the chosen shadow of every swapping row
    lam_s = torch.zeros(n, C - D)
    lam_s[torch.arange(n), grow0 - D] = 50.0
    st = {}
    do1, drop1, grow1, _ = _dec(price=(torch.zeros(n, D), lam_s), stats=st)
    don, _, grown, _ = stt.decide(*_toy(), D=D, world=1, scale=1.0, t0=2.0,
                                  trial=2.0, price=(torch.zeros(n, D), lam_s),
                                  price_sig=False)
    assert not (don[sw0 := do0.nonzero()[:, 0]]
                & (grown[sw0] == grow0[sw0])).any()
    sw = do0.nonzero()[:, 0]
    assert not (do1[sw] & (grow1[sw] == grow0[sw])).any()
    assert int(do1.sum()) < int(do0.sum())
    assert float(st["price_veto"]) + float(st["price_shift"]) \
        == int(do0.sum())
    # a price on one live slot's target makes it the dropped one
    lam_l = torch.zeros(n, D)
    lam_l[:, 2] = 50.0
    do2, drop2, _, _ = _dec(price=(lam_l, torch.zeros(n, C - D)))
    assert (drop2 == 2).all()
    assert (do2 | ~do0).all()               # cheaper drops: no swap lost
    # the significance bar: a shadow passes iff G^2 > t0^2 e^dl F
    ev, ev2, age, w, wb = _toy()
    z2 = ev[:, D:] ** 2 / ev2[:, D:]
    lam_s = torch.full((n, C - D), 2.0)
    do4, _, grow4, _ = _dec(price=(torch.zeros(n, D), lam_s))
    ok = (z2 > 4.0 * torch.exp(torch.tensor(2.0))).any(1)
    assert torch.equal(do4, ok) and 0 < int(ok.sum()) < int(do0.sum())
    assert (z2[torch.arange(n), grow4 - D][do4] > 4.0 * 7.38).all()
    # ... and the same price on both sides is no price
    do5, _, grow5, _ = _dec(price=(torch.full((n, D), 2.0), lam_s))
    assert torch.equal(do5, do0) and torch.equal(grow5[do0], grow0[do0])
    # significance is never created: rows without a significant shadow
    # do not swap whatever the subsidy
    ev, ev2, age, w, wb = _toy()
    sig = ((ev[:, D:] ** 2 > 4.0 * ev2[:, D:]) & (ev2[:, D:] > 0)).any(1)
    do3, *_ = _dec(price=(torch.full((n, D), 8.0),
                          torch.full((n, C - D), -8.0)))
    assert not (do3 & ~sig).any()
    assert int(do3.sum()) == int(sig.sum())


def test_midrank_target_and_slope():
    cnt = torch.tensor([[5, 9, 9, 0, 1, 9, 0, 0]])
    r = rwp.midrank(cnt)
    assert r.tolist() == [[4.0, 2.0, 2.0, 7.0, 5.0, 2.0, 7.0, 7.0]]
    # a Zipf profile over 4096 targets
    n = 4096
    g = torch.Generator().manual_seed(1)
    perm = torch.randperm(n, generator=g)
    z = (1e6 / torch.arange(1, n + 1).double()).round().long()
    cnt = torch.zeros(1, n, dtype=torch.long)
    cnt[0, perm] = z
    cfg = SeamConfig.__new__(SeamConfig)
    cfg.__dict__.update(rw_price_kind="zipf", rw_price_s=1.0,
                        rw_price_beta=1.0, rw_price_eta=0.0,
                        rw_price_neg=True, rw_price_max=8.0)
    lam, tgt = rwp.prices(cnt, cfg)
    assert abs(float(tgt.sum()) / float(cnt.sum()) - 1) < 1e-3
    assert float(lam.abs().max()) < 0.05          # already the shape
    cfg.rw_price_s = 0.0
    lam0, _ = rwp.prices(cnt, cfg)
    assert float(lam0[0, perm[0]]) > 5.0          # the hub, flat target
    assert float(lam0[0, perm[-1]]) < -1.0
    st = {}
    rwp.profile_stats(cnt, st)
    assert abs(float(st["indeg_slope"]) + 1.0) < 0.02
    assert float(st["indeg_zero"]) == 0.0
    st = {}
    rwp.profile_stats(torch.full((2, 512), 7), st)
    assert abs(float(st["indeg_slope"])) < 1e-9
    assert abs(float(st["indeg_top1pct"]) - 5 / 512) < 1e-9


@pytest.mark.parametrize("kw", [
    dict(rw_price_kind="util", rw_price_beta=1.0),
    dict(rw_price_kind="zipf", rw_price_s=0.0, rw_price_beta=1.0),
    dict(rw_price_kind="zipf", rw_price_s=0.0, rw_price_eta=8.0),
    dict(rw_price_kind="zipf", rw_price_s=0.5, rw_price_beta=0.5,
         rw_price_eta=8.0, rw_price_neg=True, rw_price_seed=1),
    dict(rw_price_kind="util", rw_price_beta=1.0, rw_price_adm=True,
         rw_price_seed=2),
])
def test_prices_hold_the_hub(kw):
    off = _model()
    _hub_drive(off, 64)
    hub_off = int(_deg(off)[:, HUB].min())
    on = _model(**kw)
    st = _hub_drive(on, 64)
    hub_on = int(_deg(on)[:, HUB].max())
    assert hub_off > 300                       # the hub forms unpriced
    assert hub_on < 0.75 * hub_off
    a1 = st[-1]["a1"]
    assert float(a1["price_veto"]) + float(a1["price_shift"]) > 0
    assert float(a1["price_edge"]) > 0
    out = _rw_stats(a1, "a1", L)
    for k in ("price_abs", "price_edge", "price_veto", "price_shift",
              "indeg_slope", "indeg_top1pct"):
        assert f"a1_rw/{k}" in out
    # the live mirror survives
    for b in on.blocks:
        assert torch.equal(b.a1_track[:, :D], b.a1s)
    has_state = any("a1_price" in k for k in on.state_dict())
    assert has_state == (kw.get("rw_price_eta", 0) > 0)
    if has_state:
        lo = -8.0 if kw.get("rw_price_neg") else 0.0
        for b in on.blocks:
            assert float(b.a1_price.min()) >= lo
            assert float(b.a1_price.max()) <= 8.0
            assert float(b.a1_price.abs().max()) > 0
        assert any("gate_price" in k for k in on.state_dict())
        assert not any("a2_price" in k for k in on.state_dict())


def test_two_models_agree_bitwise():
    kw = dict(rw_price_kind="zipf", rw_price_s=1.0, rw_price_beta=0.5,
              rw_price_eta=2.0, rw_price_neg=True, rw_price_seed=2,
              rw_price_tables="a1,a2,gate")
    a, b = _model(**kw), _model(**kw)
    _hub_drive(a, 48); _hub_drive(b, 48)
    sa, sb = a.state_dict(), b.state_dict()
    for k in sa:
        if any(t in k for t in ("a1s", "a2s", "_price", "_track", "g1s")):
            assert torch.equal(sa[k], sb[k]), k
    assert any("a2_price" in k for k in sa)


def test_seed_nominees():
    g = torch.Generator().manual_seed(3)
    Lx, n, nr, P = 2, 64, 16, 6
    cnt = torch.randint(0, 40, (Lx, n), generator=g)
    cnt[:, :8] += 400                                  # hubs
    tgt = rwp.target(cnt, "util", 0.0)
    res = torch.randint(1, 1 << 40, (Lx * nr, P), generator=g)
    res[torch.rand(Lx * nr, P, generator=g) < 0.6] = 0
    r0 = res.clone()
    st = {}
    rwp.seed_nominees(res, cnt, tgt, 2, step=11, salt=1, stats=st)
    kept = r0 != 0
    assert torch.equal(res[kept], r0[kept])            # raced ones stay
    new = (res != 0) & ~kept
    assert int(new.sum(1).max()) <= 2
    assert int(new.sum()) == int(st["seeded"]) > 0
    exp = torch.minimum((~kept).sum(1), torch.tensor(2))
    assert torch.equal(new.sum(1), exp)
    ids = res & ((1 << 30) - 1)
    lay = (torch.arange(Lx * nr) // nr)[:, None].expand(-1, P)
    under = cnt[lay[new], ids[new]] < tgt.floor().long()[lay[new], ids[new]]
    assert under.all()
    assert (ids[new] >= 8).all()
    # the smallest positive key: every raced nominee ranks first
    assert ((res[new] >> 31) == 1).all()
    r2 = r0.clone()
    rwp.seed_nominees(r2, cnt, tgt, 2, step=11, salt=1)
    assert torch.equal(r2, res)
    r3 = r0.clone()
    rwp.seed_nominees(r3, cnt, tgt, 2, step=12, salt=1)
    assert not torch.equal(r3, res)


def test_priced_admission_refuses_by_price():
    m = _model(rw_price_kind="util", rw_price_beta=2.0, rw_price_adm=True)
    with torch.no_grad():
        for b in m.blocks:
            b.a1s[:, 0] = HUB                         # a hub, in-degree M
    rows = stt.due_rows(M, R, 0, "cpu")
    nr = rows.numel()
    blocks = list(m.blocks)

    def run(step):
        st = {}
        pr = rwp.Pricer(m.cfg, "a1", blocks, [b.a1s for b in blocks], NH,
                        nr, stats=st)
        res = torch.full((L * nr, 4), (5 << 31) | HUB)
        res[:, 1] = (5 << 31) | 3                     # an ordinary neuron
        res[:, 2] = 0
        live = torch.cat([b.a1s[rows] for b in blocks])[:, 1:]
        pr.refuse(res, live, step, 1, st)
        return res, st
    res, st = run(0)
    assert float((res[:, [0, 3]] != 0).float().mean()) < 0.1   # e^-dl
    assert float((res[:, 1] != 0).float().mean()) > 0.5
    assert (res[:, 2] == 0).all()
    assert int(st["adm_priced_out"]) == int((res[:, [0, 1, 3]] == 0).sum())
    assert torch.equal(run(0)[0], res)
    assert not torch.equal(run(1)[0], res)


def test_gate_refresh_is_priced():
    """gate_rewire.refresh with a Pricer: the hub target of the gate table
    takes fewer edges than unpriced, the identity slot stays."""
    from seam import gate_rewire

    def run(**kw):
        m = _model(**kw)
        cfg = m.cfg
        Dg, Cg = cfg.mlp_delta, cfg.gate_track
        g = torch.Generator().manual_seed(9)
        with torch.no_grad():
            for b in m.blocks:
                b.age_track.fill_(5.0)
                b.adj_track[:, Dg] = HUB
            for step in range(48):
                rows = stt.due_rows(M, R, step, "cpu")
                nr = rows.numel()
                blocks = list(m.blocks)
                for b in blocks:
                    b.ev_track += torch.randn(b.ev_track.shape,
                                              generator=g) * 2
                    b.ev2_track += torch.rand(b.ev2_track.shape, generator=g)
                    b.ev_track[b.adj_track == HUB] += 1.5
                cat = lambda nm: torch.cat([getattr(b, nm)[rows]
                                            for b in blocks])
                adj, tr = cat("adj"), cat("adj_track")
                ev, ev2 = cat("ev_track"), cat("ev2_track")
                age = cat("age_track").float()
                gadj = torch.cat([b.gadj.data[rows] for b in blocks])
                st = {}
                pr = rwp.Pricer(cfg, "gate", blocks,
                                [b.adj for b in blocks], M, nr, first=1,
                                stats=st)
                gate_rewire.refresh(
                    adj, gadj, tr, ev, ev2, age,
                    torch.full((adj.shape[0], Cg - Dg), 0.5), cfg, step,
                    10000, stats=st, admit=False,
                    price=pr if pr.active else None)
                for li, b in enumerate(blocks):
                    sl = slice(li * nr, (li + 1) * nr)
                    b.adj[rows] = adj[sl]; b.adj_track[rows] = tr[sl]
                    b.ev_track[rows] = ev[sl]; b.ev2_track[rows] = ev2[sl]
                    b.age_track[rows] = age[sl].to(b.age_track.dtype)
                    b.gadj.data[rows] = gadj[sl]
        deg = rwp.indegree([b.adj for b in m.blocks], M, first=1)
        ident = all(torch.equal(b.adj[:, 0], torch.arange(M).to(b.adj.dtype))
                    for b in m.blocks)
        return int(deg[:, HUB].max()), st, ident

    h_off, st_off, id_off = run()
    h_on, st_on, id_on = run(rw_price_kind="util", rw_price_beta=1.0)
    assert h_off > 300 and h_on < 0.6 * h_off
    assert "price_base" in st_on and "price_base" not in st_off
    assert "indeg_slope" in st_off
    assert id_on == id_off


def test_wq_refresh_is_priced():
    """qk_rewire.refresh_block side "wq" (head attention's W_Q) with
    "wq" in rw_price_tables: a hub that takes every due row unpriced takes
    fewer under flat (util) and Zipf prices; the identity slot stays; with
    "wq" not listed the decisions are the unpriced ones bit for bit."""
    from seam import init, qk_rewire

    Mq, Dq, Cq, E = 4096, 4, 8, 2

    class _Blk:
        def register_buffer(self, name, t, persistent=True):
            setattr(self, name, t)

    def run(**kw):
        cfg = SeamConfig(m=Mq, L=1, unembed_d=Mq, qk_rewire=True,
                         vocab_size=512, vocab_size_padded=512, qk_delta=Dq,
                         qk_k=Dq, qk_track=Cq, qk_rewire_every=E,
                         seed_init=7, qk_adj_init="random", **kw)
        b = _Blk()
        b.wq_adj = init.init_qk_adj(cfg, 1)
        b.wq_g = torch.nn.Parameter(
            init.init_qk_gains(cfg, torch.Generator().manual_seed(3)))
        qk_rewire.init_buffers(b, cfg, torch.Generator().manual_seed(11),
                               adj_attr="wq_adj", suffix="_q")
        b.qk_age_q.fill_(5.0)
        b.qk_adj_track_q[:, Dq] = HUB
        b.qk_adj_track_q[HUB, Dq] = HUB + 1
        g = torch.Generator().manual_seed(9)
        for step in range(64):
            b.qk_ev_q += torch.randn(b.qk_ev_q.shape, generator=g) * 2
            b.qk_ev2_q += torch.rand(b.qk_ev2_q.shape, generator=g)
            b.qk_ev_q[b.qk_adj_track_q == HUB] += 1.5
            qk_rewire.refresh_block(b, cfg, step, 10000, side="wq",
                                    layer=1)
        deg = rwp.indegree([b.wq_adj], Mq, first=1)
        ident = torch.equal(b.wq_adj[:, 0].long(), torch.arange(Mq))
        return int(deg[0, HUB]), b.wq_adj.clone(), ident

    h_off, a_off, id_off = run()
    _, a_unl, _ = run(rw_price_kind="zipf", rw_price_beta=2.0,
                      rw_price_tables="a1,gate")
    h_util, _, id_u = run(rw_price_kind="util", rw_price_beta=1.0,
                          rw_price_tables="wq")
    h_zipf, _, id_z = run(rw_price_kind="zipf", rw_price_beta=2.0,
                          rw_price_tables="a1,gate,wq")
    assert torch.equal(a_off, a_unl)
    assert h_off > 200, h_off
    assert h_util < 0.6 * h_off and h_zipf < h_off, (h_off, h_util, h_zipf)
    assert id_off and id_u and id_z
    with pytest.raises(ValueError):
        SeamConfig(rw_price_kind="zipf", rw_price_tables="wq",
                   rw_price_eta=0.1)


def test_gate_free_only():
    """cfg.gate_free_only: at init every gate edge but slot 0 (live and
    shadow) is a free id, slot 0 is the unrestricted model's; through the
    real batched refresh (model._gate_rewire_step) reservoir nominees on
    token / category ids are never admitted, while without the flag the
    same planted nominees are."""
    def run(flag):
        m = _model(gate_free_only=flag, rewire=True, gate_admit_every=1,
                   rw_worthless_t=1.0)
        nE = m.cfg.embed_n_ids
        assert 0 < nE < m.cfg.m_write
        tok0 = []
        with torch.no_grad():
            for b in m.blocks:
                P = b.res_track.shape[1]
                ids = torch.randint(0, nE, (M, P))            # token ids
                ids[:, 1::2] = torch.randint(nE, m.cfg.m_write,
                                             (M, P // 2))      # free ids
                mag = torch.full((M, P), 1.0).view(torch.int32).long()
                b.res_track.copy_((mag << 31) | ids)
                tok0.append(int((b.adj_track[:, 1:] < nE).sum()))
                b._planted = ids.clone()
        for step in range(R):
            m._gate_rewire_step(step)
        tok1 = [int((b.adj_track[:, 1:] < nE).sum()) for b in m.blocks]
        return m, nE, tok0, tok1

    m0, nE, t00, t01 = run(False)
    m1, _, t10, t11 = run(True)
    ref = _model()
    assert sum(t01) > sum(t00)          # unrestricted: token nominees admitted
    assert sum(t10) == sum(t11) == 0    # restricted: none at init, none after
    for b1, br in zip(m1.blocks, ref.blocks):
        assert torch.equal(b1.adj[:, 0], br.adj[:, 0])
        assert bool((b1.adj[:, 1:] >= nE).all())
        # admission still ran: planted free nominees are now tracked
        D = b1.adj.shape[1]
        sh = b1.adj_track[:, D:]
        hit = (sh[:, :, None] == b1._planted[:, None, 1::2]).any(-1)
        assert int(hit.sum()) > 0
