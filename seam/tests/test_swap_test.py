"""The second-order swap test (seam/swap_test.py), the one rewiring rule of
the gate, the K/Q adjacencies and the sparse MLP's edge tables. CPU-only
unit tests of the decision; the per-table bookkeeping is pinned in
test_gate.py (gate), test_qk_rewire.py and
test_sm_rewire.py, and the evidence's gradient units in
test_swap_test_gpu.py."""

import math

import torch

from seam import swap_test as stt


def _rows(n=4, D=4, C=8):
    ev = torch.zeros(n, C)
    ev2 = torch.zeros(n, C)
    age = torch.full((n, C), 5.0)
    w = torch.full((n, D), 0.5)
    wb = torch.full((n, C - D), 0.3)
    return ev, ev2, age, w, wb


def _decide(ev, ev2, age, w, wb, **kw):
    a = dict(D=w.shape[1], world=1, scale=1.0, t0=2.0, trial=2.0)
    a.update(kw)
    return stt.decide(ev, ev2, age, w, wb, **a)


def test_allowed_anneal():
    assert stt.allowed(0, 1000, 0.75) == 1.0
    assert abs(stt.allowed(375, 1000, 0.75) - 0.5) < 1e-12
    assert stt.allowed(750, 1000, 0.75) == 0.0
    assert stt.allowed(999, 1000, 0.75) == 0.0
    assert stt.allowed(0, 1000, 0.0) == 0.0
    # a 5e8-token run cut from a 1e10 schedule is the first 954 of 19073
    # steps: allowance ~1
    assert stt.allowed(954, 19073, 0.75) > 0.98


def test_row_coin_deterministic_and_uniform():
    a = stt.row_coin(10000, 7, 1, "cpu")
    b = stt.row_coin(10000, 7, 1, "cpu")
    assert torch.equal(a, b)
    assert not torch.equal(a, stt.row_coin(10000, 7, 2, "cpu"))
    assert 0.0 <= float(a.min()) and float(a.max()) < 1.0
    assert abs(float(a.mean()) - 0.5) < 0.02


def test_significant_shadow_beats_weak_live_edge():
    ev, ev2, age, w, wb = _rows()
    ev2[:, :4] = 1.0                        # live saliency 0.5 w^2 F
    w[0, 2] = 0.01                          # row 0: slot 2 least salient
    ev[0, 5], ev2[0, 5] = 4.0, 1.0          # G^2 / F = 16 > t0^2
    do, drop, grow, w_new = _decide(ev, ev2, age, w, wb)
    assert bool(do[0]) and not bool(do[1:].any())
    assert int(drop[0]) == 2 and int(grow[0]) == 5
    # install at -sign(G) min(wbar, |G| / F) = -min(0.3, 4)
    assert abs(float(w_new[0]) + 0.3) < 1e-6


def test_strong_live_edges_are_kept():
    ev, ev2, age, w, wb = _rows()
    w.fill_(2.0)
    ev2[:, :4] = 100.0                      # every live edge very salient
    ev[0, 5], ev2[0, 5] = 4.0, 1.0
    do, *_ = _decide(ev, ev2, age, w, wb)
    assert not bool(do.any())


def test_insignificant_shadow_never_swaps():
    ev, ev2, age, w, wb = _rows()           # live ev2 = 0: saliency 0
    ev[0, 5], ev2[0, 5] = 1.0, 1.0          # G^2 / F = 1 < t0^2 = 4
    do, *_ = _decide(ev, ev2, age, w, wb)
    assert not bool(do[0])
    # the same evidence over 5 ranks is significant (W ev^2 > t0^2 ev2)
    do, *_ = _decide(ev, ev2, age, w, wb, world=5)
    assert bool(do[0])


def test_trial_and_identity_shield_live_slots():
    ev, ev2, age, w, wb = _rows()
    ev2[:, :4] = 1.0
    w[0] = torch.tensor([0.0, 0.01, 0.4, 0.4])
    age[0, 1] = 1.0                         # slot 1 still in its trial
    ev[0, 6], ev2[0, 6] = 4.0, 1.0
    do, drop, *_ = _decide(ev, ev2, age, w, wb, first=1)
    assert bool(do[0])
    assert int(drop[0]) in (2, 3)           # not identity 0, not trial 1


def test_allow_mask_and_per_window_comparison():
    ev, ev2, age, w, wb = _rows()
    ev2[:, :4] = 1.0
    ev[:, 5], ev2[:, 5] = 4.0, 1.0
    allow = torch.tensor([True, False, True, True])
    do, *_ = _decide(ev, ev2, age, w, wb, allow=allow)
    assert bool(do[0]) and not bool(do[1])
    # per window: the same summed gain over many windows is a small rate
    ev2b = ev2.clone()
    ageb = age.clone()
    ageb[2, 5] = 1e4
    do, *_ = _decide(ev, ev2b, ageb, w, wb)
    assert bool(do[0]) and not bool(do[2])


def test_install_cap_is_the_quadratic_optimum_when_small():
    ev, ev2, age, w, wb = _rows()
    wb.fill_(10.0)                          # cap above |G| / F
    ev[0, 5], ev2[0, 5] = -6.0, 4.0         # |G| / F = 1.5, sign +
    do, drop, grow, w_new = _decide(ev, ev2, age, w, wb, scale=1.0)
    assert bool(do[0])
    assert abs(float(w_new[0]) - 1.5) < 1e-6
    # scale enters |G| / F = ev / (scale ev2)
    do, drop, grow, w_new = _decide(ev, ev2, age, w, wb, scale=2.0)
    assert abs(float(w_new[0]) - 0.75) < 1e-6


def test_mean_abs_by_target():
    adj = torch.tensor([[0, 1, 2], [3, 1, 1]])
    w = torch.tensor([[9.0, 1.0, -3.0], [9.0, 2.0, 4.0]])
    mb = stt.mean_abs_by_target(adj, w, 5, first=1)
    assert torch.allclose(mb[torch.tensor([1, 2])], torch.tensor([7 / 3, 3.0]))
    # targets without in-edges (0 is identity-only here, 3, 4) get the mean
    fill = (1 + 3 + 2 + 4) / 4
    assert math.isclose(float(mb[0]), fill) and math.isclose(float(mb[4]), fill)


def test_mean_abs_by_target_is_order_independent():
    """Bitwise identical under any edge order: ranks sum in different
    atomic orders and must still agree on the install cap."""
    g = torch.Generator().manual_seed(0)
    adj = torch.randint(0, 50, (400, 9), generator=g)
    w = torch.randn(400, 9, generator=g) * 0.3
    ref = stt.mean_abs_by_target(adj, w, 60, first=1)
    for s in range(3):
        p = torch.randperm(400, generator=torch.Generator().manual_seed(s))
        assert torch.equal(stt.mean_abs_by_target(adj[p], w[p], 60, first=1),
                           ref)
    exact = w[:, 1:].abs().reshape(-1).double()
    t = adj[:, 1:].reshape(-1)
    for k in (0, 7, 33):
        assert abs(float(ref[k]) - float(exact[t == k].mean())) < 1e-6


def test_swap_slots_exchanges_and_zeroes():
    tr = torch.tensor([[1, 2, 3, 10, 11, 12]], dtype=torch.int32)
    ev = torch.ones(1, 6); ev2 = torch.ones(1, 6); age = torch.ones(1, 6)
    old, new = stt.swap_slots(tr, ev, ev2, age, torch.tensor([0]),
                              torch.tensor([1]), torch.tensor([4]))
    assert int(old) == 2 and int(new) == 11
    assert tr.tolist() == [[1, 11, 3, 10, 2, 12]]
    for b in (ev, ev2, age):
        assert b.tolist() == [[1, 0, 1, 1, 0, 1]]


def test_decay_ticks_age():
    ev = torch.full((1, 2), 2.0); ev2 = torch.full((1, 2), 4.0)
    age = torch.tensor([[0.0, 10.0]])
    stt.decay(ev, ev2, age, 0.05)
    assert torch.allclose(ev, torch.full((1, 2), 1.9))
    assert torch.allclose(age, torch.tensor([[1.0, 10.5]]))


def _two_weak_three_strong():
    """Row 0: live slots 1 and 2 weak, shadows 4, 5, 6 significant with
    falling gains: the greedy matching makes exactly 2 swaps (4 -> slot
    with the lowest saliency, 5 -> the next); 6 finds no weak edge left."""
    ev, ev2, age, w, wb = _rows(n=2, D=4, C=8)
    ev2[:, :4] = 100.0
    w.fill_(2.0)                            # slots 0 and 3 very salient
    w[0, 1], w[0, 2] = 0.01, 0.02
    for s, g in ((4, 6.0), (5, 5.0), (6, 4.0)):
        ev[0, s], ev2[0, s] = g, 1.0
    return ev, ev2, age, w, wb


def test_pair_count_stat():
    ev, ev2, age, w, wb = _two_weak_three_strong()
    st = {}
    _decide(ev, ev2, age, w, wb, stats=st)
    assert float(st["test_rows"]) == 2 and float(st["sig_rows"]) == 1
    assert float(st["pairs_sum"]) == 2
    assert float(st["pairs_ge2"]) == 1 and float(st["pairs_ge4"]) == 0
    st2 = {}
    _decide(ev, ev2, age, w, wb, stats=st2, count_rows=False)
    assert "test_rows" not in st2 and "pairs_sum" not in st2


def test_gate_refresh_multi_swap_is_the_greedy_matching():
    from types import SimpleNamespace
    from seam import gate_rewire
    for k, expect in ((1, 1), (2, 2), (4, 2)):
        ev, ev2, age, w, wb = _two_weak_three_strong()
        n, D = w.shape
        adj = torch.arange(n * D, dtype=torch.int32).view(n, D)
        tr = torch.cat([adj, 100 + torch.arange(n * 4, dtype=torch.int32
                                                ).view(n, 4)], 1)
        gadj = w.clone()
        cfg = SimpleNamespace(rw_swap_end=0.75, rw_t0=2.0, rw_trial=2.0,
                              refresh_every=32, gate_ev_decay=0.05,
                              rw_max_swaps=k)
        st = {}
        ns, _ = gate_rewire.refresh(adj, gadj, tr, ev, ev2, age, wb, cfg,
                                    step=0, total_steps=1000, admit=False,
                                    stats=st)
        assert ns == expect, (k, ns)
        assert float(st["test_rows"]) == n          # counted once
        # the strongest shadow replaced the weakest live edge first
        assert int(adj[0, 1]) == 100
        if expect == 2:
            assert int(adj[0, 2]) == 101
        assert torch.equal(adj[1], torch.arange(D, 2 * D, dtype=torch.int32))
