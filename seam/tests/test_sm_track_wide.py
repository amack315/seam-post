"""kernels/cuda/sm_track.cu with a per-token target list over 1,024 entries
(cfg.sm_ncap in (1024, 4096], or 0 = every driven neuron). The
kernels are templates on the list capacity MT (1024 / 2048 / 4096):

  1. a 1,024-entry list padded with sentinels to 2,048 / 4,096 entries runs
     the wider instantiations on the same valid entries at the same list
     positions: the reservoirs are bit-identical to the 1,024 kernel's, the
     evidence the same fp32 products (atomics: equal at rounding), for the
     race kernel, the evidence-only kernel and the pair launch;
  2. full lists of 2,048 / 4,096 entries against the torch reference
     (sm_rewire.track_ref): evidence and the race;
  3. the hash lookup (lookup = 0) refuses a list over 1,024.
"""

import pytest
import torch

from seam import sm_rewire

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _ext():
    from seam.kernels import sm_track_cuda
    if not sm_track_cuda.available():
        pytest.skip("sm_track ext")
    return sm_track_cuda


def _close(a, b, tol=2e-6):
    return float((a - b).abs().max()) <= tol * float(b.abs().max())


@gpu
@pytest.mark.parametrize("Tw", [2048, 4096])
@pytest.mark.parametrize("with_race", [True, False])
def test_padded_list_is_the_1024_kernel(Tw, with_race):
    stc = _ext()
    from tests.test_sm_rewire import _problem, _tiny
    rows, rval, tgt, tval, trk, (N, R, T, m, nh, C, D, P) = _problem(11)
    cfg = _tiny(m=m)
    race = sm_rewire.race_args(cfg, 40, 3, "a1", micro=0, rank=1)
    tgt_w = torch.full((N, Tw), nh, dtype=torch.int32, device="cuda")
    tgt_w[:, :T] = tgt
    tval_w = torch.zeros(N, Tw, device="cuda")
    tval_w[:, :T] = tval
    outs = []
    for tg, tv in ((tgt, tval), (tgt_w, tval_w)):
        ev = torch.zeros(m, C, device="cuda")
        ev2 = torch.zeros(m, C, device="cuda")
        res = torch.zeros(m, P, dtype=torch.int64, device="cuda") \
            if with_race else None
        stc.sm_track(rows, rval, tg, tv, trk, ev, ev2, res, D, nh,
                     race if with_race else None, 1)
        outs.append((ev, ev2, res))
    (e0, f0, r0), (e1, f1, r1) = outs
    assert float(e0.abs().max()) > 0 and float(e0[:, D:].abs().max()) > 0
    assert torch.equal(e0 != 0, e1 != 0) and torch.equal(f0 != 0, f1 != 0)
    assert _close(e1, e0) and _close(f1, f0)
    if with_race:
        assert int((r0 != 0).sum()) > 0
        assert torch.equal(r0, r1)


@gpu
@pytest.mark.parametrize("Tw", [2048, 4096])
def test_padded_pair_is_the_1024_pair(Tw):
    _ext()
    from tests.test_sm_rewire import _problem
    rows, rval, tgt, tval, trk, (N, R, T, m, nh, C, D, P) = _problem(3)
    g = torch.Generator().manual_seed(4)
    rows_b = torch.stack([torch.randperm(m, generator=g)[:64].sort().values
                          for _ in range(N)]).to(torch.int32).cuda()
    rval_b = torch.randn(N, 64, generator=g).cuda()
    tval_b = torch.randn(N, T, generator=g).cuda()
    trk_b = trk.clone()
    trk_b[:, :5] = trk[:, 10:15]

    def pad(x, fill):
        w = torch.full((N, Tw), fill, dtype=x.dtype, device="cuda")
        w[:, :T] = x
        return w
    outs = []
    for wide in (False, True):
        z = lambda: torch.zeros(m, C, device="cuda")
        pa = (trk, z(), z(), None, D, None, 1)
        pb = (trk_b, z(), z(), None, D, None, 1)
        if wide:
            sm_rewire.accumulate_pair(pa, rows, rval, pad(tval, 0.0), pb,
                                      rows_b, rval_b, pad(tval_b, 0.0),
                                      pad(tgt, nh), nh)
        else:
            sm_rewire.accumulate_pair(pa, rows, rval, tval, pb, rows_b,
                                      rval_b, tval_b, tgt, nh)
        outs.append((pa, pb))
    for x, y in zip(outs[0], outs[1]):
        for k in (1, 2):
            assert float(x[k].abs().max()) > 0
            assert torch.equal(x[k] != 0, y[k] != 0)
            assert _close(y[k], x[k])


@gpu
@pytest.mark.parametrize("T", [2048, 4096])
@pytest.mark.parametrize("step", [7, 40])
def test_wide_list_matches_reference(T, step):
    stc = _ext()
    from tests.test_sm_rewire import _problem, _tiny
    rows, rval, tgt, tval, trk, (N, R, T, m, nh, C, D, P) = _problem(
        step, N=12, T=T)
    cfg = _tiny(m=m)
    race = sm_rewire.race_args(cfg, step, 3, "a2", micro=1, rank=2)
    z = lambda: torch.zeros(m, C, device="cuda")
    ev_k, ev2_k, ev_r, ev2_r = z(), z(), z(), z()
    res_k = torch.zeros(m, P, dtype=torch.int64, device="cuda")
    res_r = torch.zeros_like(res_k)
    stc.sm_track(rows, rval, tgt, tval, trk, ev_k, ev2_k, res_k, D, nh,
                 race, 1)
    sm_rewire.track_ref(rows, rval, tgt, tval, trk, ev_r, ev2_r, res_r, D,
                        nh, race)
    assert float(ev_r.abs().max()) > 0
    assert _close(ev_k, ev_r, 1e-5) and _close(ev2_k, ev2_r, 1e-5)
    from seam.kernels.nominate import unpack_reservoir
    ids_k, pr_k = unpack_reservoir(res_k)
    ids_r, pr_r = unpack_reservoir(res_r)
    assert torch.equal(res_k == 0, res_r == 0)
    krel = ((pr_k.abs() - pr_r.abs()).abs()
            / pr_r.abs().clamp_min(1e-30)).masked_fill(res_r == 0, 0)
    assert float(krel.max()) < 1e-6
    assert float((ids_k == ids_r).float().mean()) > 0.995
    assert int(ids_k.max()) < nh
    # the evidence-only kernel (no race) on the same list
    ev_e, ev2_e = z(), z()
    stc.sm_track(rows, rval, tgt, tval, trk, ev_e, ev2_e, None, D, nh,
                 None, 1)
    assert _close(ev_e, ev_r, 1e-5) and _close(ev2_e, ev2_r, 1e-5)
    # deterministic
    res_d = torch.zeros_like(res_k)
    stc.sm_track(rows, rval, tgt, tval, trk, z(), z(), res_d, D, nh, race, 1)
    assert torch.equal(res_k, res_d)


@gpu
def test_hash_lookup_refuses_a_wide_list():
    stc = _ext()
    from tests.test_sm_rewire import _problem
    rows, rval, tgt, tval, trk, (N, R, T, m, nh, C, D, P) = _problem(
        1, N=4, T=2048)
    z = lambda: torch.zeros(m, C, device="cuda")
    with pytest.raises(RuntimeError, match="bitmap lookup"):
        stc.sm_track(rows, rval, tgt, tval, trk, z(), z(), None, D, nh,
                     None, 0)
