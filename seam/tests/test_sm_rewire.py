"""Tracked-shadow rewiring of the MLP edge tables (seam/sm_rewire.py,
kernels/cuda/sm_track.cu). Pinned:

  1. refresh (CPU): a planted significant shadow replaces the least-salient
     live slot at the swap test's install weight with a zeroed momentum, the
     live region keeps mirroring a1s / a2s, admission refills worthless
     shadows from the reservoir;
  2. the kernel == the torch reference (evidence on live and shadow slots
     to fp32-atomic tolerance, reservoir tie-aware), tracked targets never
     nominated, sentinels and zero-valued targets ignored;
  3. the per-row law of the race on the kernel.
"""

import pytest
import torch

from seam import rw_race as rr
from seam import sm_rewire
from seam.config import SeamConfig
from seam.model import SeamModel


def _tiny(**kw):
    base = dict(m=512, K=8, L=2, T=16, d=32, pool=8, nu=2, mlp_delta=4,
                mlp="gated_sparse", sm_delta=4, sm_d2=4, sm_nh=64,
                gate_track=8, gate_props=4, vocab_size=64,
                vocab_size_padded=64, embed_win=1, qk_delta=4, qk_k=4,
                C_chunk=16, kv_evict_every=16, sm_track=8,
                sm_res_p=4, rw_worthless_t=1.0,
                rw_grace_steps=32, refresh_every=32, gate_admit_every=1)
    base.update(kw)
    return SeamConfig(**base)


class _Opt:
    def __init__(self, model):
        self.mom = []
        for b in model.blocks:
            self.mom += [torch.zeros_like(b.g1s), torch.zeros_like(b.g2s)]


def test_buffers_and_live_mirror():
    model = SeamModel(_tiny())
    for b in model.blocks:
        for half in ("a1", "a2"):
            tr = getattr(b, half + "_track")
            assert tr.shape == (512, 8)
            assert torch.equal(tr[:, :4], getattr(b, half + "s"))
            sh = tr[:, 4:]
            assert bool((sh[:, 1:] >= sh[:, :-1]).all())   # sorted shadows


def test_refresh_promotes_planted_evidence():
    cfg = _tiny()
    model = SeamModel(cfg)
    opt = _Opt(model)
    step = 5
    rowids = torch.arange(cfg.m)
    rows = rowids[(rowids * 2654435761) % 32 == step % 32]
    r = int(rows[0])
    b = model.blocks[1]
    with torch.no_grad():
        b.g1s[r] = torch.tensor([0.5, -0.01, 0.3, 0.2])    # slot 1 least
        b.a1_ev2[r, :4] = 1.0                              # salient (w^2 F)
        b.a1_age[r] = 5.0                                  # out of trial
        b.a1_ev[r, 6] = 4.0
        b.a1_ev2[r, 6] = 1.0                               # G^2 / F = 16
        new_id = int(b.a1_track[r, 6])
        opt.mom[2 * 1 + 0][r] = 1.0
    from seam.swap_test import mean_abs_by_target
    wbar = float(mean_abs_by_target(b.a1s, b.g1s.data, cfg.sm_nh_eff)[new_id])
    n = sm_rewire.refresh(model, step, edge_opt=opt)
    assert n > 0
    assert int(b.a1s[r, 1]) == new_id
    # install at -sign(G) min(wbar, |G| / F) = -min(wbar, 4)
    assert abs(float(b.g1s[r, 1]) + min(wbar, 4.0)) < 1e-6
    assert float(opt.mom[2 * 1 + 0][r, 1]) == 0.0
    assert float(opt.mom[2 * 1 + 0][r, 0]) == 1.0          # others kept
    assert float(b.a1_age[r, 1]) == 1.0          # reset, then one window
    assert torch.equal(b.a1_track[:, :4], b.a1s)
    assert torch.equal(b.a2_track[:, :4], b.a2s)
    # non-due rows untouched
    other = int(rowids[(rowids * 2654435761) % 32 != step % 32][0])
    model2 = SeamModel(cfg)
    assert torch.equal(model2.blocks[1].a1s[other], b.a1s[other])


def test_refresh_admits_from_reservoir():
    cfg = _tiny(rw_swap_end=1e-9)                         # no swaps
    model = SeamModel(cfg)
    step = 3
    rowids = torch.arange(cfg.m)
    rows = rowids[(rowids * 2654435761) % 32 == step % 32]
    r = int(rows[0])
    b = model.blocks[0]

    def pack(key, j):
        import struct
        bits = struct.unpack("<I", struct.pack("<f", key))[0]
        return (bits << 31) | j
    with torch.no_grad():
        for k, j in enumerate((60, 61, 62, 63)):
            b.a2_res[r, k] = pack(1.0 + k, j)
    tracked_before = set(b.a2_track[r].tolist())
    sm_rewire.refresh(model, step)
    after = set(b.a2_track[r].tolist())
    new = {60, 61, 62, 63} - tracked_before
    assert new <= after                    # every worthless shadow refilled
    assert int(b.a2_res[r].abs().sum()) == 0   # reservoir cleared


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _problem(seed=0, N=64, R=128, T=1024, m=4096, nh=32768, C=64, D=32,
             P=32, shuffle=False):
    g = torch.Generator().manual_seed(seed)
    dev = "cuda"
    rows = torch.stack([torch.randperm(m, generator=g)[:R].sort().values
                        for _ in range(N)]).to(torch.int32)
    rval = torch.randn(N, R, generator=g)
    rval[0, :3] = 0.0
    ntrue = T - 40                                      # sentinel padding
    tgt = torch.full((N, T), nh, dtype=torch.int32)
    for n in range(N):
        tgt[n, :ntrue] = torch.randperm(nh, generator=g)[:ntrue].sort().values
    tval = torch.randn(N, T, generator=g)
    tval[:, ntrue:] = 0.0
    tval[1, :9] = 0.0
    if shuffle:                # the bitmap lookup needs no list order
        for n in range(N):
            pm = torch.randperm(ntrue, generator=g)
            tgt[n, :ntrue] = tgt[n, :ntrue][pm]
            tval[n, :ntrue] = tval[n, :ntrue][pm]
    trk = torch.randint(0, nh, (m, C), generator=g, dtype=torch.int32)
    # plant hits: rows track some of their tokens' targets (live + shadow)
    for n in range(0, N, 2):
        for k in range(0, R, 7):
            i = int(rows[n, k])
            trk[i, k % C] = tgt[n, (k * 13) % ntrue]
    return [t.to(dev) for t in (rows, rval, tgt, tval, trk)] + [
        (N, R, T, m, nh, C, D, P)]


@gpu
@pytest.mark.parametrize("step", [7, 40, 101])
def test_kernel_matches_reference(step):
    from seam.kernels import sm_track_cuda
    if not sm_track_cuda.available():
        pytest.skip("sm_track ext")
    rows, rval, tgt, tval, trk, (N, R, T, m, nh, C, D, P) = _problem(step)
    cfg = _tiny(m=m)
    race = sm_rewire.race_args(cfg, step, 3, "a2", micro=1, rank=2)
    z = lambda: torch.zeros(m, C, device="cuda")
    ev_k, ev2_k, ev_r, ev2_r = z(), z(), z(), z()
    res_k = torch.zeros(m, P, dtype=torch.int64, device="cuda")
    res_r = torch.zeros_like(res_k)
    sm_track_cuda.sm_track(rows, rval, tgt, tval, trk, ev_k, ev2_k, res_k, D,
                           nh, race)
    sm_rewire.track_ref(rows, rval, tgt, tval, trk, ev_r, ev2_r, res_r, D,
                        nh, race)
    sc = float(ev_r.abs().max())
    assert sc > 0
    assert float((ev_k - ev_r).abs().max()) <= 1e-5 * sc
    assert float((ev2_k - ev2_r).abs().max()) <= 1e-5 * float(ev2_r.max())
    assert float(ev_r[:, :D].abs().max()) > 0.0          # live evidence
    from seam.kernels.nominate import unpack_reservoir
    ids_k, pr_k = unpack_reservoir(res_k)
    ids_r, pr_r = unpack_reservoir(res_r)
    assert torch.equal(res_k == 0, res_r == 0)
    krel = ((pr_k.abs() - pr_r.abs()).abs()
            / pr_r.abs().clamp_min(1e-30)).masked_fill(res_r == 0, 0)
    assert float(krel.max()) < 1e-6
    assert float((ids_k == ids_r).float().mean()) > 0.995
    # tracked targets never nominated; no sentinel ids
    rr_ = (ids_k >= 0).any(1).nonzero().squeeze(1)
    hit = (trk[rr_][:, :, None] == ids_k[rr_][:, None, :]).any(1)
    assert not bool((hit & (ids_k[rr_] >= 0)).any())
    assert int(ids_k.max()) < nh
    # deterministic
    res_d = torch.zeros_like(res_k)
    sm_track_cuda.sm_track(rows, rval, tgt, tval, trk, z(), z(), res_d, D,
                           nh, race)
    assert torch.equal(res_k, res_d)


@gpu
@pytest.mark.parametrize("step", [7, 40])
@pytest.mark.parametrize("nh,shuffle", [(32768, False), (32768, True),
                                        (65536, False), (200000, False)])
def test_bitmap_lookup_is_the_hash_lookup(step, nh, shuffle):
    """lookup = 1 (cfg.sm_lookup = bitmap / bitmap-fused): the bitmap + rank
    lookup in the race kernel and the evidence-only kernel for calls
    without the race. The reservoir is bit-identical to the hash path's
    (lookup = 0); the evidence is the same fp32 products added by atomics
    in either path, so it agrees at fp32 rounding of the sums. Above
    65,536 ids lookup = 1 falls back to the hash."""
    from seam.kernels import sm_track_cuda
    if not sm_track_cuda.available():
        pytest.skip("sm_track ext")
    rows, rval, tgt, tval, trk, (N, R, T, m, nh, C, D, P) = _problem(
        step, nh=nh, shuffle=shuffle)
    cfg = _tiny(m=m)
    race = sm_rewire.race_args(cfg, step, 3, "a1", micro=0, rank=1)
    z = lambda: torch.zeros(m, C, device="cuda")

    def run(lookup, with_race):
        ev, ev2 = z(), z()
        res = torch.zeros(m, P, dtype=torch.int64, device="cuda") \
            if with_race else None
        sm_track_cuda.sm_track(rows, rval, tgt, tval, trk, ev, ev2, res, D,
                               nh, race if with_race else None, lookup)
        return ev, ev2, res

    def close(a, b):
        return float((a - b).abs().max()) <= 2e-6 * float(b.abs().max())
    for with_race in (True, False):
        ev0, ev20, res0 = run(0, with_race)
        ev1, ev21, res1 = run(1, with_race)
        assert float(ev0.abs().max()) > 0 and float(ev0[:, D:].abs().max()) > 0
        assert close(ev1, ev0) and close(ev21, ev20), with_race
        # exactly the same slots receive evidence
        assert torch.equal(ev1 != 0, ev0 != 0)
        assert torch.equal(ev21 != 0, ev20 != 0)
        if with_race:
            assert int((res0 != 0).sum()) > 0
            assert torch.equal(res1, res0)
    if not shuffle:           # the torch reference takes any order too, but
        ev_r, ev2_r = z(), z()   # the planted hits make it slow: once
        sm_rewire.track_ref(rows, rval, tgt, tval, trk, ev_r, ev2_r, None, D,
                            nh, None)
        ev1, ev21, _ = run(1, False)
        assert float((ev1 - ev_r).abs().max()) <= 1e-5 * float(ev_r.abs().max())
        assert float((ev21 - ev2_r).abs().max()) <= 1e-5 * float(ev2_r.max())


def test_packs_carry_the_lookup_switch():
    """sm_rewire.packs hands cfg.sm_lookup to the kernel (a 6-tuple pack,
    as older callers build, keeps the hash lookup in accumulate)."""
    cfg = _tiny()
    import types
    blk = types.SimpleNamespace(
        a1_track=1, a1_ev=2, a1_ev2=3, a1_res=4, a2_track=5, a2_ev=6,
        a2_ev2=7, a2_res=8)
    for mode, want in (("search", 0), ("bitmap", 1), ("bitmap-fused", 1)):
        c = types.SimpleNamespace(
            sm_race_every=1, sm_delta=cfg.sm_delta, sm_d2_eff=cfg.sm_d2_eff,
            refresh_every=cfg.refresh_every, sm_lookup=mode)
        pk = sm_rewire.packs(blk, c, 3, 0)
        assert pk["a1"][6] == want and pk["a2"][6] == want
        assert len(pk["a1"]) == 7


@gpu
def test_kernel_per_row_law():
    from seam.kernels import sm_track_cuda
    if not sm_track_cuda.available():
        pytest.skip("sm_track ext")
    g = torch.Generator().manual_seed(9)
    dev = "cuda"
    N, R, T, m, nh, C, D, P = 5, 4, 64, 512, 96, 8, 4, 4
    probe = 300
    rows = torch.stack([torch.cat([torch.tensor([probe]),
                                   torch.randperm(200, generator=g)[:R - 1]])
                        .sort().values for _ in range(N)]).to(torch.int32)
    rval = torch.rand(N, R, generator=g) + 0.2
    tgt = torch.stack([torch.randperm(nh, generator=g)[:T].sort().values
                       for _ in range(N)]).to(torch.int32)
    tval = torch.rand(N, T, generator=g) ** 2 + 0.01
    trk = torch.full((m, C), 10_000, dtype=torch.int32)  # never a target
    rows, rval, tgt, tval, trk = (t.to(dev) for t in
                                  (rows, rval, tgt, tval, trk))
    W = torch.zeros(nh, dtype=torch.float64)
    for n, kp in (rows == probe).nonzero().tolist():
        W.index_add_(0, tgt[n].long().cpu(),
                     (rval[n, kp].abs() * tval[n].abs()).double().cpu())
    cfg = _tiny(m=m)
    base = sm_rewire.race_args(cfg, 0, 0, "a1", 0, 0)
    Tn = 4000
    wins = torch.zeros(nh, dtype=torch.float64)
    for trial in range(Tn):
        args = list(base)
        args[1] = rr.mix32(trial * 7919 + 17)
        res = torch.zeros(m, P, dtype=torch.int64, device=dev)
        sm_track_cuda.sm_track(rows, rval, tgt, tval, trk,
                               torch.zeros(m, C, device=dev),
                               torch.zeros(m, C, device=dev), res, D, nh,
                               args)
        j = (res[probe] & ((1 << 30) - 1)).cpu()
        wins.index_add_(0, j.long(), torch.ones(P, dtype=torch.float64))
    w0 = rr.window(base, torch.tensor([probe]))
    b_of = (rr._tmix(torch.arange(nh) ^ rr._salt(base, w0)) % P).long()
    p = rr.expected_share(W, b_of, P)
    emp = wins / Tn
    sd = (p * (1 - p) / Tn).sqrt()
    zsc = ((emp - p).abs() / sd.clamp_min(1e-9))[W > 0]
    assert float(zsc.max()) < 5.0, float(zsc.max())


def test_race_every_subsamples_micro_batches():
    """sm_race_every = 4: the race (res + args) only on micro-batches 0, 4;
    evidence buffers on every one."""
    model = SeamModel(_tiny(sm_race_every=4))
    b = model.blocks[0]
    try:
        for micro, on in ((0, True), (1, False), (3, False), (4, True)):
            rr.set_micro(micro)
            pk = sm_rewire.packs(b, model.cfg, 5, 0)
            for half in ("a1", "a2"):
                assert (pk[half][3] is not None) == on
                assert (pk[half][5] is not None) == on
                assert pk[half][1] is getattr(b, half + "_ev")
    finally:
        rr.set_micro(0)
