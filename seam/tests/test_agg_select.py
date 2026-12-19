"""kernels/cuda/agg_select.cu: the sort-free SpGEMM + top-k kernels.
agg_bitmap must return sst_fwd's list exactly (ids, zero-sum entries,
threshold ties to the smallest ids) and be bitwise repeatable."""

import math

import pytest
import torch


PAD_ID = 0x7FFFFFFF              # empty output slot of exact_topk_ref


def exact_topk_ref(ids, w, k):
    """The exact primitive in torch (sum per target, the k largest
    fp32-rounded |sum|, ties to the smaller id, ascending output, PAD_ID
    in empty slots): the oracle past sst_fwd's candidate limit."""
    N, U = ids.shape
    idl = ids.to(torch.int64)
    sid, o = idl.sort(dim=1, stable=True)
    sw = w.gather(1, o)
    head = torch.ones_like(sid, dtype=torch.bool)
    head[:, 1:] = sid[:, 1:] != sid[:, :-1]
    grp = head.to(torch.int64).cumsum(1) - 1                  # [N, U]
    y = torch.zeros(N, U, dtype=w.dtype, device=w.device).scatter_add(
        1, grp, sw)
    gid = torch.full((N, U), PAD_ID, dtype=torch.int64, device=w.device)
    gid.scatter_(1, grp, sid)
    key = y.detach().abs().float()
    key = torch.where((gid == PAD_ID) | (key == 0),
                      torch.full_like(key, -1.0), key)
    top = torch.argsort(key, dim=1, descending=True, stable=True)[:, :k]
    ok = key.gather(1, top) >= 0
    oi = torch.where(ok, gid.gather(1, top), torch.full_like(top, PAD_ID))
    oy = torch.where(ok, y.gather(1, top), torch.zeros_like(y[:, :k]))
    oi, o2 = oi.sort(dim=1, stable=True)
    return oi, oy.gather(1, o2)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _exts():
    from seam.kernels import agg_select, sparse_mlp_ext
    a, s = agg_select._load(), sparse_mlp_ext._load()
    if a is None or s is None:
        pytest.skip("CUDA extensions unavailable")
    return a, s


def _inputs(N, S, D, m, NT, seed, zeros=False, ties=False, hubs=True):
    g = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(m, generator=g)[:S]
                       for _ in range(N)]).sort(1).values.int()
    val = torch.randn(N, S, generator=g)
    gain = torch.rand(m, generator=g) + 0.5
    if hubs:
        u = torch.rand(m, D, generator=g)
        a1 = (torch.exp(u * math.log(NT + 1.0)) - 1.0).long().clamp_(0, NT - 1)
    else:
        a1 = torch.randint(0, NT, (m, D), generator=g)
    g1 = torch.randn(m, D, generator=g) * 0.1
    if zeros:        # rows with few live sources (sequence starts)
        live = torch.randint(1, S, (N, 1), generator=g)
        val = val * (torch.rand(N, S, generator=g).argsort(1) < live)
    if ties:         # every contribution is +-1: sums tie exactly
        val = torch.ones(N, S)
        gain = torch.ones(m)
        g1 = torch.where(g1 > 0, 1.0, -1.0)
    return [t.cuda().contiguous() for t in (idx, val, gain, a1.int(), g1)]


SHAPES = [  # N, S, D, m, NT, KO
    (128, 128, 32, 16384, 32768, 1024),
    (128, 128, 32, 16384, 8192, 4096),     # every driven neuron
    (128, 128, 8, 16384, 131072, 64),      # the gate's shape
    (64, 64, 32, 16384, 4096, 512),
    (64, 128, 64, 16384, 32768, 1024),     # U = 8192
]


@cuda
@pytest.mark.parametrize("mode", ["plain", "zeros", "ties"])
@pytest.mark.parametrize("shape", SHAPES)
def test_exact_kernels_match_sst_fwd(shape, mode):
    a, s = _exts()
    N, S, D, m, NT, KO = shape
    A = _inputs(N, S, D, m, NT, 1, zeros=mode == "zeros", ties=mode == "ties")
    one = torch.ones(1, device="cuda")
    eps = 0.0 if mode == "ties" else 1e-6
    oi, ov = s.sst_fwd(*A, None, None, one, KO, NT, eps, True, 0.0)
    xi, xv, _ = a.agg_bitmap(*A, KO, NT, eps, 0, 0, 0, None)
    assert torch.equal(xi, oi)
    scale = ov.abs().max().clamp_min(1e-6)
    assert ((xv - ov).abs().max() / scale) < 1e-5


@cuda
def test_bitwise_repeatable():
    a, _ = _exts()
    N, S, D, m, NT, KO = 256, 128, 32, 16384, 32768, 1024
    A = _inputs(N, S, D, m, NT, 5)
    calls = [lambda: a.agg_bitmap(*A, KO, NT, 1e-6, 0, 0, 0, None)]
    for f in calls:
        x = f()
        for _ in range(5):
            y = f()
            assert torch.equal(x[0], y[0]) and torch.equal(x[1], y[1])


@cuda
@pytest.mark.parametrize("mode", ["plain", "zeros", "ties"])
@pytest.mark.parametrize("shape", SHAPES + [(32, 128, 256, 16384, 32768,
                                            1024)])
def test_bitmap_stream_and_cap(shape, mode):
    """streaming (candidates re-gathered per pass, any fan-out) is the
    register kernel, and so is a table cap below the distinct count (the
    tokens above it are redone with full-size tables)"""
    a, s = _exts()
    N, S, D, m, NT, KO = shape
    A = _inputs(N, S, D, m, NT, 3, zeros=mode == "zeros", ties=mode == "ties")
    one = torch.ones(1, device="cuda")
    eps = 0.0 if mode == "ties" else 1e-6
    U = S * D
    if U <= 16384:
        oi, ov = s.sst_fwd(*A, None, None, one, KO, NT, eps, True, 0.0)
    else:                                   # past sst_fwd: the torch oracle
        idx, val, gain, a1, g1 = A
        ii = idx.long()
        r = (val.pow(2).mean(1, keepdim=True).clamp_min(1e-30) + eps).rsqrt()
        ids = a1[ii].reshape(N, U).long()
        w = (g1[ii] * (val * r * gain[ii])[:, :, None]).reshape(N, U)
        oi, ov = exact_topk_ref(ids, w.double(), KO)
        oi = torch.where(oi == PAD_ID, torch.full_like(oi, NT), oi).int()
        ov = ov.float()
    scale = ov.abs().max().clamp_min(1e-6)
    tg = A[3][A[0].long()].reshape(N, U).sort(1).values
    distinct = 1 + (tg[:, 1:] != tg[:, :-1]).sum(1)
    # the uncapped table (min(U, NT) entries) fits shared memory up to
    # ~20k entries; past that the cap is the largest distinct count
    cap0 = 0 if min(U, NT) <= 16384 else int(distinct.max())
    xi, xv, dn = a.agg_bitmap(*A, KO, NT, eps, 1, 0, cap0, None)
    assert torch.equal(dn.long(), distinct)      # the kernel's own count
    if U <= 16384 or mode == "plain":
        assert torch.equal(xi, oi)
    assert ((xv - ov)[xi == oi].abs().max() / scale) < 1e-5
    # a cap below half the tokens' distinct counts: those tokens are redone
    # by the full-size second launch, and the result is the same rows
    cap = int(distinct.float().median())
    for flags in (0, 1) if U <= 8192 else (1,):
        ci, cv, dn = a.agg_bitmap(*A, KO, NT, eps, flags, 0, cap, None)
        assert torch.equal(ci, xi) and torch.equal(cv, xv)
        assert torch.equal(dn.long(), distinct)


@cuda
def test_drive_sizes_its_tables_from_the_kernel_counts():
    """above U = 4096 drive() caps the bitmap kernel's tables at a little
    over the largest distinct-target count the kernel has reported (a
    running maximum kept on the GPU, read every few calls); the result is
    the sort kernel's list throughout"""
    from seam.kernels import agg_select
    a, s = _exts()
    N, S, D, m, NT, KO = 64, 128, 64, 16384, 32768, 1024
    A = _inputs(N, S, D, m, NT, 5)
    one = torch.ones(1, device="cuda")
    oi, ov = s.sst_fwd(*A, None, None, one, KO, NT, 1e-6, True, 0.0)
    tg = A[3][A[0].long()].reshape(N, S * D).sort(1).values
    dmax = int((1 + (tg[:, 1:] != tg[:, :-1]).sum(1)).max())
    agg_select._CAP.clear()
    for _ in range(20):
        xi, xv = agg_select.drive(("bitmap", 0), *A, KO, NT, 1e-6)
        assert torch.equal(xi, oi)
        assert ((xv - ov).abs().max() / ov.abs().max()) < 1e-5
    cap, _calls, _dn, seen = agg_select._CAP[(S * D, NT)]
    assert seen[-1] == dmax
    assert dmax <= cap < S * D, (dmax, cap)
