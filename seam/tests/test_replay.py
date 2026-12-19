"""kernels/replay.py: a stage replayed from a CUDA-graph recording must
return exactly what the eager stage returns, for torch ops, the repo's
CUDA-extension kernels and its Triton kernels; constants are part of the
key; a stage that cannot be recorded falls back to eager."""

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _fresh():
    from seam.kernels import replay
    replay.reset()
    replay.set_enabled(True)
    return replay


def _chain(x, ids, k):
    """sorts, a scatter, gathers, a cumsum: the bookkeeping's op classes."""
    o = torch.argsort(ids.to(torch.int16), dim=-1, stable=True)
    s = torch.gather(ids, 1, o)
    first = torch.ones_like(s, dtype=torch.bool)
    first[:, 1:] = s[:, 1:] != s[:, :-1]
    col = torch.cumsum(first.to(torch.int32), -1, dtype=torch.int32) - 1
    out = torch.zeros(ids.shape[0], ids.shape[1] + 1, dtype=torch.int32,
                      device=ids.device)
    out.scatter_(1, torch.where(first, col, torch.full_like(
        col, ids.shape[1])).long(), s)
    y = (x.float() * k).sort(-1).values
    return out[:, :-1], y, x.gather(1, o)


@cuda
def test_replay_torch_ops_bitwise():
    replay = _fresh()
    g = torch.Generator().manual_seed(0)
    for i in range(25):
        x = torch.randn(6, 512, generator=g).cuda()
        ids = torch.randint(0, 300, (6, 512), generator=g,
                            dtype=torch.int32).cuda()
        out = replay.call(_chain, (x, ids), (3,))
        ref = _chain(x, ids, 3)
        assert all(torch.equal(a, b) and a.dtype == b.dtype
                   for a, b in zip(out, ref)), i
    assert replay.stats["captures"] >= 1 and not replay.failures()
    # a constant is part of the key, a new shape a new recording
    x = torch.randn(6, 512, generator=g).cuda()
    ids = torch.randint(0, 300, (6, 512), generator=g,
                        dtype=torch.int32).cuda()
    assert torch.equal(replay.call(_chain, (x, ids), (5,))[1],
                       _chain(x, ids, 5)[1])
    x2, i2 = x[:3, :256].contiguous(), ids[:3, :256].contiguous()
    for a, b in zip(replay.call(_chain, (x2, i2), (3,)), _chain(x2, i2, 3)):
        assert torch.equal(a, b)
    # the outputs are the caller's: a later replay does not change them
    keep = replay.call(_chain, (x, ids), (3,))
    snap = [t.clone() for t in keep]
    replay.call(_chain, (torch.randn_like(x), ids.flip(1).contiguous()), (3,))
    assert all(torch.equal(a, b) for a, b in zip(keep, snap))


@cuda
def test_replay_ledgers_bitwise():
    """heads._ledgers (the scan's bookkeeping) at the recipe's widths."""
    replay = _fresh()
    from seam.heads import _ledgers
    B, T, P, Q, nu, m, Nv = 3, 512, 32, 64, 4, 655360, 2048
    g = torch.Generator().manual_seed(1)
    for i in range(12):
        hi = (m, 5000, 64)[i % 3]            # few / many repeated ids
        pool = torch.randint(0, hi, (B, T, P), generator=g,
                             dtype=torch.int32).cuda()
        q = torch.randint(0, hi, (B, T, Q), generator=g,
                          dtype=torch.int32).cuda()
        v = torch.randint(0, hi, (B, T, nu), generator=g,
                          dtype=torch.int32).cuda()
        out = replay.call(_ledgers, (pool, q, v), (T * P, Nv, T, m))
        ref = _ledgers(pool, q, v, T * P, Nv, T, m)
        for a, b in zip(out, ref):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert torch.equal(a, b), i
    assert replay.stats["replays"] >= 12 and not replay.failures()


def _ext_and_triton(key, S, rows):
    """one CUDA-extension kernel (row_topk) and one Triton kernel
    (ledger_rows' row copy), around torch ops."""
    from seam.kernels import ledger_rows, row_topk
    top = row_topk._load().row_topk(key, 16)
    got = ledger_rows.rows_get(S, rows)
    return top, got + 1, got.sum(-1)


@cuda
def test_replay_extension_and_triton_kernels():
    replay = _fresh()
    from seam.kernels import row_topk
    if row_topk._load() is None:
        pytest.skip("row_topk extension unavailable")
    g = torch.Generator().manual_seed(2)
    for i in range(10):
        key = torch.randn(64, 1024, generator=g).cuda()
        S = torch.randint(0, 1000, (4, 300, 128), generator=g,
                          dtype=torch.int32).cuda()
        rows = torch.randint(0, 300, (4, 50), generator=g).cuda()
        out = replay.call(_ext_and_triton, (key, S, rows))
        ref = _ext_and_triton(key, S, rows)
        assert all(torch.equal(a, b) for a, b in zip(out, ref)), i
    assert replay.stats["replays"] >= 10 and not replay.failures()


def _syncs(x):
    n = int(x.sum().item()) % 3            # a host sync: not recordable
    return x + n


@cuda
def test_replay_falls_back_when_not_recordable():
    replay = _fresh()
    x = torch.ones(4, 4, device="cuda")
    with pytest.warns(UserWarning):
        out = replay.call(_syncs, (x,))
    assert torch.equal(out, _syncs(x))
    assert "_syncs" in replay.failures()
    assert torch.equal(replay.call(_syncs, (x * 2,)), _syncs(x * 2))
    # the device is still usable, and other stages still record
    y = torch.randn(8, 64, device="cuda")
    ids = torch.randint(0, 9, (8, 64), dtype=torch.int32, device="cuda")
    for a, b in zip(replay.call(_chain, (y, ids), (2,)), _chain(y, ids, 2)):
        assert torch.equal(a, b)


_K = [2.0]


def _reads_host_scalar(x):
    return x * _K[0]


@cuda
def test_replay_bakes_host_scalars_unless_in_consts():
    """The documented hazard: a host scalar a stage reads by itself (a
    step counter, a seed) is frozen at its recording-time value; passed
    through `consts` it is part of the key."""
    replay = _fresh()
    x = torch.arange(8.0, device="cuda")
    _K[0] = 2.0
    assert torch.equal(replay.call(_reads_host_scalar, (x,)), x * 2)
    _K[0] = 3.0
    try:
        assert torch.equal(replay.call(_reads_host_scalar, (x,)), x * 2)
        f = _chain
        y = torch.randn(4, 64, device="cuda")
        ids = torch.randint(0, 9, (4, 64), dtype=torch.int32, device="cuda")
        a = replay.call(f, (y, ids), (2,))[1]
        b = replay.call(f, (y, ids), (3,))[1]
        assert torch.equal(a, (y * 2).sort(-1).values)
        assert torch.equal(b, (y * 3).sort(-1).values)
    finally:
        _K[0] = 2.0


@cuda
def test_replay_off_is_eager():
    replay = _fresh()
    replay.set_enabled(False)
    try:
        x = torch.randn(4, 64, device="cuda")
        ids = torch.randint(0, 9, (4, 64), dtype=torch.int32, device="cuda")
        n = replay.stats["captures"]
        replay.call(_chain, (x, ids), (2,))
        assert replay.stats["captures"] == n
    finally:
        replay.set_enabled(True)


def _scan_inputs(seed, B=2, T=256, kq=12, kk=8, nu=3, G=4, m=400):
    """valid inputs of the channel-split scan (as tests/test_heads.py)."""
    from seam.attention import _slot_ids, _slot_ids_pair, build_ledger
    g = torch.Generator().manual_seed(seed)
    dev = "cuda"
    kid = torch.stack([torch.stack([
        torch.randperm(m, generator=g)[:kk].sort().values for _ in range(T)])
        for _ in range(B)]).int().to(dev)
    qid = torch.randint(0, m, (B, T, kq), generator=g).int().to(dev)
    src = kid[:, torch.randint(0, T, (T,), generator=g).to(dev)]
    qid[..., : kk // 2] = src[..., : kk // 2]
    qch = torch.randint(0, G, (B, T, kq), generator=g).int().to(dev)
    vid = torch.stack([torch.stack([
        torch.randperm(m, generator=g)[:nu] for _ in range(T)])
        for _ in range(B)]).int().to(dev)
    kc = torch.randn(B, T, kk, generator=g).to(dev).requires_grad_()
    qc = torch.randn(B, T, kq, generator=g).to(dev).requires_grad_()
    vc = torch.randn(B, T, nu, generator=g).to(dev).requires_grad_()
    rho = (torch.rand(B, T, generator=g) * 0.02 + 0.975).to(dev) \
        .requires_grad_()
    Nk, Nv = T * kk, T * nu
    cand_k, tau_k = build_ledger(kid, Nk, T, m)
    ksid, qsid = _slot_ids_pair(cand_k, tau_k, kid, qid, m, T)
    cand_v, tau_v = build_ledger(vid, Nv, T, m)
    vsid = _slot_ids(cand_v, tau_v, vid, m, T)
    w = torch.randn(B, T, G, Nv, generator=g).to(dev)
    return (qsid, qc, qch, ksid, kc, vsid, vc, Nk, Nv, kq, kk, nu, rho, 128,
            16, 0.0, G), (qc, kc, vc, rho), w


@cuda
def test_replay_function_scan_forward_and_backward(monkeypatch):
    """replay.apply on the channel-split scan (a custom autograd Function
    with torch glue around extension, Triton and compiled kernels): the
    forward output and the gradients equal the eager Function's, also
    when several forwards run before their backwards (every layer of a
    model replays the same two recordings)."""
    replay = _fresh()
    from seam import heads
    from seam.kernels import kv_chan_cuda
    if not kv_chan_cuda.available():
        pytest.skip("kv_chan extension unavailable")
    # the eager reference first, whatever the environment says
    monkeypatch.delenv("SEAM_REPLAY_SCAN", raising=False)
    monkeypatch.delenv("SEAM_REPLAY_DECAY", raising=False)
    sets = [_scan_inputs(s) for s in range(4)]
    ref = []
    for args, leaves, w in sets:
        Z = heads.chan_scan(*args)
        ref.append((Z.detach().clone(),
                    torch.autograd.grad((Z * w).sum(), leaves)))
    monkeypatch.setenv("SEAM_REPLAY_SCAN", "1")
    for rounds in range(2):
        zs = [heads.chan_scan(*args) for args, _, _ in sets]   # forwards
        for i in (2, 0, 3, 1):                                 # backwards
            _, leaves, w = sets[i]
            Zr, gr = ref[i]
            assert torch.allclose(zs[i], Zr, atol=1e-5, rtol=1e-5), \
                (i, (zs[i] - Zr).abs().max())
            gc = torch.autograd.grad((zs[i] * w).sum(), leaves)
            for a, b, n in zip(gr, gc, ("qc", "kc", "vc", "rho")):
                assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), \
                    (i, n, (a - b).abs().max())
    assert not replay.failures(), replay.failures()
    # one forward, one backward; the eager reference runs above recorded
    # the scan's first boundary (kv_chan_cuda._boundary0) once more
    assert replay.stats["captures"] == 3


@cuda
def test_replay_compiled_decay_terms_bitwise_and_grads():
    """replay.compiled on a plain differentiable torch stage (the scan's
    decay terms, whose forward bits feed bit-quantized eviction ranks):
    forward values equal eager bit for bit, gradients at rounding, with
    the backwards interleaved across calls."""
    replay = _fresh()
    from seam import heads
    from seam.attention import _kv_sparse_decay
    fn = replay.compiled(heads._decay_terms)
    B, T, C = 4, 256, 128
    g = torch.Generator().manual_seed(3)
    calls = []
    for i in range(8):
        rho = (torch.rand(B, T, generator=g) * 0.02 + 0.975).cuda() \
            .requires_grad_()
        out = fn(rho, B, T, C)
        ref = _kv_sparse_decay(rho, B, T, C, rho.device, False)[1:]
        for a, b in zip(out, ref):
            assert a.dtype == b.dtype and torch.equal(a, b), i
        ws = [torch.randn(o.shape, generator=g).cuda() for o in ref]
        calls.append((rho, out, ref, ws))
    for rho, out, ref, ws in reversed(calls):
        ga = torch.autograd.grad(
            sum((o * w).sum() for o, w in zip(out, ws)), rho)[0]
        gb = torch.autograd.grad(
            sum((o * w).sum() for o, w in zip(ref, ws)), rho)[0]
        assert torch.allclose(ga, gb, rtol=1e-4, atol=1e-6), \
            (ga - gb).abs().max()
    assert not replay.failures(), replay.failures()
    assert replay.stats["replays"] >= 14
