"""kernels/rows_io: cat / put of the same rows of several tables in one
launch equal torch.cat of the gathers and the per-table index_put, byte
for byte, for every dtype and row width the rewiring refreshes use."""

import pytest
import torch

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.int64,
                                   torch.float16, torch.uint8, torch.bool])
@pytest.mark.parametrize("C", [64, 24, 3, 1])
def test_rows_io_is_the_torch_ops(monkeypatch, dtype, C):
    from seam.kernels import rows_io
    if rows_io._load() is None:
        pytest.skip(f"rows_io ext: {rows_io._err!r}")
    g = torch.Generator().manual_seed(C)
    L, m = 24, 5000
    mk = lambda: (torch.randint(0, 100, (m, C), generator=g)
                  .to(dtype).cuda())
    tabs = [mk() for _ in range(L)]
    rows = torch.randperm(m, generator=g)[:777].cuda()
    ref = torch.cat([t[rows] for t in tabs])
    out = rows_io.cat(tabs, rows)
    assert out.dtype == ref.dtype and torch.equal(out, ref)
    src = torch.randint(0, 100, ref.shape, generator=g).to(dtype).cuda()
    t_ref = [t.clone() for t in tabs]
    monkeypatch.setenv("SEAM_ROWS_IO_REF", "1")
    rows_io.put(t_ref, rows, src)
    monkeypatch.delenv("SEAM_ROWS_IO_REF")
    rows_io.put(tabs, rows, src)
    for a, b in zip(tabs, t_ref):
        assert torch.equal(a, b)


@gpu
def test_zero_at_is_the_per_layer_scatter(monkeypatch):
    from seam.kernels import rows_io
    if rows_io._load() is None:
        pytest.skip(f"rows_io ext: {rows_io._err!r}")
    g = torch.Generator().manual_seed(1)
    L, m, D = 24, 4000, 32
    tabs = [torch.randn(m, D, generator=g).cuda() for _ in range(L)]
    rows = torch.randperm(m, generator=g)[:300].cuda()
    nr = rows.numel()
    sr = torch.randperm(L * nr, generator=g)[:900].sort().values.cuda()
    drop = torch.randint(0, D, (L * nr,), generator=g).cuda()
    ref = [t.clone() for t in tabs]
    z0 = sum(int((t == 0).sum()) for t in tabs)
    monkeypatch.setenv("SEAM_ROWS_IO_REF", "1")
    rows_io.zero_at(ref, rows, sr, drop)
    monkeypatch.delenv("SEAM_ROWS_IO_REF")
    rows_io.zero_at(tabs, rows, sr, drop)
    n0 = 0
    for a, b in zip(tabs, ref):
        assert torch.equal(a, b)
        n0 += int((a == 0).sum())
    assert n0 - z0 <= 900 and n0 > z0


@gpu
def test_tier_row_helpers_are_the_index_ops():
    """train/tiers.py: _rows_flat / _zero_rows (rows_io) against the
    per-table index_select / index_fill_ they replace."""
    from train import tiers
    g = torch.Generator().manual_seed(2)
    grads = [torch.randn(3000, 32, generator=g).cuda() for _ in range(6)]
    rows = torch.randperm(3000, generator=g)[:400].cuda()
    flat = tiers._rows_flat(grads, rows)
    ref = torch.cat([x.index_select(0, rows) for x in grads])
    assert torch.equal(flat, ref)
    views = list(flat.view(len(grads), rows.numel(), -1))
    for v, x in zip(views, grads):
        assert torch.equal(v, x.index_select(0, rows))
    want = [x.clone().index_fill_(0, rows, 0) for x in grads]
    tiers._zero_rows(grads, rows)
    for a, b in zip(grads, want):
        assert torch.equal(a, b)
    # mixed shapes: the per-table ops
    mixed = [torch.randn(3000, 32).cuda(), torch.randn(3000, 16).cuda()]
    assert tiers._rows_flat(mixed, rows) is None
    w2 = [x.clone().index_fill_(0, rows, 0) for x in mixed]
    tiers._zero_rows(mixed, rows)
    for a, b in zip(mixed, w2):
        assert torch.equal(a, b)
