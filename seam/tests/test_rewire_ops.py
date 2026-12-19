"""kernels/rewire_ops: small kernels of the between-steps rewiring against
their torch forms."""

import pytest
import torch


def _case(n, P, C, seed, dev):
    g = torch.Generator().manual_seed(seed)
    track = torch.randint(0, 500, (n, C), generator=g, dtype=torch.int32)
    ids = torch.randint(0, 500, (n, P), generator=g, dtype=torch.int32)
    # some nominees certainly tracked, some empty slots (id -1)
    ids[:, 0] = track[:, C - 1]
    if P > 1:
        ids[::3, 1] = -1
    else:
        ids[1::2, 0] = -1
    return ids.to(dev), track.to(dev)


def test_dup_mask_torch_form():
    from seam.kernels.rewire_ops import dup_mask
    ids, track = _case(50, 6, 9, 0, "cpu")
    d = dup_mask(ids, track)
    assert d.dtype == torch.bool and d.shape == ids.shape
    assert d[:, 0].all() and not d[::3, 1].any()
    ref = torch.tensor([[int(i) in set(t.tolist()) for i in row]
                        for row, t in zip(ids, track)])
    assert torch.equal(d, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_dup_mask_kernel_is_the_torch_form(monkeypatch):
    from seam.kernels import rewire_ops
    if rewire_ops.ext() is None:
        pytest.skip(f"rewire_ops unavailable: {rewire_ops._err}")
    for n, P, C, seed in ((4096, 24, 32, 1), (3000, 32, 64, 2), (1, 5, 3, 3),
                          (257, 1, 200, 4)):
        ids, track = _case(n, P, C, seed, "cuda")
        got = rewire_ops.dup_mask(ids, track)
        ref = (ids[:, :, None] == track[:, None, :]).any(-1)
        assert got.dtype == torch.bool and torch.equal(got, ref), (n, P, C)
        assert ref.any() and not ref.all()
        # a row subset (non-contiguous views), as admit_nominees(rows=...)
        rows = torch.arange(0, n, 2, device="cuda")
        got = rewire_ops.dup_mask(ids[rows], track[rows])
        assert torch.equal(got, ref[rows])
    # int64 ids fall back to the torch form
    got = rewire_ops.dup_mask(ids.long(), track)
    assert torch.equal(got, ref)
    monkeypatch.setenv("SEAM_REWIRE_OPS_REF", "1")
    assert rewire_ops.ext() is None
    assert torch.equal(rewire_ops.dup_mask(ids, track), ref)
