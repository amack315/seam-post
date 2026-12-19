"""kernels/gated_sparse_mlp glue: _sq_mean is valf.pow(2).mean(1) to the
bit; _f32_gain is gain.float() after any write to the gain."""

import pytest
import torch

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@gpu
@pytest.mark.parametrize("K", [128, 64, 96])
def test_sq_mean_is_torch(K):
    from seam.kernels import gated_sparse_mlp as G
    g = torch.Generator(device="cuda").manual_seed(K)
    x = torch.randn(4096, K, generator=g, device="cuda") \
        * torch.rand(4096, 1, generator=g, device="cuda") * 5
    x[0] = 0.0
    a = G._sq_mean(x)
    b = x.pow(2).mean(1, keepdim=True)
    assert a.shape == b.shape
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))


@gpu
def test_f32_gain_is_not_cached_across_data_writes():
    """The gain copy must follow every write to the parameter, including
    the optimizers' .data / foreach writes that leave the version counter
    alone (the 630fc4a cache missed them)."""
    from seam.kernels import gated_sparse_mlp as G
    p = torch.nn.Parameter(torch.randn(5000, device="cuda").bfloat16())
    a = G._f32_gain(p.detach())
    assert torch.equal(a, p.detach().float())
    p.data.add_(1.0)                                    # no version bump
    torch._foreach_copy_([p.data], [p.data * 2])
    b = G._f32_gain(p.detach())
    assert torch.equal(b, p.detach().float())


def test_nom_stats_is_the_unique_count_form():
    """model._nom_stats (one read-back) gives the numbers of the masked
    select + unique + topk form it replaced."""
    from seam.model import _nom_stats
    g = torch.Generator().manual_seed(3)
    for hub in (0, 1, 40):
        nid = torch.randint(-1, 300, (200, 24), generator=g)
        if hub:
            nid[:, :hub // 8 + 1] = 7
        v = nid[nid >= 0]
        _, cnt = v.unique(return_counts=True)
        ref = {"n": int(v.numel()),
               "uniq_frac": round(cnt.numel() / v.numel(), 4),
               "top16_share": round(float(
                   cnt.topk(min(16, cnt.numel())).values.sum())
                   / v.numel(), 4)}
        assert _nom_stats(nid) == ref
    assert _nom_stats(torch.full((5, 3), -1)) is None
