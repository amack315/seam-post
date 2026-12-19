"""Stream primitives: the RMSNorm gain lookup's custom backward, and the
selection tie-break rules."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from conftest import gains, make_stream, tiny_cfg
from seam.sparse import _GainGather, rms_normalize, select_topk, topk_dense

CUDA = torch.cuda.is_available()


def test_gain_gather_matches_f_embedding_forward_and_backward():
    """_GainGather replaces F.embedding for speed only — the values and the
    accumulated [m] gradient must be the same."""
    cfg = tiny_cfg()
    idx, _ = make_stream(cfg, B=3)
    gr = torch.randn(3, cfg.T, cfg.K, dtype=torch.float64)

    a = torch.ones(cfg.m, dtype=torch.float64, requires_grad=True)
    ga = _GainGather.apply(idx, a)
    (ga * gr).sum().backward()

    b = torch.ones(cfg.m, dtype=torch.float64, requires_grad=True)
    gb = F.embedding(idx.long(), b.unsqueeze(1)).squeeze(-1)
    (gb * gr).sum().backward()

    assert torch.equal(ga, gb)
    assert torch.allclose(a.grad, b.grad, atol=1e-12)
    # the gradient really is the per-feature occurrence-weighted sum
    want = torch.zeros(cfg.m, dtype=torch.float64).scatter_add_(
        0, idx.reshape(-1).long(), gr.reshape(-1))
    assert torch.allclose(a.grad, want, atol=1e-12)


def test_rms_normalize_grads_match_a_plain_indexing_reference():
    cfg = tiny_cfg()
    idx, val = make_stream(cfg, B=2)
    outs = []
    for use_ref in (False, True):
        v = val.clone().requires_grad_(True)
        g = (gains(cfg) * 1.3).requires_grad_(True)
        if use_ref:
            acc = torch.float64
            x = v.to(acc)
            ms = x.pow(2).mean(-1, keepdim=True)
            out = (x * torch.rsqrt(ms) * g.to(acc)[idx.long()]).to(v.dtype)
        else:
            out = rms_normalize(idx, v, g, 0.0)
        out.sum().backward()
        outs.append((out, v.grad, g.grad))
    assert torch.allclose(outs[0][0], outs[1][0], atol=1e-13)
    assert torch.allclose(outs[0][1], outs[1][1], atol=1e-13)
    assert torch.allclose(outs[0][2], outs[1][2], atol=1e-12)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_gain_gradient_is_run_to_run_reproducible():
    """The property every equivalence test here rests on: same inputs, same
    bits, same device. This test caught `scatter_add` (37x faster, reruns differ
    by ~2e-6) on its first run and is the reason the reduction is a bincount.
    Also pins that a bincount reduction is what F.embedding's backward computes.
    """
    torch.manual_seed(0)
    m, B, T, K = 32768, 8, 256, 128
    idx = torch.randint(0, m, (B, T, K), device="cuda", dtype=torch.int32)
    gr = torch.randn(B, T, K, device="cuda")
    grads = []
    for _ in range(3):
        g = torch.ones(m, device="cuda", requires_grad=True)
        (_GainGather.apply(idx, g) * gr).sum().backward()
        grads.append(g.grad.clone())
    assert torch.equal(grads[0], grads[1])
    assert torch.equal(grads[0], grads[2])
    ref = torch.ones(m, device="cuda", requires_grad=True)
    (F.embedding(idx.long(), ref.unsqueeze(1)).squeeze(-1) * gr).sum().backward()
    assert torch.allclose(grads[0], ref.grad, atol=1e-4)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_gain_gradient_equals_the_bincount_reduction_bit_for_bit(device):
    """The reduction is an fp64 index_add_ (no host round trip: CUDA
    bincount reads the ids' min and max back to size its output). It must
    be the same bits as the bincount(fp64 weights) it replaced: fp64 sums
    of fp32-valued weights are exact, so the order of the atomics cannot
    show. Hub features (thousands of hits) and int32 / int64 ids."""
    torch.manual_seed(1)
    m, B, T, K = (655360, 8, 1024, 128) if device == "cuda" \
        else (4096, 2, 64, 32)
    for idt in (torch.int32, torch.int64):
        idx = torch.randint(0, m, (B, T, K), device=device, dtype=idt)
        idx[:, :, :8] = torch.randint(0, 64, (B, T, 8), device=device,
                                      dtype=idt)
        gr = torch.randn(B, T, K, device=device) \
            * torch.randint(-6, 6, (B, T, K), device=device).float().exp2()
        gr[:, :, 5] = 0
        g = torch.ones(m, device=device, requires_grad=True)
        (_GainGather.apply(idx, g) * gr).sum().backward()
        want = torch.bincount(idx.reshape(-1).long(),
                              weights=gr.reshape(-1).double(),
                              minlength=m).to(gr.dtype)
        assert torch.equal(g.grad, want)


def test_select_topk_normative_tiebreak():
    """Ties resolve feature-ascending; dead slots never win."""
    feat = torch.tensor([[7, 3, 9, 1]], dtype=torch.int32)
    val = torch.tensor([[1.0, -1.0, 1.0, 1.0]], dtype=torch.float64)
    f, v = select_topk(feat, val, 2, 16)
    assert f.tolist() == [[1, 3]], f.tolist()      # |v| all equal -> lowest feats
    dead = torch.tensor([[False, True, False, True]])
    f2, _ = select_topk(feat, val, 2, 16, dead)
    assert f2.tolist() == [[7, 9]]


def test_topk_dense_matches_select_topk_on_the_same_candidates():
    cfg = tiny_cfg()
    torch.manual_seed(2)
    dense = torch.randn(2, cfg.m, dtype=torch.float64)
    di, dv = topk_dense(dense, cfg.K)
    feat = torch.arange(cfg.m, dtype=torch.int32).expand(2, cfg.m)
    si, sv = select_topk(feat, dense, cfg.K, cfg.m)
    assert torch.equal(di, si)
    assert torch.equal(dv, sv)


def test_sort_key_tiebreak_survives_wide_m():
    """BUG FIX: at m > 2^16 the fixed shift-17 packing let the
    feature field's top bits overlap the magnitude bits — exact-|v| ties
    could resolve in non-normative order. Two features, identical |v|:
    the LOWER feature id must win at every m."""
    import torch
    from seam.sparse import select_topk
    for m in (1 << 16, 1 << 18, 1 << 20):
        f_hi, f_lo = m - 2, 3
        feat = torch.tensor([[f_hi, f_lo]], dtype=torch.int32)
        val = torch.tensor([[0.25, 0.25]])
        fi, fv = select_topk(feat, val, 1, m)
        assert int(fi[0, 0]) == f_lo, (m, fi)
        # and magnitude still dominates the feature field
        val2 = torch.tensor([[0.2500001, 0.25]])
        fi2, _ = select_topk(feat, val2, 1, m)
        assert int(fi2[0, 0]) == f_hi, (m, fi2)
