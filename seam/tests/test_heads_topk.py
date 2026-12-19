"""The fused head kernels' top-k (kernels/cuda/topk_select.cuh). Its two
candidate-bounding switches, the query kernel's slice rotation (Q_ROT) and
the threshold refinement (TOPK_REFINE), only bound the candidate set: the
refined path must equal a stable sort on every kind of row, and the query
and positional kernels must emit exactly what their reference builds
(-DQ_ROT=0 -DTOPK_REFINE=0) emit, with the same gradients."""

import hashlib
import os

import pytest
import torch

from seam import heads

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _variant(mod, defines):
    """The extension `mod` built with -D defines, under its own name."""
    from torch.utils.cpp_extension import load
    import seam.kernels as kern
    here = os.path.join(os.path.dirname(kern.__file__), "cuda")
    tag = hashlib.sha1((mod + str(sorted(defines))).encode()).hexdigest()[:10]
    bd = os.path.join(here, ".torch_ext_build", "tv_" + tag)
    os.makedirs(bd, exist_ok=True)
    return load(name="tv_" + tag, sources=[os.path.join(here, mod + ".cu")],
                extra_cuda_cflags=["-O3"] + ["-D" + d for d in defines],
                extra_include_paths=[here], build_directory=bd,
                verbose=False)


@cuda
@pytest.mark.parametrize("refine", [1, 96])
def test_row_topk_refined_matches_stable_sort(refine):
    """block_topk with the refinement on (always / above 96 candidates):
    the first k of a stable descending sort, in index order. "corr" rows
    put the large keys in few of the striped slices, so several times k
    entries pass the slice-maximum threshold (the head kernels' case)."""
    ext = _variant("row_topk", ["ROW_TOPK_REFINE=%d" % refine])
    for W in (300, 512, 4096, 4608, 8192):
        for kind in ("rand", "corr", "corr-ties", "inval", "ties", "zeros",
                     "bf16"):
            torch.manual_seed(W)
            key = torch.randn(257, W, device="cuda").abs()
            if kind.startswith("corr"):
                sl = torch.randn(257, 256, device="cuda").abs().pow(4)
                key = key * sl.repeat(1, W // 256 + 1)[:, :W]
                if kind == "corr-ties":
                    key = (key * 2).round() / 2
            if kind == "inval":
                key[:, ::7] = -1.0
            if kind == "ties":
                key = (key * 4).round() / 4
            if kind == "zeros":
                key[:128] = 0
                key[128:, 5:] = -1
            if kind == "bf16":
                key = key.bfloat16()
            key = key.contiguous()
            for k in (1, 64, 256):
                got = ext.row_topk(key, k)
                ref = key.float().sort(dim=-1, descending=True, stable=True) \
                    .indices[..., :k].sort(-1).values
                assert torch.equal(got, ref), (W, kind, k)


def _q_problem(kind):
    B, T, P, D, G, m_core, mh = 2, 48, 32, 16, 9, 20000, 6000
    torch.manual_seed(3)
    wq_adj = torch.randint(0, m_core, (m_core, D), device="cuda",
                           dtype=torch.int32)
    wq_adj[:, :2] = torch.randint(0, 30, (m_core, 2), device="cuda",
                                  dtype=torch.int32)
    wq_g = torch.randn(m_core, D, device="cuda")
    A = torch.randn(G, G, device="cuda")
    core = torch.randint(0, m_core, (B, T, P), device="cuda")
    ch = torch.randint(0, G, (B, T, P), device="cuda")
    pid = torch.where(ch == 0, core, m_core + (ch - 1) * mh + core % mh)
    pid = pid.sort(-1).values.int()
    pc = torch.randn(B, T, P, device="cuda")
    if kind == "heavy":            # a few runs dominate every channel
        pc = pc * pc.abs().pow(3)
    if kind == "ties":             # many equal keys around the Q-th
        pc = (pc * 2).round() / 2
        wq_g = (wq_g * 2).round() / 2
        A = A.round()
    if kind == "zeros":            # all-zero keys: the radix fallback
        pc[0] = 0
    return (pid, pc.requires_grad_(), wq_adj, wq_g.requires_grad_(),
            A.requires_grad_(), m_core, mh)


@cuda
@pytest.mark.parametrize("key16", [False, True])
@pytest.mark.parametrize("kind", ["rand", "heavy", "ties", "zeros"])
def test_queries_topk_switches_keep_the_selection(monkeypatch, kind, key16):
    """kernels/q_heads at the recipe's shape (32 pool entries x 16 targets,
    9 channels, top 64 of 4,608, floor 2): the default build against the
    reference build: outputs bit for bit, gradients at rounding."""
    from seam.kernels import q_heads as qf
    if not qf.available():
        pytest.skip("q_heads extension unavailable")
    ref = _variant("q_heads", ["Q_ROT=0", "TOPK_REFINE=0"])
    pid, pc, wq_adj, wq_g, A, m_core, mh = _q_problem(kind)
    res = []
    for ext in (None, ref):
        with monkeypatch.context() as mp:
            if ext is not None:
                mp.setattr(qf, "_ext", ext)
            r = qf.head_queries_fused(pid, pc, wq_adj, wq_g, A, m_core, mh,
                                      64, 2, key16)
            torch.manual_seed(1)
            g = torch.randn_like(r[1])
            d = torch.autograd.grad((r[1] * g).sum(), [pc, wq_g, A])
            res.append(tuple(r) + tuple(d))
    for a, b in zip(res[0][:3], res[1][:3]):
        assert torch.equal(a, b)
    # (W_Q's gradient is index_added by atomics: not bit-reproducible)
    for a, b in zip(res[0][3:], res[1][3:]):
        assert torch.allclose(a, b, rtol=1e-6, atol=1e-7)
    # and against the torch path (ids and channels exact)
    r0 = heads.head_queries(pid, pc, wq_adj, wq_g, A, m_core, 64, 2, mh,
                            key16)
    if kind in ("rand", "heavy"):      # no exact ties: the same selection
        assert torch.equal(r0[0], res[0][0])
        assert torch.equal(r0[2], res[0][2])


@cuda
@pytest.mark.parametrize("key16", [False, True])
@pytest.mark.parametrize("kind", ["rand", "heavy", "ties", "zeros"])
def test_positional_topk_switches_keep_the_selection(monkeypatch, kind,
                                                     key16):
    """kernels/pos_heads at the recipe's shape (32 features x 32 positions,
    8 heads, top 64 of 8,192): the default build against the reference
    build and against one that refines every token: outputs bit for bit,
    gradients at rounding."""
    from seam.kernels import pos_heads as pf
    if not pf.available():
        pytest.skip("pos_heads extension unavailable")
    ref = _variant("pos_heads", ["TOPK_REFINE=0"])
    rot = _variant("pos_heads", ["TOPK_REFINE=1"])
    torch.manual_seed(5)
    B, T, Kc, pos_k, S, nh, m_core, mh, k_out = 2, 96, 64, 32, 32, 8, \
        20000, 6000, 64
    core = torch.randint(0, m_core, (B, T, Kc), device="cuda",
                         dtype=torch.int32)
    core[..., :6] = torch.randint(0, 40, (B, T, 6), device="cuda",
                                  dtype=torch.int32)
    core = core.sort(-1).values
    xh = torch.randn(B, T, Kc, device="cuda")
    w = torch.randn(nh, S, device="cuda") * 0.3
    if kind == "heavy":
        xh = xh * xh.abs().pow(3)
    if kind == "ties":
        xh = (xh * 2).round() / 2
        w = (w * 4).round() / 4
    if kind == "zeros":
        xh[0] = 0
    xh.requires_grad_()
    w.requires_grad_()
    res = []
    for ext in (None, ref, rot):
        with monkeypatch.context() as mp:
            if ext is not None:
                mp.setattr(pf, "_ext", ext)
            pid, pv = heads._pos_window_inputs(core, xh, pos_k)
            i1, v1 = pf.positional_fused(pid, pv, w, m_core, mh, k_out,
                                         key16)
            torch.manual_seed(1)
            g = torch.randn_like(v1)
            d = torch.autograd.grad((v1 * g).sum(), [xh, w])
            res.append((i1, v1) + tuple(d))
    for other in res[1:]:
        for a, b in zip(res[0][:2], other[:2]):
            assert torch.equal(a, b)
        for a, b in zip(res[0][2:], other[2:]):
            assert torch.allclose(a, b, rtol=1e-6, atol=1e-7)
