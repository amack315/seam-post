"""Fused factorized head queries (cuda/q_heads.cu): heads.head_queries'
dedupe path for one token per CTA (W_Q target gather, target sort,
per-channel run sums, the per-channel floor, top-Q, emission) and its
backward.

`head_queries_fused(pool_id, pool_c, wq_adj, wq_g, A, m_core, m_head, Q,
floor, key16)` -> (q_ids int64, q_c fp32, q_ch int32), each [B, T, Q], in
the same (candidate index) order as heads.head_queries. Same selection
and values up to the run sums' order (fp32 here in a fixed order, by
atomics there) and ties (lowest candidate, as row_topk). Gradients flow
to pool_c, wq_g (dense [m_core, D], added in the kernel by atomics, as the
torch path's index_select backward adds them; SEAM_Q_BWD_INDEX_ADD=1: the
per-entry gradients out and index_add_) and A. `available()` is False without nvcc.

vmap (cfg.head_vmap, heads.build_vmap; [n_h, m_core] int32): the target
(j, g' > 0) reads slot sigma_{g'-1}(j) of channel g' and exists where that
slot does, and a fourth output carries the targets unmapped, packed with
m_head = m_core (the W_Q evidence's ids): heads.head_queries(vmap=...)'s
outputs, the same relation as without a map (q_fwd_vm; the backward needs
no map). SEAM_VMAP_REF=1 makes heads.head_attention take the torch path
under a map (the reference); without a map the kernel is unchanged
(q_fwd2).
"""

from __future__ import annotations

import os

import torch

_ext = None
_err: Exception | None = None


def _load():
    global _ext, _err
    if os.environ.get("SEAM_DISABLE_Q_FUSED"):
        return None
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_q_heads",
                    sources=[os.path.join(d, "q_heads.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _err = e
    return _ext


def available() -> bool:
    return torch.cuda.is_available() and _load() is not None


def usable(x, P, D, G, Q, floor) -> bool:
    """Whether the fused kernel takes a call on x's device."""
    return (x.is_cuda and P * D <= 512 and G <= 16 and P <= 64
            and Q <= min(256, G * P * D) and floor <= 4 and available())


class _QFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, pool_id, pool_c, wq_adj, wq_g, A, m_core, mh, Q, floor,
                key16, out16=False, vmt=None):
        end_bit = max(1, int(m_core).bit_length())
        pid = pool_id.int().contiguous()
        pc = pool_c.contiguous()
        wqf = wq_g.detach().float().contiguous()
        Af = A.detach().float().contiguous()
        if vmt is None:
            q_ids, q_c, q_ch, osel, rof = _load().q_fwd2(
                pid, pc, wq_adj.int().contiguous(), wqf, Af, end_bit,
                int(m_core), int(mh), int(Q), int(floor), bool(key16),
                bool(out16))
        else:
            q_ids, q_c, q_ch, osel, rof, q_raw = _load().q_fwd_vm(
                pid, pc, wq_adj.int().contiguous(), wqf, Af, vmt, end_bit,
                int(m_core), int(mh), int(Q), int(floor), bool(key16),
                bool(out16))
        ctx.save_for_backward(pid, pc, wqf, Af, rof, osel)
        ctx.meta = (int(m_core), int(mh), wq_g.dtype, A.dtype, pool_c.dtype)
        if vmt is None:
            ctx.mark_non_differentiable(q_ids, q_ch)
            return q_ids, q_c, q_ch
        ctx.mark_non_differentiable(q_ids, q_ch, q_raw)
        return q_ids, q_c, q_ch, q_raw

    @staticmethod
    def backward(ctx, _dids, dq, _dch, _draw=None):
        pid, pc, wqf, Af, rof, osel = ctx.saved_tensors
        mc, mh, wdt, adt, cdt = ctx.meta
        if os.environ.get("SEAM_Q_BWD_INDEX_ADD"):
            # the per-entry gradients out, then index_add_ (the reference)
            dwg, dpc, dA = _load().q_bwd(pid, pc, wqf, Af, rof, osel,
                                         dq.float().contiguous(), mc, mh)
            D = wqf.shape[1]
            p64 = pid.long()
            row = torch.where(p64 < mc, p64, (p64 - mc).clamp_min(0) % mh)
            dwq = torch.zeros_like(wqf).index_add_(0, row.reshape(-1),
                                                    dwg.reshape(-1, D))
        else:
            # added into the [m, D] table in the kernel (atomics, as
            # index_add_'s: neither path sums in a fixed order)
            # dq in the coefficients' dtype (bf16 under out16: its values
            # are what the fp32 path's cast backward hands on)
            dwq, dpc, dA = _load().q_bwd_scatter(
                pid, pc, wqf, Af, rof, osel, dq.contiguous(), mc, mh)
        G = Af.shape[0]
        return (None, dpc.to(cdt), None, dwq.to(wdt), dA.view(G, G).to(adt),
                None, None, None, None, None, None, None)


def head_queries_fused(pool_id, pool_c, wq_adj, wq_g, A, m_core, m_head, Q,
                       floor, key16=False, out_dtype=None, vmap=None):
    """out_dtype bfloat16: the coefficients come out as bf16 (the fp32
    values rounded as .to(bfloat16) rounds them, no separate cast and no
    cast node in the graph); SEAM_Q_OUT32=1 keeps fp32. vmap: see the
    module docstring (four outputs instead of three)."""
    out16 = (out_dtype == torch.bfloat16
             and not os.environ.get("SEAM_Q_OUT32"))
    if vmap is None:
        return _QFn.apply(pool_id, pool_c, wq_adj, wq_g, A, m_core, m_head,
                          Q, floor, key16, out16)
    from seam.kernels.pos_heads import vmap_t
    return _QFn.apply(pool_id, pool_c, wq_adj, wq_g, A, m_core, m_head, Q,
                      floor, key16, out16, vmap_t(vmap))
