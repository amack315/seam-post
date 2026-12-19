"""heads.decode_mix fused per token (cuda/decode_mix.cu): one launch
forward and one backward (plus the W_out gradient's sum over tokens)
instead of the torch.compile'd stage's ~17 launches and its host-side
wrapper per layer.

`decode_mix_fused(zz, vsel, cand_v, w_out, m_core, out_kc, k_out, m_head,
key16)` -> (o_ids int64, o_val fp32), [B, T, k_out], the compiled stage's
outputs bit for bit: the per-channel cut reproduces inductor's bitonic
sort network (its order of equal keys), the head mix accumulates the
channels by fused multiply-adds in order as the stage's sgemm does, the
top-k is row_topk's rule and the final id sort inductor's ascending
network. Gradients (zz, W_out) equal autograd's at fp32 rounding.
SEAM_DECODE_MIX_REF=1 keeps the compiled stage (the reference).

vmap (cfg.head_vmap, heads.build_vmap; [n_h, m_core] int32): value v goes
out of head h at m_core + h * m_head + sigma_h(v), candidate (v, h) valid
where sigma_h(v) >= 0 (dm_fwd_vm / dm_bwd_vm): heads.decode_mix(vmap=...)
bit for bit, the same relation as without a map. SEAM_VMAP_REF=1 makes
heads.head_attention take the compiled stage under a map (the reference);
without a map the kernel is unchanged (dm_fwd / dm_bwd).
"""

from __future__ import annotations

import os

import torch

_ext = None
_err: Exception | None = None


def _load():
    global _ext, _err
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_decode_mix",
                    sources=[os.path.join(d, "decode_mix.cu")],
                    extra_cuda_cflags=["-O3"], extra_include_paths=[d],
                    verbose=False, build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _err = e
    return _ext


def _pow2(x: int) -> bool:
    return x > 0 and x & (x - 1) == 0


def usable(zz, w_out, out_kc, k_out) -> bool:
    if os.environ.get("SEAM_DECODE_MIX_REF") or not zz.is_cuda:
        return False
    B, T, G, kv = zz.shape
    n_h = w_out.shape[0]
    return (zz.dtype in (torch.float32, torch.bfloat16)
            and w_out.dtype in (torch.float32, torch.bfloat16)
            and G <= 16 and kv <= 64 and n_h <= 16 and _pow2(kv)
            and _pow2(k_out) and k_out <= min(256, kv * n_h)
            and min(out_kc, kv) >= 1 and _load() is not None)


class _DecodeMixFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, zz, vsel, cand_v, w_out, m_core, kc, k_out, mh, key16,
                vmt=None):
        zc = zz.contiguous()
        vs = vsel if vsel.dtype == torch.int64 else vsel.long()
        vs = vs.contiguous()
        cv = cand_v if cand_v.dtype in (torch.int32, torch.int64) \
            else cand_v.long()
        cv = cv.contiguous()
        wc = w_out.contiguous()
        if vmt is None:
            o_ids, o_val, osel, keep = _load().dm_fwd(
                zc, vs, cv, wc, int(kc), int(k_out), int(m_core), int(mh),
                bool(key16))
        else:
            o_ids, o_val, osel, keep = _load().dm_fwd_vm(
                zc, vs, cv, wc, vmt, int(kc), int(k_out), int(m_core),
                int(mh), bool(key16))
        ctx.vmt = vmt
        ctx.save_for_backward(zc, wc, osel, keep, vs, cv)
        ctx.mh = int(mh)
        ctx.mark_non_differentiable(o_ids)
        return o_ids, o_val

    @staticmethod
    def backward(ctx, _dids, dval):
        zc, wc, osel, keep, vs, cv = ctx.saved_tensors
        if dval is None:
            return (None,) * 10
        if ctx.vmt is None:
            dzz, dw = _load().dm_bwd(zc, wc, osel, keep, vs, cv,
                                     dval.float().contiguous(), ctx.mh)
        else:
            dzz, dw = _load().dm_bwd_vm(zc, wc, ctx.vmt, osel, keep, vs, cv,
                                        dval.float().contiguous(), ctx.mh)
        return (dzz, None, None, dw.to(wc.dtype), None, None, None, None,
                None, None)


def decode_mix_fused(zz, vsel, cand_v, w_out, m_core, out_kc, k_out,
                     m_head=None, key16=False, vmap=None):
    mh = m_core if m_head is None else m_head
    kc = min(out_kc, zz.shape[-1])
    if vmap is None:
        return _DecodeMixFn.apply(zz, vsel, cand_v, w_out, m_core, kc, k_out,
                                  mh, key16)
    from seam.kernels.pos_heads import vmap_t
    return _DecodeMixFn.apply(zz, vsel, cand_v, w_out, m_core, kc, k_out,
                              mh, key16, vmap_t(vmap))
