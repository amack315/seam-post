"""Fused positional heads (cuda/pos_heads.cu): heads.positional's dedupe
path for one token per CTA (window load, id sort, per-head run sums,
top-k_out, emission sorted by packed id) and its backward.

`positional_fused(pid, pv, w_pos, m_core, m_head, k_out, key16, vmap)`:
pid [B, T, Kp] int32 core ids (< m_core), pv [B, T, Kp] their values
(fp32 / bf16) -> (packed ids [B, T, k_out] int64, values [B, T, k_out]).
Same proposals as heads.positional(dedupe=True) up to the run sums'
rounding (fp32 in a fixed order here, the value dtype by atomics there)
and ties (lowest candidate (run, head) here, as row_topk). Gradients flow
to pv and w_pos. `available()` is False without nvcc.

vmap (cfg.head_vmap, heads.build_vmap; [n_h, m_core] int32): head h
emits core feature i at m_core + h * m_head + sigma_h(i), valid where
sigma_h(i) >= 0: heads.positional(vmap=...)'s proposals (the same
reference relation as without a map). SEAM_VMAP_REF=1 makes
heads.head_attention take the torch path under a map (the reference);
without a map this kernel is unchanged (pos_fwd, not pos_fwd_vm).
"""

from __future__ import annotations

import os

import torch

_ext = None
_err: Exception | None = None


def _load():
    global _ext, _err
    if os.environ.get("SEAM_DISABLE_POS_FUSED"):
        return None
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_pos_heads",
                    sources=[os.path.join(d, "pos_heads.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _err = e
    return _ext


def available() -> bool:
    return torch.cuda.is_available() and _load() is not None


def usable(x, w_pos, k_out, Kp) -> bool:
    """Whether the fused kernel takes a call on x's device with Kp window
    entries per position."""
    n_h, S = w_pos.shape
    return (x.is_cuda and Kp * S <= 1024 and n_h <= 8 and S <= 64
            and k_out <= min(256, Kp * S * n_h) and available())


class _PosFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, pid, pv, w_pos, m_core, mh, k_out, key16, vmt=None):
        n_h, S = w_pos.shape
        end_bit = max(1, int(m_core).bit_length())
        # rounded to pv's dtype inside the kernels (the old
        # .to(pv.dtype).float() here: two launches per layer)
        wpf = w_pos.detach().float().contiguous()
        pid = pid.contiguous()
        pv = pv.contiguous()
        if vmt is None:
            ids, vals, osel, rof = _load().pos_fwd(pid, pv, wpf, S, n_h,
                                                   end_bit, int(m_core),
                                                   int(mh), int(k_out),
                                                   bool(key16))
        else:
            ids, vals, osel, rof = _load().pos_fwd_vm(
                pid, pv, wpf, vmt, S, n_h, end_bit, int(m_core), int(mh),
                int(k_out), bool(key16))
        ctx.save_for_backward(pv, wpf, rof, osel)
        ctx.meta = (S, n_h, w_pos.dtype)
        ctx.mark_non_differentiable(ids)
        return ids, vals

    @staticmethod
    def backward(ctx, _dids, dvals):
        pv, wpf, rof, osel = ctx.saved_tensors
        S, n_h, wdt = ctx.meta
        dpv, dwp = _load().pos_bwd(pv, wpf, rof, osel, dvals.contiguous(),
                                   S, n_h)
        return (None, dpv, dwp.view(n_h, S).to(wdt), None, None, None, None,
                None)


_VMT: dict = {}


def vmap_t(vmap):
    """The value map transposed, [m_core, n_h] int32 contiguous (one
    run's heads in one 32-byte sector), cached per map tensor (the map is
    a fixed buffer)."""
    key = (vmap.data_ptr(), vmap.device, tuple(vmap.shape))
    hit = _VMT.get(key)
    if hit is None or hit[0] is not vmap:
        hit = (vmap, vmap.t().to(torch.int32).contiguous())
        _VMT[key] = hit
    return hit[1]


def positional_fused(pid, pv, w_pos, m_core, m_head, k_out, key16=False,
                     vmap=None):
    vmt = None if vmap is None else vmap_t(vmap)
    return _PosFn.apply(pid, pv, w_pos, m_core, m_head, k_out, key16, vmt)
