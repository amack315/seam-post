"""attention.hashed_rho with the caller's clamp as one launch forward and
one (plus two sums) backward: rho_t = max(exp(-softplus(<h_t, w_rho> +
b_rho)), rho_min), fp32 (cuda/rho_dot.cu).

The chain it replaces (h.float(), the [N, d] x [d] product, + b_rho, the
stream_ops tail; ~5 launches forward, ~7 backward per layer) also wrote an
fp32 copy of the [B, T, d] pool hash (32 MB at B = 8, d = 1024) for a dot
product. Here a warp per token reads h in its own dtype and reduces
<h_t, w> in fp32 in a fixed order; the tail is stream_ops' rho formula.
Backward: d x by stream_ops rho_bwd's formula (no gradient where rho <=
rho_min, as torch's clamp_min), d h = d x * w in h's dtype, d w / d b as
per-block partial sums over the block's tokens in order plus one at::sum
(deterministic). The product's order differs from cuBLAS's gemv, so rho and
every gradient equal the chain's at fp32 rounding, not to the bit.
SEAM_RHO_REF=1 keeps the chain (the reference).

Measured (B200, h [8, 1024, 1024] bf16, forward + backward of one layer,
torch.profiler / wall in a loop): chain GPU 0.101 ms; a Triton version of
this kernel pair took 0.041 ms of GPU time but MORE host time than the
chain (0.291 vs 0.267 ms per call: Triton's Python launcher), so the pair
is a C++ extension (numbers at the commit).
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
        _ext = load(name="seam_rho_dot",
                    sources=[os.path.join(d, "rho_dot.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _err = e
    return _ext


def usable(h, w, b, rho_min) -> bool:
    if os.environ.get("SEAM_RHO_REF") or rho_min is None:
        return False
    return (h.is_cuda and h.dtype in (torch.float32, torch.bfloat16)
            and w.dim() == 1 and w.numel() == h.shape[-1]
            and w.dtype in (torch.float32, torch.bfloat16)
            and b.numel() == 1 and _load() is not None)


class _RhoFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, h, w, b, lo):
        D = h.shape[-1]
        h2 = h.reshape(-1, D)
        if not h2.is_contiguous():
            h2 = h2.contiguous()
        x, rho = _load().rho_dot_fwd(h2, w, b.float(), lo)
        ctx.save_for_backward(h2, w, x)
        ctx.lo, ctx.shp, ctx.bmeta = lo, h.shape, (b.shape, b.dtype)
        return rho.view(h.shape[:-1])

    @staticmethod
    def backward(ctx, drho):
        h2, w, x = ctx.saved_tensors
        dh, dw, db = _load().rho_dot_bwd(h2, w, x,
                                      drho.reshape(-1).float().contiguous(),
                                      ctx.lo)
        bs, bdt = ctx.bmeta
        return (dh.view(ctx.shp), dw.to(w.dtype), db.reshape(bs).to(bdt),
                None)


def hashed_rho_clamped(h, w, b, rho_min):
    """max(exp(-softplus(<h, w> + b)), rho_min) [*h.shape[:-1]] fp32."""
    return _RhoFn.apply(h, w, b, float(rho_min))
