"""Fused Functions for two small chains of the attention scan's support code
(cuda/kv_decay.cu), each a few dozen torch launches per layer in its
forward and more in its autograd backward, for [B, T]-sized tensors:

* chan_decay(rho, C): the channel scan's decay factors (rscale, winv, lread,
  lc) from the per-token decay rho, as attention._kv_sparse_decay computes
  them (minus its [B, C, C] block, which the channel scan never reads).
  Forward bit-identical to that chain; backward at fp32 rounding.
* topw(ids_in, payload, w): attention._topw_normalized (the value write's
  selection): top-w by |payload|, ties to the lower position,
  unit-normalized. Bit-identical for w <= 8 (the recipe's nu = 4), fp32
  rounding of the norm above; backward at fp32 rounding.

SEAM_KV_DECAY_REF=1 keeps the torch chains (the reference the tests compare
against)."""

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
        bdir = os.path.join(d, ".torch_ext_build_kvdecay")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_kv_decay",
                    sources=[os.path.join(d, "kv_decay.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:                              # pragma: no cover
        _err = e
    return _ext


def available() -> bool:
    return not os.environ.get("SEAM_KV_DECAY_REF") and _load() is not None


class KvDecayFn(torch.autograd.Function):
    """rho [B, T] fp32 -> (rscale [B, T], winv [B, T], lread [B, nc, C],
    lc [B, nc, C])."""

    @staticmethod
    def forward(ctx, rho, C):
        B, T = rho.shape
        nc = T // C
        ext = _load()
        r = rho.contiguous()
        # lr, lc chunk-major [nc, B, C]: torch's own scan runs once per
        # chunk on a contiguous [B, C] tensor, as in the torch chain (its
        # rounding depends on the number of rows; see the .cu header)
        lr = torch.empty(nc, B, C, dtype=torch.float32, device=r.device)
        ext.decay_log(r, lr, C)
        lc = torch.empty_like(lr)
        for j in range(nc):
            torch.cumsum(lr[j], 1, out=lc[j])
        rs = torch.empty_like(r)
        wi = torch.empty_like(r)
        lread = torch.empty(B, nc, C, dtype=torch.float32, device=r.device)
        lc_out = torch.empty_like(lread)
        ext.decay_fwd(lr, lc, rs, wi, lread, lc_out, C)
        ctx.save_for_backward(r, lr, lc)
        ctx.C = C
        return rs, wi, lread, lc_out

    @staticmethod
    def backward(ctx, g_rs, g_wi, g_lr, g_lc):
        r, lr, lc = ctx.saved_tensors

        def f(g):
            return None if g is None else g.float().contiguous()
        d = torch.empty_like(r)
        _load().decay_bwd(r, lr, lc, f(g_rs), f(g_wi), f(g_lr), f(g_lc), d,
                          ctx.C)
        return d, None


def chan_decay(rho, B, T, C, dev):
    """(rscale, winv, lread, lc) of attention._kv_sparse_decay(rho, B, T, C,
    dev, inclusive=False), fused when rho is a [B, T] fp32 CUDA tensor."""
    if (torch.is_tensor(rho) and rho.is_cuda and rho.dtype == torch.float32
            and rho.shape == (B, T) and T % C == 0 and available()):
        return KvDecayFn.apply(rho, C)
    from seam.attention import _kv_sparse_decay
    return _kv_sparse_decay(rho, B, T, C, dev, False)[1:]


class TopwFn(torch.autograd.Function):
    """(ids [.., w], c [.., w]): see the module docstring."""

    @staticmethod
    def forward(ctx, ids_in, payload, w):
        P = payload.shape[-1]
        lead = payload.shape[:-1]
        pay = payload.detach().reshape(-1, P).float().contiguous()
        ii = ids_in.reshape(-1, P)
        i32 = ii.int().contiguous()
        N = pay.shape[0]
        dev = pay.device
        ids = torch.empty(N, w, dtype=torch.int32, device=dev)
        c = torch.empty(N, w, dtype=torch.float32, device=dev)
        pos = torch.empty(N, w, dtype=torch.int32, device=dev)
        nrm = torch.empty(N, dtype=torch.float32, device=dev)
        _load().topw_fwd(i32, pay, ids, c, pos, nrm, w)
        ctx.save_for_backward(c, pos, nrm)
        ctx.meta = (P, w, lead, payload.dtype)
        ctx.mark_non_differentiable(ids)
        return (ids.to(ids_in.dtype).reshape(*lead, w),
                c.to(payload.dtype).reshape(*lead, w))

    @staticmethod
    def backward(ctx, _g_ids, g):
        c, pos, nrm = ctx.saved_tensors
        P, w, lead, dt = ctx.meta
        dpay = torch.zeros(c.shape[0], P, dtype=torch.float32,
                           device=c.device)
        _load().topw_bwd(c, pos, nrm, g.reshape(-1, w).float().contiguous(),
                         dpay, w)
        return None, dpay.to(dt).reshape(*lead, P), None


def usable_topw(ids_in, payload, w) -> bool:
    return (payload.is_cuda
            and payload.dtype in (torch.float32, torch.bfloat16)
            and payload.shape[-1] <= 64 and w <= payload.shape[-1]
            and ids_in.dtype in (torch.int32, torch.int64) and available())
