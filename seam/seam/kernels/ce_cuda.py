"""Loader for cuda/ce_loss.cu and the autograd Function around it: mean
cross-entropy straight from the stored logits (bf16 or fp32), without the
fp32 copy of the logits and the fp32 gradient torch's path materializes.
Equal to F.cross_entropy(logits.float(), targets) at fp32 rounding (the
kernel's header says where the two differ). SEAM_CE_REF=1 keeps the torch
path (the reference the tests compare against; also the CPU path)."""

from __future__ import annotations

import os

import torch

IGNORE = -100            # F.cross_entropy's default ignore_index

_ext = None
_err: Exception | None = None


def _load():
    global _ext, _err
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build_ce")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_ce_loss",
                    sources=[os.path.join(d, "ce_loss.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:                              # pragma: no cover
        _err = e
    return _ext


def ext():
    """The extension, or None (unavailable, or SEAM_CE_REF set)."""
    if os.environ.get("SEAM_CE_REF"):
        return None
    return _load()


def usable(logits: torch.Tensor, targets: torch.Tensor) -> bool:
    return (logits.is_cuda and logits.dim() == 2
            and logits.dtype in (torch.bfloat16, torch.float32)
            and targets.dtype == torch.int64 and targets.dim() == 1
            and logits.shape[0] > 0 and ext() is not None)


class _CE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        e = _load()
        logits = logits.contiguous()
        targets = targets.contiguous()
        N = logits.shape[0]
        loss_n = torch.empty(N, dtype=torch.float32, device=logits.device)
        lse = torch.empty_like(loss_n)
        e.ce_fwd(logits, targets, loss_n, lse, IGNORE)
        nv = (targets != IGNORE).sum().float()
        ctx.save_for_backward(logits, targets, lse, nv)
        return loss_n.sum() / nv

    @staticmethod
    def backward(ctx, g):
        logits, targets, lse, nv = ctx.saved_tensors
        out = torch.empty_like(logits)
        _load().ce_bwd(logits, targets, lse,
                       g.float().reshape(1).contiguous(), nv.reshape(1), out,
                       IGNORE)
        return out, None


def ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy of [N, V] logits against [N] int64 targets (a
    target of -100 is ignored, as in F.cross_entropy): an fp32 scalar."""
    return _CE.apply(logits, targets)
