"""Loader for cuda/rewire_ops.cu (small kernels of the between-steps
rewiring) and their torch forms. SEAM_REWIRE_OPS_REF=1 keeps the torch
forms (the reference the tests compare against; also the CPU path)."""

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
        bdir = os.path.join(d, ".torch_ext_build_rewireops")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_rewire_ops",
                    sources=[os.path.join(d, "rewire_ops.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:                              # pragma: no cover
        _err = e
    return _ext


def ext():
    """The extension, or None (unavailable, or SEAM_REWIRE_OPS_REF set)."""
    if os.environ.get("SEAM_REWIRE_OPS_REF"):
        return None
    return _load()


def dup_mask(ids: torch.Tensor, track: torch.Tensor) -> torch.Tensor:
    """[rows, P] bool: nominee ids[r, p] is one of track[r, :]. The torch
    form builds a [rows, P, C] bool tensor first (1.3 GB per MLP edge table
    at the recipe); the kernel scans each row's C ids per nominee."""
    if (ids.is_cuda and ids.dtype == torch.int32
            and track.dtype == torch.int32 and ids.dim() == 2):
        e = ext()
        if e is not None:
            out = torch.empty(ids.shape, dtype=torch.bool, device=ids.device)
            e.dup_mask(ids.contiguous(), track.contiguous(), out)
            return out
    return (ids[:, :, None] == track[:, None, :]).any(-1)
