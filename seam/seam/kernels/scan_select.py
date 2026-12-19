"""Loader for cuda/scan_select.cu: the channel scan's value selection (key
sum_g |Z|, the KV largest with ties to the lowest slots, the selected
scores) in one kernel per token that reads only the value slots in use.
The same selection and scores as heads.abs_sum_channels + heads._top_idx
(kernels/row_topk) + a gather, bit for bit; SEAM_SCAN_SELECT_REF=1 keeps
those stages."""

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
        bdir = os.path.join(d, ".torch_ext_build_scansel")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_scan_select",
                    sources=[os.path.join(d, "scan_select.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:                              # pragma: no cover
        _err = e
    return _ext


def usable(vc: torch.Tensor, Nv: int, KV: int, mode: str) -> bool:
    """Whether the fused selection replaces the three stages: the default
    key (sum over channels of |score|), row_topk's shapes (its tie rule is
    the one this kernel follows) and row_topk itself available, so the
    stages it replaces would have selected with that rule."""
    from seam.kernels import row_topk as _rtk
    return (mode == "sum_abs" and vc.is_cuda
            and vc.dtype in (torch.float32, torch.bfloat16)
            and Nv <= 8192 and KV <= min(256, Nv) and _rtk._ok
            and not os.environ.get("SEAM_SCAN_SELECT_REF")
            and _load() is not None)
