"""Exact row top-k indices (cuda/row_topk.cu) as a torch custom op.

`row_topk(key, k)`: for key [..., W] (fp32 or bf16, W <= 8192, k <= 256)
the indices of the k largest entries of each row, ties at the k-th value to
the lowest indices, returned in ASCENDING INDEX order (not value order).
That is the set of `key.sort(-1, descending=True, stable=True).indices
[..., :k]`. One CTA per row reads the row once; at the head-attention
shapes it replaces torch.topk's multi-block radix select (see the .cu
header). Registered as `seam::row_topk` so the compiled head stages call
it without a graph break. `available()` is False without nvcc (callers
fall back to torch.topk).
"""

from __future__ import annotations

import os

import torch

_ext = None
_err: Exception | None = None


def _load():
    global _ext, _err
    if os.environ.get("SEAM_DISABLE_ROW_TOPK"):
        return None
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_row_topk",
                    sources=[os.path.join(d, "row_topk.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _err = e
    return _ext


_ok = False


def available() -> bool:
    """Build / load the extension (eager; ~1 min on first build). Call it
    outside compiled regions: usable() only reads the result."""
    global _ok
    _ok = torch.cuda.is_available() and _load() is not None
    return _ok


def usable(key: torch.Tensor, k: int) -> bool:
    """Whether row_topk takes this call (else use torch.topk). False until
    available() has been called (eagerly) and succeeded."""
    return (_ok and key.is_cuda
            and key.dtype in (torch.float32, torch.bfloat16)
            and key.shape[-1] <= 8192 and k <= min(256, key.shape[-1]))


@torch.library.custom_op("seam::row_topk", mutates_args=())
def row_topk(key: torch.Tensor, k: int) -> torch.Tensor:
    shp = key.shape
    out = _load().row_topk(key.reshape(-1, shp[-1]).contiguous(), k)
    return out.reshape(*shp[:-1], k)


@row_topk.register_fake
def _(key, k):
    return key.new_empty((*key.shape[:-1], k), dtype=torch.int64)
