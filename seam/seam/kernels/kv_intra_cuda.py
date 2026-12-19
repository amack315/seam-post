"""JIT loader for the fused kv_sparse intra-window posting-A kernels
(cuda/kv_intra.cu). Used inside _KvSparseScanFn (both directions are
called explicitly from its manual forward/backward -- there is no
autograd.Function here). `available()` gates the fast path; the
Function's torch window-densify code remains as fallback."""

from __future__ import annotations

import os

import torch

_ext = None
_err: Exception | None = None


def _load():
    global _ext, _err
    if os.environ.get("SEAM_DISABLE_KV_INTRA_CUDA"):
        return None
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build_kvintra")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_kv_intra",
                    sources=[os.path.join(d, "kv_intra.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:                              # pragma: no cover
        _err = e
    return _ext


DISABLE = False    # tests/benches toggle this for A/B


def available() -> bool:
    return not DISABLE and _load() is not None
