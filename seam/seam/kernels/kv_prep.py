"""Loader for cuda/kv_prep.cu: the channel scan's index and dtype
bookkeeping as fused kernels (kv_chan_cuda._chan_forward uses them;
SEAM_KV_PREP_REF=1 keeps the torch chains, which the tests compare
against)."""

from __future__ import annotations

import os

_ext = None
_err: Exception | None = None


def _load():
    global _ext, _err
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build_kvprep")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_kv_prep",
                    sources=[os.path.join(d, "kv_prep.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:                              # pragma: no cover
        _err = e
    return _ext


def ext():
    """The extension, or None (unavailable, or SEAM_KV_PREP_REF set)."""
    if os.environ.get("SEAM_KV_PREP_REF"):
        return None
    return _load()
