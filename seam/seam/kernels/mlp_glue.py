"""Loader for cuda/mlp_glue.cu: the elementwise chains around the sparse
MLP site's kernels as five small kernels (seam/kernels/gated_sparse_mlp.py
uses them; SEAM_MLP_GLUE_REF=1 keeps the torch chains, which the tests
compare against)."""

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
        bdir = os.path.join(d, ".torch_ext_build_mlpglue")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_mlp_glue",
                    sources=[os.path.join(d, "mlp_glue.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:                              # pragma: no cover
        _err = e
    return _ext


def ext():
    """The extension, or None (unavailable, or SEAM_MLP_GLUE_REF set)."""
    if os.environ.get("SEAM_MLP_GLUE_REF"):
        return None
    return _load()
