"""Loader for the sparse-MLP CUDA extension (cuda/sparse_mlp.cu): the
segment-sum drive (sst_fwd/sst_bwd), the bounded fan-in read
(sst_tread_fwd/bwd), the value gather (sst_gather_sum) and the rotating-
candidate refresh scorers (sst_score/sst_nominate) used by the
GatedSparseMLP and by sparse_rewire."""

from __future__ import annotations

import os

import torch

_ext = None
_err: Exception | None = None


def _load():
    global _ext, _err
    if os.environ.get("SEAM_DISABLE_GATE_CUDA"):
        return None
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        from seam.kernels import selmode
        pos = selmode.on("ncap")       # its own build (sst_fwd's key)
        _ext = load(name="seam_sparse_mlp" + ("_pos" if pos else ""),
                    sources=[os.path.join(d, "sparse_mlp.cu")],
                    extra_cuda_cflags=["-O3"]
                    + (["-DSEAM_POS_SEL"] if pos else []), verbose=False)
    except Exception as e:
        _err = e
    return _ext


def available() -> bool:
    return _load() is not None


def load_error():
    _load()
    return _err



def _gelu_grad(x):
    cdf = 0.5 * (1.0 + torch.erf(x * 0.7071067811865476))
    pdf = 0.3989422804014327 * torch.exp(-0.5 * x * x)
    return cdf + x * pdf


