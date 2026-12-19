"""JIT loader for the MLP edge-table tracked evidence + race kernel
(cuda/sm_track.cu; seam/sm_rewire.py). Built lazily, per-tree build dir
(see gate_cuda.py for why)."""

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
        bdir = os.path.join(d, ".torch_ext_build", "sm_track")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_sm_track",
                    sources=[os.path.join(d, "sm_track.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _err = e
    return _ext


def available() -> bool:
    return _load() is not None


def sm_track(rows, rval, tgt, tval, trk, ev, ev2, res, D, n_targets,
             race=None, lookup=0):
    """In place: ev/ev2 on tracked shadow slots, race into res (None: no
    nomination). rows [N, R] int32, rval [N, R] fp32, tgt [N, T] int32
    ascending (sentinels >= n_targets), tval [N, T] fp32.

    lookup: 0 = the shared-memory hash (the reference); 1 = bitmap + rank
    for n_targets <= 65536 (cfg.sm_lookup = bitmap / bitmap-fused), which
    also sends a call without the race to the evidence-only kernel. The
    same list positions either way: res is bit-identical, ev / ev2 receive
    the same fp32 products by atomics (their order is not fixed in either
    path)."""
    ext = _load()
    if ext is None:
        raise RuntimeError(f"seam_sm_track unavailable: {_err!r}")
    ext.sm_track(rows.contiguous(), rval.float().contiguous(),
                 tgt.contiguous(), tval.float().contiguous(), trk, ev, ev2,
                 res, int(D), int(n_targets),
                 [] if race is None else [int(v) for v in race], int(lookup))
