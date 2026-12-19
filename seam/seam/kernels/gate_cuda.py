"""JIT loader for the CUDA gate-forward primitive (cuda/gate_fwd.cu).

Built lazily on first use with torch.utils.cpp_extension.load; the compiled
module is cached under TORCH_EXTENSIONS_DIR (default ~/.cache/torch_extensions)
so a training run pays the ~1 min nvcc cost once per machine. `available()`
reports whether a build (or cached build) succeeded; the MLP sites fall
back to the torch-sort split path when it does not, so a machine without nvcc can
still train.
"""

from __future__ import annotations

import os

import torch

_ext = None
_err: Exception | None = None


def _load():
    global _ext, _err
    if os.environ.get("SEAM_DISABLE_GATE_CUDA"):
        return None                    # force the Triton/torch fallbacks
    if _ext is not None or _err is not None:
        return _ext
    from seam.kernels import selmode
    pos = selmode.on("gate")           # its own build (cuda/gate_fwd.cu)
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        # PER-TREE build dir: the default shared cache dir let
        # different worktrees' source variants race under one extension
        # name -- runs could load a binary built from ANOTHER tree's .cu
        # (an evening of step-1 skip ghosts). Keyed by this file's tree.
        bdir = os.path.join(d, ".torch_ext_build")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_gate_fwd" + ("_pos" if pos else ""),
                    sources=[os.path.join(d, "gate_fwd.cu"),
                             os.path.join(d, "gate_bwd.cu")],
                    extra_cuda_cflags=["-O3"]
                    + (["-DSEAM_POS_SEL"] if pos else []), verbose=False,
                    build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _err = e
    return _ext


def available() -> bool:
    return _load() is not None


def load_error() -> Exception | None:
    _load()
    return _err


def gate_fwd(idx, valf, gain, w1, adj, gadj, eps, diag_unit, act_id, k_out):
    """(u, oi, og, ores) for one token batch. valf must be [N, K] fp32
    contiguous; params bf16 or fp32; U = K*D in {1024, ..., 16384}."""
    ext = _load()
    if ext is None:
        raise RuntimeError(f"seam_gate_fwd unavailable: {_err!r}")
    return ext.gate_fwd(idx, valf, gain, w1, adj, gadj, float(eps),
                        bool(diag_unit), int(act_id), int(k_out))


def gate_bwd(idx, valf, gain, gadj, adj, oi, ddg, adj_track=None, ev=None,
             ev2=None, filt=None, res=None, seed=0, p_d=32, eps=0.0,
             diag_unit=False, race=None, dgadj_out=None):
    """(dgadj fp32, dvh fp32) + in-place tracked evidence and nomination.

    Fuses the three walks that ride the backward (_bwd_gate, gate_evidence,
    _nominate). REQUIRES the sorted-shadow invariant on adj_track[:, D:]
    (gate_rewire maintains it); the live region [:, :D] must mirror adj.
    `filt` is the optional [m, W] blocked-bloom prefilter over each row's
    shadow targets (see filter_width / filter_build).

    `race`: None = legacy A-Res nomination (top-p_d |delta| per token, one
    draw per observation, bucket j*0x9E3779B1 % P); else the shared-draw
    race's [mode, hseed, bseed, step, R, A] (seam/rw_race.py, rw_race.cuh;
    p_d is then ignored -- every survivor competes).

    dgadj_out: an fp32 [m, D] tensor (a parameter's .grad) the gate
    table's gradient is ADDED into and returned as dgadj, instead of a new
    zeroed one.

    SEAM_GATE_BWD_REF=1 (read per call) runs the kernel's first layout
    (V1: per-row dvh walk, per-row merge-scan of the shadow); the default
    V2 (gate_bwd.cu) gives dvh and the reservoirs bit for bit and the
    same additions to dgadj / ev / ev2 in another atomic order (V1's
    order is not fixed either). On captured step-23 recipe inputs, B200:
    0.52 -> 0.41 ms per call (the V2 note in gate_bwd.cu)."""
    ext = _load()
    if ext is None:
        raise RuntimeError(f"seam_gate_fwd unavailable: {_err!r}")
    return ext.gate_bwd(idx, valf, gain, gadj, adj, oi, ddg, adj_track, ev,
                        ev2, filt, res, int(seed), int(p_d), float(eps),
                        bool(diag_unit),
                        [] if race is None else [int(v) for v in race],
                        0 if os.environ.get("SEAM_GATE_BWD_REF") else 1,
                        dgadj_out)


def filter_width(C):
    """Bloom words per row: ~8 bits per shadow element, power of two, <= 1024
    (the build kernel's shared bitmap)."""
    w = 8
    while w * 4 < C and w < 1024:
        w *= 2
    return w


def filter_build(adj_track, filt, rows=None, D=0):
    """(Re)build the blocked-bloom rows of `filt` from adj_track[:, D:].
    `rows` (int64) limits the rebuild to the rows a refresh touched."""
    ext = _load()
    if ext is None:
        raise RuntimeError(f"seam_gate_fwd unavailable: {_err!r}")
    ext.gate_filter_build(adj_track, filt, rows, int(D))
