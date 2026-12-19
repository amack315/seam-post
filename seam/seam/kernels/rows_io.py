"""The same rows of several tables in one launch (cuda/rows_io.cu): the
rewiring refreshes (model._gate_rewire_step, sm_rewire.refresh) gather the
due rows of every layer's buffers into one tensor (torch.cat of 24 index
ops per buffer) and write them back (24 index_put per buffer): ~1,000
launches per step. cat(tables, rows) / put(tables, rows, src) are one
launch each and copy the same bytes; SEAM_ROWS_IO_REF=1 (read per call)
runs the torch ops.
"""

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
        bdir = os.path.join(d, ".torch_ext_build", "rows_io")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_rows_io",
                    sources=[os.path.join(d, "rows_io.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _err = e
    return _ext


def _fast(tables, rows):
    return (not os.environ.get("SEAM_ROWS_IO_REF") and rows.is_cuda
            and 0 < len(tables) <= 64
            and all(t.is_cuda and t.is_contiguous() for t in tables)
            and len({(t.dtype, tuple(t.shape[1:])) for t in tables}) == 1
            and _load() is not None)


def cat(tables, rows):
    """torch.cat([t[rows] for t in tables])."""
    if not _fast(tables, rows):
        return torch.cat([t[rows] for t in tables])
    rows = rows.long().contiguous()
    t0 = tables[0]
    out = torch.empty((len(tables) * rows.numel(),) + tuple(t0.shape[1:]),
                      dtype=t0.dtype, device=t0.device)
    _ext.rows_cat(list(tables), rows, out)
    return out


def put(tables, rows, src):
    """for l, t in enumerate(tables): t[rows] = src[l * nr:(l + 1) * nr]
    (rows distinct)."""
    nr = rows.numel()
    if not _fast(tables, rows) or src.dtype != tables[0].dtype \
            or not src.is_contiguous():
        for li, t in enumerate(tables):
            t[rows] = src[li * nr:(li + 1) * nr]
        return
    _ext.rows_put(list(tables), rows.long().contiguous(), src)


def zero_at(tables, rows, sr, col):
    """For each s in sr: tables[s // nr][rows[s % nr], col[s]] = 0, nr =
    rows.numel() (fp32 [m, D] tables; the pairs distinct) -- the per-layer
    loop of masked index / scatter / index_put it replaces needed one host
    sync per layer for the mask's size."""
    nr = rows.numel()
    if (os.environ.get("SEAM_ROWS_IO_REF") or not sr.is_cuda
            or len(tables) > 64 or _load() is None
            or any(t.dtype != torch.float32 or not t.is_contiguous()
                   for t in tables)):
        for li, t in enumerate(tables):
            sel = sr[(sr >= li * nr) & (sr < (li + 1) * nr)]
            if sel.numel():
                rr_ = rows[sel - li * nr]
                mm = t[rr_]
                dd = col[sel, None]
                mm.scatter_(1, dd, torch.zeros_like(mm.gather(1, dd)))
                t[rr_] = mm
        return
    _ext.rows_zero_at(list(tables), rows.long().contiguous(),
                      sr.long().contiguous(), col.long().contiguous())
