"""Loader for cuda/agg_select.cu: the sort-free SpGEMM + top-k kernels on
sst_fwd's interface (agg_bitmap, agg_dense: exactly sst_fwd's list), and
the call the model makes when cfg.sm_agg is "bitmap" (drive). The
program's default drive is sst_fwd; the recipe uses "bitmap". (The .cu
file also still builds agg_race / agg_hash / agg_hrank / agg_null, options
this code no longer calls.)"""

from __future__ import annotations

import os

_ext: dict = {}
_err: dict = {}


def _load(threads: int = 512, defs: tuple = ()):
    """threads: 512 (default), 256 or 1024 threads per CTA; defs: extra -D
    macros, e.g. ("AGG_MINB_BITMAP=4",). Each combination is its own
    build."""
    key = (threads, tuple(defs))
    if key in _ext or key in _err:
        return _ext.get(key)
    try:
        import hashlib
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        tag = hashlib.md5(" ".join(defs).encode()).hexdigest()[:6] \
            if defs else "0"
        _ext[key] = load(
            name=f"seam_agg_select_t{threads}_{tag}",
            sources=[os.path.join(d, "agg_select.cu")],
            extra_cuda_cflags=["-O3", f"-DAGG_THREADS={threads}"]
            + [f"-D{x}" for x in defs],
            verbose=False)
    except Exception as e:
        _err[key] = e
    return _ext.get(key)


def load_error(threads: int = 512, defs: tuple = ()):
    _load(threads, defs)
    return _err.get((threads, tuple(defs)))


_CAP: dict = {}        # (U, n_targets) -> [cap, calls, dn_max, readings]
_CAP_EVERY = 8         # read the running maximum back every this many calls


def bitmap_plan(U: int, n_targets: int, cap: int = 0):
    """(threads per CTA, cap) for agg_bitmap. Its dense tables hold one
    entry (10 bytes) per distinct target of a token: `cap` entries, or
    min(U, n_targets) when cap is 0 (cannot overflow). 256-thread CTAs up
    to U = 4096; 512 above; past ~9,500 entries only one 512-thread CTA
    fits an SM and the 1024-thread build is faster (B200, U = 32,768: 4.6
    vs 6.6 ms; at U = 4096 it is slower, 1.09 vs 0.69). With a cap, tokens with more distinct
    targets are redone by a second launch with full-size tables: the cap is
    a speed knob, not a correctness risk (U = 8192: 1.18 ms at cap 4608,
    1.48 uncapped; U = 16,384: 2.24 at cap 7680). A cap BELOW the tokens'
    distinct counts sends them all through the redo at one CTA per SM
    (measured: 5.4 ms instead of 2.2 at U = 16,384), which is why drive()
    measures instead of guessing."""
    entries = min(cap or U, U, n_targets)
    if U <= 4096:
        # 8 warps per token instead of 16: the fixed per-warp stages weigh
        # less (0.62 vs 0.69 ms at U = 4096, k = 1024; 0.35 vs 0.40 for
        # the gate's U = 1024)
        return 256, cap
    return (512 if entries <= 9472 else 1024), cap


def _auto_cap(U: int, n_targets: int, device):
    """(cap, dn_max) for the next call. The kernel keeps the running
    maximum of the tokens' distinct-target counts in dn_max (an int32 [1]
    on the GPU, atomicMax: no extra launch). Reading it waits for the GPU,
    so it is read and reset every _CAP_EVERY-th call; the cap is 4% + 64
    above the largest of the last 8 readings (every layer contributes to a
    reading), rounded up to 256, and 0 (uncapped) when that is no smaller
    than the full table. Tokens above the cap are still exact (the redo
    launch)."""
    import torch
    st = _CAP.get((U, n_targets))
    if st is None or st[2].device != device:
        st = _CAP[(U, n_targets)] = [
            0, 0, torch.zeros(1, dtype=torch.int32, device=device), []]
    st[1] += 1
    if st[1] % _CAP_EVERY == 0:
        st[3] = (st[3] + [int(st[2].item())])[-8:]
        st[2].zero_()
        want = -(-(max(st[3]) * 26 // 25 + 64) // 256) * 256
        st[0] = 0 if want >= min(U, n_targets) else want
    return st[0], st[2]


DENSE_MAX = 8192      # cuda/agg_select.cu AGG_DENSE_MAX


def dense_ok(n_targets: int, U: int | None = None) -> bool:
    """agg_dense serves the exact "bitmap" drive: up to DENSE_MAX targets
    (one 8-byte accumulator per target id in shared memory) and at least
    as many candidates per token as targets (U = S x D >= n_targets), unless
    SEAM_AGG_DENSE_REF=1 (read per call) asks for agg_bitmap.
    MEASURED (B200, N 8192, S 128,
    4,096 neurons, 256 kept; ms per call dense / bitmap): D 8 0.278 /
    0.191 (a 4,096-entry tail for ~900 distinct ids: SLOWER, hence the U
    bound), D 32 0.342 / 0.363, D 64 0.446 / 0.569, D 128 0.664 / 0.912."""
    return (int(n_targets) <= DENSE_MAX
            and (U is None or int(U) >= int(n_targets))
            and not os.environ.get("SEAM_AGG_DENSE_REF"))


def drive(agg, rid, sval, gain, adj, gw, k_out, n_targets, eps):
    """The neuron drive through the sort-free kernels: (ids ascending and
    sentinel-padded, sums), sst_fwd's contract and list.

    agg = ("bitmap", cap): cap = cfg.sm_agg_cap (bitmap_plan)."""
    kind = agg[0]
    if kind != "bitmap":
        raise ValueError(f"agg kind {kind!r}")
    if dense_ok(n_targets, rid.shape[1] * adj.shape[1]):
        # agg_dense: agg_bitmap's rows bit for bit from an id-indexed table
        # (cuda/agg_select.cu "dense"; SEAM_AGG_DENSE_REF=1 keeps
        # agg_bitmap, its reference)
        from seam.kernels import selmode
        sdefs = selmode.defs("ncap")
        ext = _load(512, sdefs)
        if ext is None:
            raise load_error(512, sdefs)
        return ext.agg_dense(rid, sval, gain, adj, gw, k_out, n_targets,
                             eps, 0, 0)
    # cap: agg[1] > 0 fixed, 0 uncapped, -1 (default for U > 4096)
    # measured from the kernel's own distinct counts
    U = rid.shape[1] * adj.shape[1]
    cap = int(agg[1]) if len(agg) > 1 else 0
    auto = cap < 0 or (cap == 0 and U > 4096)
    dnm = None
    if auto:
        cap, dnm = _auto_cap(U, n_targets, rid.device)
    threads, cap = bitmap_plan(U, n_targets, cap)
    if threads < rid.shape[1]:          # one thread stages one source
        threads = 512
    from seam.kernels import selmode
    sdefs = selmode.defs("ncap")       # the cap ranks by max(u, 0)
    ext = _load(threads, sdefs)
    if ext is None:
        raise load_error(threads, sdefs)
    oi, ov, _dn = ext.agg_bitmap(rid, sval, gain, adj, gw, k_out,
                                 n_targets, eps, 0, 0, cap, dnm)
    return oi, ov
