"""Sparse-stream primitives (spec §2).

The residual stream is a pair of plain tensors:

    idx: [..., K] int32 — feature indices, strictly ascending per token
    val: [..., K]       — signed values

NORMATIVE TIE-BREAK (all selections in the model): order by |v| descending,
then feature index ascending. Selection indices are detached — gradient flows
through kept entries only, never through the selection.

`select_topk` (copied from sca) selects from a *candidate list* of (feature,
value) pairs, which is what the merge of spec §3.4 step 4 needs; `topk_dense`
selects from a dense [m] accumulator and exists only for the test oracle.
"""

from __future__ import annotations

import torch

_DEBUG = False


def set_debug(enabled: bool) -> None:
    global _DEBUG
    _DEBUG = enabled


def check_state(idx: torch.Tensor, val: torch.Tensor | None = None, *, m: int) -> None:
    if idx.dtype != torch.int32:
        raise ValueError(f"idx dtype {idx.dtype}, expected int32")
    if idx.shape[-1] > 1 and not (idx[..., 1:] > idx[..., :-1]).all():
        raise ValueError("indices not strictly ascending per token")
    if not ((idx >= 0) & (idx < m)).all():
        raise ValueError(f"indices out of range [0, {m})")
    if val is not None:
        if val.shape != idx.shape:
            raise ValueError(f"val shape {tuple(val.shape)} != idx {tuple(idx.shape)}")
        if not torch.isfinite(val.float()).all():
            raise ValueError("non-finite state values")


def debug_check(idx: torch.Tensor, val: torch.Tensor | None = None, *, m: int) -> None:
    if _DEBUG:
        check_state(idx, val, m=m)


class _GainGather(torch.autograd.Function):
    """g = gain[idx], with the [m] gradient reduced by a weighted bincount.

    This is the per-feature RMSNorm gain lookup, and its BACKWARD was 85% of
    `pool_selection`'s backward and ~7% of the whole training step. Four ways
    to accumulate the same gradient from the same B*T*K = 8.4M positions,
    measured at B=64, T=1024, K=128, m=32768:

        F.embedding backward (fwa's choice)   reproducible     0.747 ms
        zeros(m).scatter_add_                 NOT reproducible 0.020 ms
        bincount(weights=dg.float())          NOT reproducible 0.071 ms
        bincount(weights=dg.double())         reproducible     0.067 ms  <- used
        stable sort + segmented fp64 sum      reproducible     0.228 ms

    scatter_add is 37x faster and WRONG for this codebase: reruns differ by
    ~2e-6 because fp32 atomics land in a different order, and every equivalence
    test here depends on a rerun being bit-identical. tests/test_sparse.py
    caught it on the first run. fwa's fused MLP does reduce its own `dgain` with
    scatter_add, so fwa's weight gradients are already order-nondeterministic —
    that is a separate finding, not a licence.

    The surprise is the last two rows: bincount's reproducibility depends on the
    WEIGHTS DTYPE, not on the algorithm being different. With fp32 weights it
    reruns differently (2.9e-6) exactly like scatter_add; with fp64 weights it is
    bit-stable and no slower (0.067 vs 0.071 ms), so the cast is free. That makes
    the fp64 reduction 11x faster than F.embedding, reproducible, AND strictly
    more accurate than either fp32 path.

    PyTorch does not *guarantee* bincount's determinism, which is why the
    reproducibility test is pinned rather than assumed; if a future version
    regresses, the stable sort + segmented fp64 sum above is the guaranteed
    3.3x fallback.

    The reduction is now index_add_ into an fp64 zeros(m), not bincount:
    CUDA bincount reads the ids' min and max back to the HOST
    to size its output even with minlength given, two synchronizing round
    trips per call, 6 calls per layer = ~145 host syncs per micro-batch at
    24 layers, each one making the host wait for everything queued on the
    GPU. index_add_ takes the int32 ids as they are, launches no read-back
    and accumulates the same fp64 atomics: the sums of fp32-valued weights
    are exact in fp64, so the result is the same bits as bincount's and as
    reproducible (tests/test_sparse.py pins both).

    fwa's note ("F.embedding rather than gain[idx]: its backward is an atomic
    scatter, ~10x autograd's sort-based index_put_") is right about `gain[idx]`
    under autograd — it was simply never compared against a direct reduction.
    """

    @staticmethod
    def forward(ctx, idx, gain):
        ctx.save_for_backward(idx)
        ctx.m = gain.shape[0]
        return gain[idx.long()]

    @staticmethod
    def backward(ctx, dg):
        (idx,) = ctx.saved_tensors
        # fp64 weights: see the table above -- reproducible, and no slower.
        # index_add_, not bincount: no host round trip (see the docstring)
        out = torch.zeros(ctx.m, dtype=torch.float64, device=dg.device)
        out.index_add_(0, idx.reshape(-1), dg.reshape(-1).double())
        return None, out.to(dg.dtype)


def evicted_values(idx_old: torch.Tensor, val_old: torch.Tensor,
                   idx_new: torch.Tensor) -> torch.Tensor:
    """val_old with SURVIVORS zeroed: entry i keeps its value iff
    idx_old[..., i] is absent from idx_new (config.evict_dump). Both
    supports are canonical ascending, so membership is one searchsorted.
    Differentiable in val_old (mask is a selection). On CUDA one launch
    (kernels/stream_ops, bit-identical; the chain below is six)."""
    if val_old.is_cuda:
        from seam.kernels import stream_ops
        if stream_ops.evict_usable(idx_old, val_old, idx_new):
            return stream_ops.evicted_values(idx_old, val_old, idx_new)
    return evicted_values_ref(idx_old, val_old, idx_new)


def evicted_values_ref(idx_old, val_old, idx_new):
    """The torch chain (the reference; CPU, fp64, SEAM_STREAM_REF=1)."""
    pos = torch.searchsorted(idx_new.contiguous(), idx_old.contiguous())
    pos = pos.clamp(max=idx_new.shape[-1] - 1)
    kept = torch.gather(idx_new, -1, pos) == idx_old
    return val_old * (~kept)


def rms_normalize(
    idx: torch.Tensor,      # [..., K] int32
    val: torch.Tensor,      # [..., K]
    gain: torch.Tensor,     # [m]
    eps: float = 0.0,
) -> torch.Tensor:
    """v_hat = v / sqrt(mean_k v_k^2) * g[i]. Values only; support untouched.

    On CUDA (fp32 / bf16) one fused Function, seam/kernels/stream_ops.py:
    the forward bit-identical to `rms_normalize_ref`, the backward equal at
    fp32 rounding (SEAM_STREAM_REF=1 keeps the torch chain below, which
    cost ~10 kernel launches forward and ~25 backward per call, with two
    host syncs in the bincount).
    """
    if val.is_cuda:
        from seam.kernels import stream_ops
        if stream_ops.rms_usable(idx, val, gain):
            return stream_ops.rms_normalize(idx, val, gain, eps)
    return rms_normalize_ref(idx, val, gain, eps)


def rms_normalize_ref(idx, val, gain, eps: float = 0.0) -> torch.Tensor:
    """The torch chain (the reference; CPU, fp64 and the escape).

    Stats in fp32 (fp64 under gradcheck); the gain lookup goes through
    `_GainGather` for its backward (11x, see there).
    """
    acc = torch.float64 if val.dtype == torch.float64 else torch.float32
    v = val.to(acc)
    ms = v.pow(2).mean(dim=-1, keepdim=True)
    g = _GainGather.apply(idx, gain.to(acc))
    # clamp: an EXACT-ZERO stream position (window mode structurally zeroes
    # invalid offsets, and t=0's few live values can underflow to zero in
    # bf16) otherwise yields 0 * inf = NaN with eps=0 (seen once with a
    # 16-token window, traced to one t=0 position at layer 29). Bitwise
    # identical for any nonzero stream.
    # clamp_min's gradient is zero below the threshold, so the dead
    # position's normalize-gradient vanishes in autograd exactly as the fused
    # backward's rb-gate does. 1e-24 (not 1e-30): rsqrt' ~ ms^-1.5 must stay
    # finite in fp32.
    return (v * torch.rsqrt(ms.clamp_min(1e-24) + eps) * g).to(val.dtype)


def sort_key(feat: torch.Tensor, val: torch.Tensor, m: int) -> torch.Tensor:
    """int64 key whose DESCENDING order is exactly the normative tie-break.

        |v| fp32 bits [31] . (m - 1 - feature) [>=16] . sign [1]

    |v| >= 0 so its fp32 bit pattern is monotone in |v| (31 significant bits,
    sign bit always clear). Descending on the packed key therefore orders by
    |v| desc, then feature asc.

    BUG FIX: the shift was a FIXED 17, sized for m <= 2^16. At
    m = 2^18 the feature field is 18 bits and its top two bits OVERLAPPED the
    magnitude's low bits — exact-|v| ties (common: values are bf16-derived)
    could resolve in non-normative order, and near-ties within ~3 fp32 ulp
    could invert outright. Same m-relaxation family as the build_ledger int16
    bug; live in every m > 2^16 run. The shift now follows m
    (bitwise-identical at m <= 2^16)."""
    mag = val.detach().abs().float().view(torch.int32).to(torch.int64)
    sgn = (val.detach() < 0).to(torch.int64)
    shift = 1 + max(16, (m - 1).bit_length())
    return (mag << shift) | ((m - 1 - feat.to(torch.int64)) << 1) | sgn


def select_topk(
    feat: torch.Tensor,     # [..., U] int32 candidate features
    val: torch.Tensor,      # [..., U] candidate values (already deduplicated)
    k: int,
    m: int,
    dead: torch.Tensor | None = None,   # [..., U] bool: exclude from selection
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k of a candidate list under the normative tie-break, returned in
    canonical (feature-ascending) order.

    Dead slots (already folded into a residual entry, gate failures, ledger
    padding) are excluded with a key of -1, which sorts below every live key.
    Selection is detached; values carry gradient through the gather.
    """
    key = sort_key(feat, val, m)
    if dead is not None:
        key = torch.where(dead, torch.full_like(key, -1), key)
    win = torch.topk(key, k, dim=-1, sorted=False).indices
    wfeat = torch.gather(feat, -1, win)
    order = torch.argsort(wfeat, dim=-1)
    win = torch.gather(win, -1, order)
    return torch.gather(feat, -1, win), torch.gather(val, -1, win)


def topk_dense(dense: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k of a dense [..., m] accumulator under the normative tie-break,
    canonical order. Test oracle only — no dense m-vector exists in the model.
    """
    order = torch.argsort(dense.abs(), dim=-1, descending=True, stable=True)[..., :k]
    sel = torch.sort(order, dim=-1).values
    return sel.to(torch.int32), torch.gather(dense, -1, sel)
