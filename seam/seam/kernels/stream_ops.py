"""Stream glue fused per token (cuda/stream_ops.cu): the stream's RMSNorm
and the merge of proposals into its attention slots, each as one custom
autograd Function instead of a chain of small torch ops and their autograd
nodes (per layer and micro-batch the chains were ~35 kernel launches for
each rms_normalize call and ~50 for each merge, forward plus backward).

`rms_normalize(idx, val, gain, eps)`: sparse.rms_normalize.
`merge_stream(idx, val, pid, pval, gamma, Kc)`: heads.unit_rms(pval) *
gamma, heads.merge_channel into the stream's slots [Kc, K) and the
torch.cat back into the stream; returns (idx', val', live) with live
[...] int32 = the number of nonzero proposals whose id holds a slot.

Also three elementwise tails of head_attention as single launches:
`evicted_values`, `value_mask`, `rho_clamped`.

FORWARD: BIT-IDENTICAL to the torch paths (tests/test_stream_ops.py
asserts it). The one quantity whose fp32 bits depend on a summation order
is the mean of squares. For rows of 64 or 128 the kernels compute it in
torch.mean's own association (cuda/stream_ops.cu tree_mean), which
`_tree_ok` verifies against torch.mean once per shape; for any other
width, or if that check fails, the squares are reduced by torch.mean
itself (two more launches per call) and passed in. Everything else uses
the reference's operations and roundings (see the .cu header).
BACKWARD: equal to autograd's at fp32 rounding (the per-token sums run in a
fixed tree), with autograd's intermediate roundings to the tensor dtypes;
the [m] gain gradient is summed in fp64 by atomics and rounded once, as
the bincount it replaces (sparse._GainGather).

SEAM_STREAM_REF=1 keeps the torch paths (the reference);
SEAM_STREAM_NO_TREE=1 keeps torch.mean for the mean of squares.

HOW torch.mean's ORDER WAS FOUND (torch 2.14.1; two guesses
from reading Reduce.cuh had matched only ~68% of rows, i.e. chance): a
row holding 1 at i and 2^-24 at j and k sums to 1 + 2^-23 exactly when j
and k are added to each other before either meets i's partial sum, so
all pairs (j, k) for a few i give the tree. K = 128: 32 lanes of 4
consecutive values, ((a + b) + c) + d; K = 64: 32 lanes x[t] + x[t + 32];
then the lanes fold in halves, offsets 16, 8, 4, 2, 1 (not 1 .. 16).
The same probe would give inductor's order for a compiled stage's
reductions (head_pool's unit norms), not done.
"""

from __future__ import annotations

import os

import torch

_ext = None
_err: Exception | None = None
_FB = (torch.float32, torch.bfloat16)
WMAX = 256


def _load():
    global _ext, _err
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        from seam.kernels import selmode
        _pos = selmode.on("attn")     # its own build per mode
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build_stream")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_stream_ops" + ("_pos" if _pos else ""),
                    sources=[os.path.join(d, "stream_ops.cu")],
                    extra_cuda_cflags=["-O3"]
                    + (["-DSEAM_POS_SEL"] if _pos else []), verbose=False,
                    build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _err = e
    return _ext


def available() -> bool:
    return (not os.environ.get("SEAM_STREAM_REF")
            and torch.cuda.is_available() and _load() is not None)


def load_error():
    _load()
    return _err


# --------------------------------------------------------------------------
# torch.mean's summation order
# --------------------------------------------------------------------------

_TREE: dict = {}


def _tree_ok(x) -> bool:
    """Whether the kernels may compute the mean of squares of a tensor
    shaped like `x` themselves: the last dim is 64 or 128 and, CHECKED once
    per (shape, dtype) on random data (>= 512 rows), their summation tree
    (cuda/stream_ops.cu tree_mean) gives the bits of torch's
    x.float().pow(2).mean(-1). A different torch version with another
    reduce order fails the check and the squares + torch.mean launches
    come back; SEAM_STREAM_NO_TREE=1 forces that."""
    K = x.shape[-1]
    if K not in (64, 128) or os.environ.get("SEAM_STREAM_NO_TREE"):
        return False
    key = (tuple(x.shape), x.dtype, x.device)
    ok = _TREE.get(key)
    if ok is None:
        ext = _load()
        g = torch.Generator(device=x.device).manual_seed(20261111)
        rows = max(1, x.numel() // K)
        ok = True
        for _ in range(max(1, -(-512 // rows))):
            t = torch.randn(x.shape, generator=g, device=x.device) \
                * (4 * torch.rand(x.shape[:-1] + (1,), generator=g,
                                  device=x.device))
            t = t.to(x.dtype).contiguous()
            a = ext.sq_mean(t)
            b = ext.sq(t).mean(dim=-1, keepdim=True)
            ok = ok and bool((a.view(torch.int32)
                              == b.view(torch.int32)).all())
        _TREE[key] = ok
    return ok


# --------------------------------------------------------------------------
# RMSNorm
# --------------------------------------------------------------------------

def rms_usable(idx, val, gain) -> bool:
    """The fused path takes the call. A non-contiguous fp32 `val` stays on
    the torch path: the reference then reduces a strided view, whose mean
    may associate differently from the contiguous squares reduced here."""
    return (val.is_cuda and val.dtype in _FB and gain.dtype in _FB
            and gain.dim() == 1 and idx.dtype == torch.int32
            and idx.shape == val.shape and val.dim() >= 1
            and 0 < val.shape[-1] <= 32767
            and (val.is_contiguous() or val.dtype != torch.float32)
            and available())


class _RmsFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, idx, val, gain, eps):
        ext = _load()
        idx = idx.contiguous()
        val = val.contiguous()
        gain = gain.contiguous()
        if _tree_ok(val):
            # the mean of squares in the kernel, in torch.mean's association
            out, ms = ext.rms_fwd_tree(idx, val, gain, float(eps))
        else:
            # the reference's v.pow(2).mean(-1, keepdim=True): same reduce
            # op over the same layout, so the same fp32 bits
            ms = ext.sq(val).mean(dim=-1, keepdim=True)
            out = ext.rms_fwd(idx, val, gain, ms, float(eps))
        ctx.save_for_backward(idx, val, gain, ms)
        ctx.eps = float(eps)
        return out

    @staticmethod
    def backward(ctx, dout):
        idx, val, gain, ms = ctx.saved_tensors
        need_v, need_g = ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        if dout is None or not (need_v or need_g):
            return None, None, None, None
        r = _load().rms_bwd(idx, val, gain, ms,
                            dout.to(val.dtype).contiguous(), ctx.eps,
                            bool(need_g))
        return (None, r[0] if need_v else None, r[1] if need_g else None,
                None)


def rms_normalize(idx, val, gain, eps: float = 0.0):
    return _RmsFn.apply(idx, val, gain, eps)


# --------------------------------------------------------------------------
# RMSNorm + the positional heads' window inputs
# --------------------------------------------------------------------------

def rms_top_usable(idx, val, gain, Kc: int, kp: int) -> bool:
    K = val.shape[-1]
    return (rms_usable(idx, val, gain) and val.is_contiguous()
            and idx.is_contiguous() and K in (64, 128)
            and 0 < kp <= Kc <= K and Kc & (Kc - 1) == 0
            and not os.environ.get("SEAM_STREAM_NO_TOP") and _tree_ok(val))


class _RmsTopFn(torch.autograd.Function):
    """rms_normalize(idx, val, gain, eps) and heads._pos_window_inputs on
    its core slots [0, Kc) in one launch each way: the kp core entries of
    largest |x_hat| per token, in the order the compiled stage's sort
    leaves them (the fused positional kernel sums a repeated feature's
    window entries in that order), as (ids int32, x_hat). The attention
    slots' x_hat, which nothing reads, are not formed. Forward
    bit-identical; the backward is rms_normalize's with the gradient given
    at the selected slots."""

    @staticmethod
    def forward(ctx, idx, val, gain, eps, Kc, kp):
        gain = gain.contiguous()
        pid, pv, osel, ms = _load().rms_top_fwd(idx, val, gain, float(eps),
                                                int(Kc), int(kp))
        ctx.save_for_backward(idx, val, gain, ms, osel)
        ctx.eps = float(eps)
        ctx.mark_non_differentiable(pid)
        return pid, pv

    @staticmethod
    def backward(ctx, _dpid, dpv):
        idx, val, gain, ms, osel = ctx.saved_tensors
        need_v, need_g = ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        if dpv is None or not (need_v or need_g):
            return None, None, None, None, None, None
        r = _load().rms_top_bwd(idx, val, gain, ms,
                                dpv.to(val.dtype).contiguous(), osel,
                                ctx.eps, bool(need_g))
        return (None, r[0] if need_v else None, r[1] if need_g else None,
                None, None, None)


def rms_top(idx, val, gain, eps: float, Kc: int, kp: int):
    return _RmsTopFn.apply(idx, val, gain, eps, Kc, kp)


# --------------------------------------------------------------------------
# evicted values
# --------------------------------------------------------------------------

def evict_usable(idx_old, val_old, idx_new) -> bool:
    return (val_old.is_cuda and val_old.dtype in _FB
            and idx_old.dtype == torch.int32 and idx_new.dtype == torch.int32
            and idx_old.shape == val_old.shape
            and idx_old.shape[:-1] == idx_new.shape[:-1]
            and idx_new.shape[-1] > 0 and val_old.dim() >= 1
            and available())


class _EvictFn(torch.autograd.Function):
    """sparse.evicted_values in one launch (searchsorted, clamp, gather,
    compare, not, multiply: six). Bit-identical, gradient included: the
    backward is the same grad * mask product."""

    @staticmethod
    def forward(ctx, idx_old, val_old, idx_new):
        out, gone = _load().evict(idx_old.contiguous(), val_old.contiguous(),
                                  idx_new.contiguous())
        ctx.save_for_backward(gone)
        return out

    @staticmethod
    def backward(ctx, dout):
        (gone,) = ctx.saved_tensors
        return None, None if dout is None else dout * gone, None


def evicted_values(idx_old, val_old, idx_new):
    return _EvictFn.apply(idx_old, val_old, idx_new)


class _EvictMaskFn(torch.autograd.Function):
    """_EvictFn that also returns its bool mask of the evicted (the fused
    eviction densify orders each token's deposits by it,
    kernels/evict_dense.py). Same launch, same values and gradient."""

    @staticmethod
    def forward(ctx, idx_old, val_old, idx_new):
        out, gone = _load().evict(idx_old.contiguous(), val_old.contiguous(),
                                  idx_new.contiguous())
        ctx.save_for_backward(gone)
        ctx.mark_non_differentiable(gone)
        return out, gone

    @staticmethod
    def backward(ctx, dout, dgone):
        (gone,) = ctx.saved_tensors
        return None, None if dout is None else dout * gone, None


def evicted_values_mask(idx_old, val_old, idx_new):
    """(evicted_values, the bool mask of the evicted) in one launch."""
    return _EvictMaskFn.apply(idx_old, val_old, idx_new)


# --------------------------------------------------------------------------
# masked value scores, decay rate (head_attention's elementwise tails)
# --------------------------------------------------------------------------

def vmask_usable(sv, pool_c, pool_id) -> bool:
    return (sv.is_cuda and sv.dtype in _FB and pool_c.dtype in _FB
            and pool_id.dtype == torch.int32 and sv.shape == pool_c.shape
            and sv.shape == pool_id.shape and available())


class _VMaskFn(torch.autograd.Function):
    """sv * ((pool_c != 0) & (pool_id < m_c)).to(sv.dtype) in one launch
    (five). Bit-identical, gradient included (grad * mask)."""

    @staticmethod
    def forward(ctx, sv, pool_c, pool_id, m_c):
        out, on = _load().vmask(sv.contiguous(), pool_c.contiguous(),
                                pool_id.contiguous(), int(m_c))
        ctx.save_for_backward(on)
        return out

    @staticmethod
    def backward(ctx, dout):
        (on,) = ctx.saved_tensors
        return None if dout is None else dout * on, None, None, None


def value_mask(sv, pool_c, pool_id, m_c: int):
    return _VMaskFn.apply(sv, pool_c, pool_id, m_c)


def rho_usable(x) -> bool:
    return x.is_cuda and x.dtype == torch.float32 and available()


class _RhoFn(torch.autograd.Function):
    """max(exp(-softplus(x)), lo): attention.hashed_rho's tail and the
    caller's clamp_min in one launch each way (four forward, ~seven
    backward). The forward is bit-identical (the same expf / log1pf); the
    backward is autograd's chain with its operation order."""

    @staticmethod
    def forward(ctx, x, lo):
        x = x.contiguous()
        ctx.save_for_backward(x)
        ctx.lo = float(lo)
        return _load().rho_fwd(x, ctx.lo)

    @staticmethod
    def backward(ctx, dout):
        (x,) = ctx.saved_tensors
        if dout is None:
            return None, None
        return _load().rho_bwd(x, dout.float().contiguous(), ctx.lo), None


def rho_clamped(x, lo: float):
    return _RhoFn.apply(x, lo)


# --------------------------------------------------------------------------
# merge
# --------------------------------------------------------------------------

def merge_usable(idx, val, pid, pval, Kc: int) -> bool:
    K = val.shape[-1]
    return (val.is_cuda and val.dtype in _FB and pval.dtype in _FB
            and idx.dtype == torch.int32 and idx.shape == val.shape
            and pid.shape == pval.shape
            and pid.shape[:-1] == val.shape[:-1]
            and 0 <= Kc < K and K - Kc + pval.shape[-1] <= WMAX
            and val.is_contiguous() and idx.is_contiguous()
            and pval.is_contiguous() and available())


class _MergeFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, idx, val, pid, pval, gamma, Kc):
        ext = _load()
        pid = pid.long().contiguous()
        pval = pval.contiguous()
        # gamma.to(pval.dtype), as the reference's multiply sees it
        gd = gamma.detach().to(pval.dtype).reshape(1).contiguous()
        if _tree_ok(pval):
            oidx, oval, dest, live, ums = ext.merge_fwd(
                idx, val, pid, pval, gd, gd, int(Kc), True)
        else:
            # unit_rms's vf.pow(2).mean(-1, keepdim=True)
            ums = ext.sq(pval).mean(dim=-1, keepdim=True)
            oidx, oval, dest, live, _ = ext.merge_fwd(
                idx, val, pid, pval, ums, gd, int(Kc), False)
        ctx.save_for_backward(pval, ums, gd, dest)
        ctx.meta = (int(Kc), gamma.shape, gamma.dtype, val.dtype)
        ctx.mark_non_differentiable(oidx, live)
        return oidx, oval, live

    @staticmethod
    def backward(ctx, _didx, dout, _dlive):
        pval, ums, gd, dest = ctx.saved_tensors
        Kc, gshape, gdt, vdt = ctx.meta
        if dout is None:
            return None, None, None, None, None, None
        dval, dpval, dgam = _load().merge_bwd(dout.to(vdt).contiguous(),
                                              dest, pval, ums, gd, Kc)
        dg = None
        if ctx.needs_input_grad[4]:
            # autograd sums gamma's products in the proposal dtype, then
            # casts to the parameter's
            dg = dgam.sum().to(pval.dtype).to(gdt).reshape(gshape)
        return (None, dval if ctx.needs_input_grad[1] else None, None,
                dpval if ctx.needs_input_grad[3] else None, dg, None)


def merge_stream(idx, val, pid, pval, gamma, Kc: int):
    return _MergeFn.apply(idx, val, pid, pval, gamma, Kc)
