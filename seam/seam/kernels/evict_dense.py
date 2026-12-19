"""The eviction dump's densify at each token's own deposit count
(model._fused_evict_densify; kernels in densify.py, "COUNTED variants").

The deposit stream of a micro-batch is [B, T, 2L * K] values, one slot per
incumbent of every merge site: alpha * value where the merge evicted the
incumbent, 0 where it survived. ~900 slots of 6,144 per token are nonzero
at 24 layers, the widest token ~1,100. The padded path selects the top
`width` by |value| with width = the widest token's nonzero count rounded up
to a power of two (2,048) and densifies every token at that width, so more
than half of its work multiplies zeros. Here:

  order   each token's slots: nonzero deposits by |value| descending (the
          padded path's order, so the sums run over the same sequence),
          then EVICTED incumbents whose value is exactly 0, then survivors
          (one top-k on an integer key: the value's magnitude bits + 1 for
          evicted slots, 0 for survivors)
  width   the widest token's evicted count rounded up to a multiple of 64
          (one host read, as before)
  forward densify_fwd_counted up to the token's nonzero count
  backward densify_bwd_counted up to the token's evicted count.

So every evicted incumbent receives d loss / d deposit, zero-valued ones
included, and survivors' slots receive none: the gradient of the per-site
definition (evict_fused off: one densify per site over all K slots), where
a survivor's slot gets one too but its mask zeroes it on the way to the
value. The output is the padded path's at fp32 rounding (the block size of
the sums is autotuned per kernel; see densify.py), and nothing downstream
selects on it: it is added to the stream the unembedding reads.

Why the evicted zeros are kept. The padded path gives a
gradient to the nonzero deposits and to whichever zero-valued slots its
top-k happened to keep (22% of them on the capture below), survivors and
evicted alike: an arbitrary subset. Where the evicted zeros come from in
the recipe (real text, 24 layers, steps 0-23; per micro-batch of 8,192
tokens 8.2-9.1M incumbents are evicted, ~913k of them at exactly 0):
  1. 524,288: every token's 64 placeholder attention slots of the layer-0
     stream (constants, model._head_stream), at layer 0's attention merge;
  2. ~388k (~47 per token): the layer-0 stream's core padding (constant
     zeros up to K_core; embedding pad and before-sequence-start slots,
     whose table value is multiplied by a 0 mask in model.embed), at layer
     0's MLP merge;
  3. 350-420: attention entries at sequence position 0 in later layers
     (no past: the attention's outputs are exactly 0 and every partial is
     multiplied by an absent input);
  4. rarely (one entry in about one micro-batch of ten) a COMPUTED core
     value that came out exactly 0 at a position with context, at an MLP
     merge.
For 1-3 no parameter consumes the gradient (checked: the gradient of a
random functional of those deposits is exactly zero in
every parameter). For 4 one does, so dropping zero-valued deposits (this
file's first version) or keeping an arbitrary subset (the padded path)
departs from the definition there; ordering by the eviction mask does not.

Measured on a capture of this recipe (24 layers, step 25, 8,192 tokens,
B200; nonzero deposits per token: mean 878, p99 996,
widest 1,070, so the padded width was 2,048 and 43% of it was used), ms
per micro-batch, padded -> counted with nonzero deposits only: the count /
top-k / gathers 1.13 -> 1.00, densify forward 9.30 -> 4.13, backward 12.60
-> 5.58; end to end through autograd 23.6 -> 11.2. With the evicted zeros
kept, on a step-23 capture (evicted per token mean 1,002, of them 111 at
exactly 0, widest
1,161): select 1.37, forward 4.19, backward 6.32 (to the evicted count),
end to end 12.40 ms, against 1.35 / 4.19 / 5.66 for nonzero deposits only
on the same capture (padded: 23.6). Output and the nonzero deposits'
gradients bit-identical to the padded path's on that capture; all 913,080
evicted zeros get a gradient (padded: 913,011 of them, plus 8.6M survivor
slots, which no parameter consumes). The select's key is int16 for bf16
values: the int32 key cost 1.93 ms there (SEAM_EVICT_KEY32=1).
SEAM_EVICT_PADDED=1 keeps the padded path (the switch for A/B runs).
"""

from __future__ import annotations

import os

import torch

_err = None


def available() -> bool:
    return not os.environ.get("SEAM_EVICT_PADDED")


def evicted(idx_old: torch.Tensor, val_old: torch.Tensor,
            idx_new: torch.Tensor):
    """sparse.evicted_values with its mask: (val_old where idx_old's
    feature is absent from idx_new, else 0; the bool mask of the absent).
    On CUDA the one-launch kernel of sparse.evicted_values (stream_ops),
    else its torch chain."""
    from seam.kernels import stream_ops
    if stream_ops.evict_usable(idx_old, val_old, idx_new):
        return stream_ops.evicted_values_mask(idx_old, val_old, idx_new)
    pos = torch.searchsorted(idx_new.contiguous(), idx_old.contiguous())
    pos = pos.clamp(max=idx_new.shape[-1] - 1)
    gone = torch.gather(idx_new, -1, pos) != idx_old
    return val_old * gone, gone


_dep_ext = None
_dep_err: Exception | None = None


def _dep_load():
    """cuda/evict_dep.cu (one merge site's deposit, both ways)."""
    global _dep_ext, _dep_err
    if _dep_ext is not None or _dep_err is not None:
        return _dep_ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build")
        os.makedirs(bdir, exist_ok=True)
        _dep_ext = load(name="seam_evict_dep",
                        sources=[os.path.join(d, "evict_dep.cu")],
                        extra_cuda_cflags=["-O3"], verbose=False,
                        build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _dep_err = e
    return _dep_ext


def deposit_usable(idx_old, val_old, idx_new, alpha) -> bool:
    return (val_old.is_cuda and not os.environ.get("SEAM_EVICT_DEP_REF")
            and val_old.dtype in (torch.float32, torch.bfloat16)
            and idx_old.dtype == torch.int32 and idx_new.dtype == torch.int32
            and idx_old.shape == val_old.shape
            and idx_old.shape[:-1] == idx_new.shape[:-1]
            and idx_new.shape[-1] > 0 and alpha.dtype == torch.float32
            and alpha.dim() == 1 and _dep_load() is not None)


class _DepositFn(torch.autograd.Function):
    """(val_old * gone) * alpha[site].to(val dtype) and the mask in one
    launch; backward one launch + the alpha gradient's sum (cuda/
    evict_dep.cu). The forward and d val_old bit-identical to the chain
    (evicted_values_mask, select, cast, multiply: four launches forward,
    ~7 backward, four autograd nodes per merge site); d alpha at fp32
    rounding (its sum's order)."""

    @staticmethod
    def forward(ctx, idx_old, val_old, idx_new, alpha, site):
        vo = val_old.contiguous()
        dep, gone = _dep_load().dep_fwd(idx_old.contiguous(), vo,
                                        idx_new.contiguous(), alpha, site)
        ctx.save_for_backward(vo, gone, alpha)
        ctx.site = site
        ctx.mark_non_differentiable(gone)
        return dep, gone

    @staticmethod
    def backward(ctx, ddep, _dgone):
        vo, gone, alpha = ctx.saved_tensors
        dval, dalpha = _dep_load().dep_bwd(ddep.contiguous(), vo, gone,
                                           alpha, ctx.site)
        return None, dval, None, dalpha, None


def deposit(idx_old, val_old, idx_new, alpha, site: int):
    """(the site's deposit (val_old * gone) * alpha[site], the bool mask of
    the evicted) for reference/block._evict_deposit under evict_fused.
    SEAM_EVICT_DEP_REF=1: the chain (evicted() and the multiply)."""
    if deposit_usable(idx_old, val_old, idx_new, alpha):
        return _DepositFn.apply(idx_old, val_old, idx_new, alpha, int(site))
    ev, gone = evicted(idx_old, val_old, idx_new)
    return ev * alpha[site].to(val_old.dtype), gone


class _DensifyCounted(torch.autograd.Function):

    @staticmethod
    def forward(ctx, idx, vhat, cnt_nz, cnt_ev, table, scale):
        from seam.kernels.densify import densify_fwd_counted
        ctx.save_for_backward(idx, cnt_ev, table)
        ctx.scale = scale
        return densify_fwd_counted(idx, vhat, cnt_nz, table, scale)

    @staticmethod
    def backward(ctx, dh):
        from seam.kernels.densify import densify_bwd_counted
        idx, cnt_ev, table = ctx.saved_tensors
        return (None, densify_bwd_counted(idx, dh, cnt_ev, table, ctx.scale),
                None, None, None, None)


def usable(ec: torch.Tensor, table: torch.Tensor) -> bool:
    from seam.kernels.densify import counted_ok
    return available() and counted_ok(ec, table)


def _select(ic, ec, gone):
    """(ids, values, nonzero counts, evicted counts) with each token's
    slots in the order nonzero deposits / evicted zeros / survivors, cut at
    the widest evicted count; None when the micro-batch evicted nothing.

    The key is an integer: the bits of |value| (order-preserving for
    magnitudes; int16 for bf16 values, int32 otherwise, NaN clamped below
    the type's maximum) + 1 on evicted slots, so a nonzero deposit is >= 2
    (a deposit is nonzero only where evicted), an evicted zero is 1 and a
    survivor 0."""
    cnt_ev = gone.sum(-1, dtype=torch.int32)
    # One host read per micro-batch, the forward's only one. NEGATIVE
    #: cutting every token at the full width instead (no read,
    # so the host could issue the backward while the GPU finishes the
    # forward) was slower, 1,544-1,580 against 1,533-1,566 ms per step on
    # one rank without the phase timer: the step is GPU-paced, and the full
    # width adds ~0.5 GB of gathers per micro-batch.
    n = int(cnt_ev.max())
    if n == 0:
        return None
    W = ec.shape[-1]
    kp = min(W, (n + 63) // 64 * 64)
    if (ec.dtype == torch.bfloat16 and W <= 6144
            and not os.environ.get("SEAM_EVICT_KEY32")
            and not os.environ.get("SEAM_EVICT_SELECT_TOPK")):
        from seam.kernels.densify import _dc_load
        ext = _dc_load()
        if ext is not None:
            # the same 16-bit key sorted per token in one block radix sort
            # (stable: equal keys in slot order, which is torch.topk's
            # order here: the positions came out equal on the step-23
            # capture, 8,192 tokens, kp 1,216); 0.857 -> 0.415 ms for the
            # key and the top-k (cuda/densify_counted.cu ev_select).
            # SEAM_EVICT_SELECT_TOPK=1: the key and torch.topk.
            sel = ext.ev_select(ec.detach().contiguous(), gone.contiguous(),
                                kp)
            cnt_nz = (ec != 0).sum(-1, dtype=torch.int32)
            return ic.gather(-1, sel), ec.gather(-1, sel), cnt_nz, cnt_ev
    if ec.dtype == torch.bfloat16 and not os.environ.get("SEAM_EVICT_KEY32"):
        # the bf16 magnitude's 15 bits: an int16 key (half the radix
        # passes of the int32 one; same order, ties included)
        key = (ec.detach().view(torch.int16) & 0x7FFF).clamp(max=0x7FFE) \
            + gone
    else:
        key = ec.detach().float().abs().view(torch.int32) \
            .clamp(max=0x7FFFFFFE) + gone
    sel = key.topk(kp, dim=-1).indices
    cnt_nz = (ec != 0).sum(-1, dtype=torch.int32)
    return ic.gather(-1, sel), ec.gather(-1, sel), cnt_nz, cnt_ev


def evict_densify(ic, ec, gone, table, scale):
    """[B, T, d] densified deposits, or None when nothing was evicted.
    gone: the bool mask of evicted slots (ec is zero elsewhere)."""
    s = _select(ic, ec, gone)
    if s is None:
        return None
    return _DensifyCounted.apply(s[0], s[1], s[2], s[3], table, scale)


def stages(ic, ec, gone, table, scale, dE):
    """(name, thunk) pairs, one per stage, for timing the stages apart."""
    from seam.kernels.densify import densify_bwd_counted, densify_fwd_counted
    ic2, ec2, cnt_nz, cnt_ev = _select(ic, ec, gone)
    return [
        ("counts + key + top-k + gathers", lambda: _select(ic, ec, gone)),
        ("densify fwd (to the nonzero count)",
         lambda: densify_fwd_counted(ic2, ec2, cnt_nz, table, scale)),
        ("densify bwd (to the evicted count)",
         lambda: densify_bwd_counted(ic2, dE, cnt_ev, table, scale)),
    ]
