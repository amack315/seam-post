"""Readout: final RMSNorm -> parity-hash densify to R^{d_u} -> dense vocab
GEMM + torch cross-entropy.

The densify Function is shared with the attention path (bit-packed Triton
kernel on CUDA, chunked einsum elsewhere).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from seam.sparse import rms_normalize


def densify_unembed(
    idx: torch.Tensor,      # [B, T, K] int32
    vhat: torch.Tensor,     # [B, T, K]
    table: torch.Tensor,    # [m, d] ±1 sign table
) -> torch.Tensor:
    """z = (1/sqrt(K)) Σ_k vhat_k table[i_k]. The 1/sqrt(K) (unit-variance
    output for an rms-normalized stream) rides in the kernel epilogue."""
    from seam.attention import _Densify
    K = idx.shape[-1]
    return _Densify.apply(idx, vhat, table, K ** -0.5)


def unembed_logits(
    idx: torch.Tensor,
    val: torch.Tensor,
    gain: torch.Tensor,     # [m] final-norm gain
    table: torch.Tensor,    # [m, d]
    w_u: torch.Tensor,      # [vocab_padded, d]
    eps: float = 0.0,
    extra: torch.Tensor | None = None,   # [.., d] eviction accumulator
    z_hook=None,    # called with dLoss/dz in the backward (meta_rewire)
) -> torch.Tensor:
    vhat = rms_normalize(idx, val, gain, eps)
    z = densify_unembed(idx, vhat, table)
    if extra is not None:
        z = z + extra.to(z.dtype)        # config.evict_dump
    if z_hook is not None and z.requires_grad:
        z.register_hook(z_hook)
    return z @ w_u.t()


def ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy in fp32; padded vocab rows never appear as targets.

    On CUDA the loss and its gradient come from kernels/ce_cuda (fp32
    arithmetic on the stored logits: no fp32 copy of the [tokens, vocab]
    logits, no fp32 gradient of that size), equal to the torch expression
    below at fp32 rounding; SEAM_CE_REF=1 keeps the torch expression."""
    from seam.kernels import ce_cuda
    lg, tg = logits.flatten(0, -2), targets.reshape(-1)
    if ce_cuda.usable(lg, tg):
        return ce_cuda.ce_loss(lg, tg)
    return F.cross_entropy(logits.float().flatten(0, -2), targets.reshape(-1))
