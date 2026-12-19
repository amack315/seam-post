"""Support-set helper of the MLP site: where an input feature's residual
landed in the output support."""

from __future__ import annotations

import torch


def _residual_slot(oi, idx):
    """[N, K] int32: which output slot input k's residual value landed on, or -1
    if the selection dropped that feature.

    Both rows are ascending and distinct, so this is a merge, and torch's batched
    `searchsorted` is the right primitive (batch-global torch primitives beat
    per-token kernels at these shapes). The clamp is only to keep the
    gather in bounds when idx_k exceeds every selected feature; the equality test
    rejects that slot anyway.
    """
    p = torch.searchsorted(oi.contiguous(), idx.contiguous())
    pc = p.clamp_(max=oi.shape[-1] - 1)
    return torch.where(oi.gather(-1, pc) == idx, pc, -torch.ones_like(pc))
