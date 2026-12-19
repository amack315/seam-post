"""In-training cross-rank sync check.

DDP keeps parameters identical only through identical updates from averaged
gradients; it never re-syncs parameters or buffers (`broadcast_buffers=False`
in train.py). Anything written outside that path -- the rewiring refreshes,
in-place moment edits, a custom optimizer -- must leave every rank with the
same bits, and a rank-local value that leaks into a weight or a decision
splits the ranks silently (as the swap test's install cap once did: an fp32
atomic-order sum). `check_sync` is the guard on real runs: every
`--sync-check-every` steps each rank fingerprints every parameter and every
buffer that must agree, the fingerprints are all-gathered, and any
difference stops the run naming the tensors.

The fingerprint is exact integer arithmetic over the tensor's BITS (16-bit
limbs times small positional weights, summed in int64 with no overflow), so
equal tensors give equal fingerprints on any device and in any reduction
order, and a single flipped bit or a swap of two elements changes it.

Rank-local by design, and skipped: the rewiring evidence and nomination
reservoirs (`*_ev`, `*_ev2`, `ev_track`, `ev2_track`, `*_res`,
`res_track`, and their `_q` K/Q variants). Each rank accumulates them from
its own tokens; a refresh reduces them across ranks before reading them.
Not covered: optimizer state outside the model (a divergence there shows up
in the parameters one step later).
"""

from __future__ import annotations

import re

import torch
import torch.distributed as dist

RANK_LOCAL = re.compile(r"(?:^|_)(?:ev2?|res)(?:_track)?(?:_q)?$")
_INT = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
_CHUNK = 1 << 22


def is_rank_local(name: str) -> bool:
    return bool(RANK_LOCAL.search(name.rsplit(".", 1)[-1]))


@torch.no_grad()
def fingerprint(t: torch.Tensor, chunk: int = _CHUNK) -> torch.Tensor:
    """int64 [2 * n_limbs]: per 16-bit limb of every element's bit pattern,
    the plain sum and the sum weighted by (index mod 32749) + 1. Exact:
    limb < 2^16, weight < 2^15, fewer than 2^32 elements -> < 2^63."""
    x = t.detach().reshape(-1)
    if x.dtype == torch.bool:
        x = x.view(torch.uint8)
    ity = _INT[x.element_size()]
    if x.dtype != ity:
        x = x.view(ity)
    if x.numel() >= 2 ** 32:      # each term < 2^31; the sum must stay < 2^63
        raise ValueError(f"fingerprint: {x.numel()} elements >= 2^32")
    n_limbs = max(1, x.element_size() // 2)
    out = torch.zeros(2 * n_limbs, dtype=torch.int64, device=x.device)
    for s in range(0, x.numel(), chunk):
        c = x[s:s + chunk].to(torch.int64)
        w = torch.arange(s, s + c.numel(), device=x.device,
                         dtype=torch.int64).remainder_(32749).add_(1)
        for k in range(n_limbs):
            limb = (c >> (16 * k)) & 0xFFFF
            out[2 * k] += limb.sum()
            out[2 * k + 1] += (limb * w).sum()
    return out


@torch.no_grad()
def state_fingerprints(model: torch.nn.Module):
    """(names, offsets, vector): every parameter and every buffer that must
    agree across ranks, in registration order (identical on every rank)."""
    names, parts, offs = [], [], [0]
    for n, t in list(model.named_parameters()) + list(model.named_buffers()):
        if is_rank_local(n):
            continue
        f = fingerprint(t)
        names.append(n)
        parts.append(f)
        offs.append(offs[-1] + f.numel())
    dev = parts[0].device if parts else torch.device("cpu")
    vec = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.int64,
                                                     device=dev)
    return names, offs, vec


@torch.no_grad()
def check_sync(model: torch.nn.Module, step: int) -> None:
    """Collective: every rank must call it at the same step. Raises
    RuntimeError on EVERY rank (they all see the same gathered table) when
    any checked tensor differs between ranks."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    W = dist.get_world_size()
    if W == 1:
        return
    names, offs, vec = state_fingerprints(model)
    table = [torch.empty_like(vec) for _ in range(W)]
    dist.all_gather(table, vec)
    bad = []
    for i, n in enumerate(names):
        a, b = offs[i], offs[i + 1]
        ref = table[0][a:b]
        ranks = [r for r in range(1, W) if not torch.equal(table[r][a:b], ref)]
        if ranks:
            bad.append(f"{n} (ranks {ranks} differ from rank 0)")
    if bad:
        raise RuntimeError(
            f"ranks out of sync at step {step}: {len(bad)} tensor(s): "
            + "; ".join(bad[:12]) + (" ..." if len(bad) > 12 else ""))
