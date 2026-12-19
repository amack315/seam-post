"""The gate's selection scores (fp64-capable reference).

The MLP's output support is chosen by a learned sparse linear map G with
fan-out Delta (mlp_delta): every active input feature i promotes the
targets adj[i, s] with weights gadj[i, s],

    gate_j = sum_{i in supp(x), s: adj[i, s] = j} gadj[i, s] x_hat_i
    S      = TopK(gate)            (|gate|, or the signed gate under pos_sel)

SUMMED OVER DUPLICATE TARGETS, not deduplicated: two active inputs that
promote the same target add, which is what makes G a linear map. Slot 0 of
every row is the identity (adj[i, 0] = i), so every active feature is its
own candidate and the residual merge is part of the same selection.

gate_scores is the oracle of the fused selection (cuda/gate_fwd.cu via
kernels/gate_cuda.py) and the selection step of the MLP's fp64 reference
(reference/gated_sparse_mlp.py); the push MLP and the circuits analysis
call it too.
"""

from __future__ import annotations

import torch

from seam.sparse import rms_normalize


def gate_scores(idx, val, gain, adj, gadj, eps=0.0, diag_unit=False):
    """The gate, its residual, and the candidate ids, all [N, U].

    Returns (cand_sorted, gate, residual, is_last) where `gate` and `residual`
    are the SEGMENT SUMS over duplicate targets, broadcast to every member of
    the group, and `is_last` marks the one slot per group that represents it.

    `diag_unit=True` makes slot 0 (the diagonal, an invariant of seam.rewire)
    contribute `g_ii * 1` instead of `g_ii * x_hat_i`, which is what makes the
    init exactly support-preserving.
    """
    K = idx.shape[-1]
    D = adj.shape[1]
    lead = idx.shape[:-1]
    vhat = rms_normalize(idx, val, gain, eps=eps)                  # [N, K]

    il = idx.long()
    cand = adj[il].reshape(*lead, K * D)                           # [N, U]
    gw = gadj[il].reshape(*lead, K * D).to(vhat.dtype)             # [N, U]
    # slot uu belongs to input uu // D at fan-out position uu % D
    sl = torch.arange(K * D, device=idx.device) % D
    xrep = vhat.repeat_interleave(D, dim=-1)                       # [N, U]
    if diag_unit:
        xrep = torch.where(sl == 0, torch.ones_like(xrep), xrep)
    contrib = gw * xrep

    cand_s, order = cand.sort(-1)
    contrib_s = contrib.gather(-1, order)

    is_first = torch.ones_like(cand_s, dtype=torch.bool)
    is_first[..., 1:] = cand_s[..., 1:] != cand_s[..., :-1]
    is_last = torch.ones_like(cand_s, dtype=torch.bool)
    is_last[..., :-1] = cand_s[..., 1:] != cand_s[..., :-1]

    gid = is_first.long().cumsum(-1) - 1                           # [N, U]
    gsum = torch.zeros_like(contrib_s).scatter_add_(-1, gid, contrib_s)
    # THE RESIDUAL OF CANDIDATE j IS THE INPUT'S VALUE OF FEATURE j (0 when
    # j is not in the input support): matched BY ID, which is what the
    # fused kernel does (cuda/gate_fwd.cu "residual: input k's value lands
    # on the slot holding feature idx[k], if any"). It was attached to
    # slot 0's TARGET in an earlier version, which is the same thing only while
    # slot 0 of every active row is the identity. Under head attention
    # that fails: an attention row (i, h) has core i at slot 0
    # (heads.init_head_gate; the MLP writes core ids only), so the
    # attention feature's value was added to core i as a second residual.
    # Invisible at init-scale test shapes, 24 nats on a trained recipe
    # checkpoint (tests/test_gate_residual.py).
    il_ = il.contiguous()
    cl = cand_s.long().contiguous()
    pos = torch.searchsorted(il_, cl).clamp_(max=K - 1)
    hit = il_.gather(-1, pos) == cl
    res = torch.where(hit, val.gather(-1, pos), torch.zeros_like(contrib_s))
    return cand_s, gsum.gather(-1, gid), res, is_last
