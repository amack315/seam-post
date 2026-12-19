"""The gate's rewiring statistics, as Triton kernels: the evidence on the
tracked slots (gate_evidence) and the nomination reservoir (nominate).

Both read, per token, the active inputs (idx, val -> x_hat_i) and the
selected targets with their gradients (oi, ddg = delta_j):

  * gate_evidence adds delta_j x_hat_i (and its square) onto every TRACKED
    slot (i, s) whose target adj_track[i, s] was selected: the swap test's
    evidence for live and shadow edges (seam/swap_test.py).
  * nominate feeds a weighted reservoir per row with (i, j) pairs of
    targets j the row does not track yet: Efraimidis-Spirakis A-Res, key
    |delta_j x_hat_i| / Exp(1), so a target is sampled in proportion to
    (occurrences x magnitude) (_nominate's docstring). unpack_reservoir
    decodes a row's slots.

On CUDA the gate's own backward (cuda/gate_bwd via kernels/gate_cuda.py)
does both in one pass; these kernels serve the other tables (W_Q's
nomination, seam/heads.py) and are the gate kernel's reference
(tests/test_gate.py). cuda/nominate.cu is nominate's fast path.
"""

from __future__ import annotations

import os as _os

import torch
import triton
import triton.language as tl


@triton.jit
def _bwd_gate(idx_ptr, val_ptr, gain_ptr, gadj_ptr, adj_ptr, oi_ptr, ddg_ptr,
              dgadj_ptr, sq_ptr, dvh_ptr, eps,
              K: tl.constexpr, D: tl.constexpr, KO: tl.constexpr,
              BK: tl.constexpr, DIAG_UNIT: tl.constexpr,
              WRITE_DVH: tl.constexpr, WANT_SQ: tl.constexpr):
    """The gate's own gradient, over all U candidate slots.

    `dL/dg_{i,s} = delta_j * x_hat_i` with j = adj[i, s], nonzero only when j
    SURVIVED. Finding that is a membership test of each slot's target against
    the token's KO ascending survivor ids: a branchless binary search, log2(KO)
    = 7 steps against the KO a linear scan needs.

    TILED OVER INPUTS, [BK, D] per program. One program per (token, input) is
    the shape that measured 1.9G row-touches/s --
    latency-bound, since the transaction rather than the byte is the unit. A
    [BK, D] tile amortizes the KO-wide survivor loads over BK rows and was 6.2x
    faster there.

    Also produces the gate's half of dx_hat, `sum_s delta_{adj[i,s]} g_{i,s}`
    (WRITE_DVH).
    """
    n = tl.program_id(0)
    b = tl.program_id(1)
    kk = tl.arange(0, K)
    v = tl.load(val_ptr + n * K + kk).to(tl.float32)
    r = 1.0 / tl.sqrt(tl.maximum(tl.sum(v * v) / K, 1e-30) + eps)

    kb = b * BK + tl.arange(0, BK)
    i = tl.load(idx_ptr + n * K + kb).to(tl.int64)
    xi = tl.load(val_ptr + n * K + kb).to(tl.float32) * r \
        * tl.load(gain_ptr + i).to(tl.float32)
    ss = tl.arange(0, D)
    off = i[:, None] * D + ss[None, :]
    c = tl.load(adj_ptr + off)

    lo = tl.zeros([BK, D], dtype=tl.int32)
    width = KO
    while width > 1:
        half = width // 2
        mid = lo + half
        pv = tl.load(oi_ptr + n * KO + mid.to(tl.int64))
        lo = tl.where(pv <= c, mid, lo)
        width = width - half
    found = tl.load(oi_ptr + n * KO + lo.to(tl.int64)) == c
    dg = tl.where(found, tl.load(ddg_ptr + n * KO + lo.to(tl.int64)), 0.0)

    xs = xi[:, None] + tl.zeros([BK, D], dtype=tl.float32)
    if DIAG_UNIT:
        xs = tl.where(ss[None, :] == 0, 1.0, xs)
    contrib = dg * xs
    tl.atomic_add(dgadj_ptr + off, contrib)
    if WANT_SQ:
        # second moment of the SAME observations: the t-statistic
        # |E[g]| / sqrt(E[g^2]) is what promotion ranks in v2 -- one freak
        # token inflates the denominator with its numerator and self-discounts
        tl.atomic_add(sq_ptr + off, contrib * contrib)
    if WRITE_DVH:
        # only the FORWARD slots feed dx_hat; a shadow slot is invisible to the
        # forward by construction and must not contribute to the input gradient
        gw = tl.load(gadj_ptr + off).to(tl.float32)
        if DIAG_UNIT:
            gw = tl.where(ss[None, :] == 0, 0.0, gw)
        tl.store(dvh_ptr + n * K + kb, tl.sum(dg * gw, 1))


def gate_evidence(idx, val, gain, adj_track, oi, ddg, ev, ev2, eps=0.0):
    """Accumulate `sum_t delta_j x_hat_i` onto the TRACKED slots.

    The same kernel as the forward-edge gradient, pointed at the wider tracked
    adjacency and writing evidence instead of a parameter gradient. That is the
    whole re-wiring statistic: a covariance between "target j turned out to be
    worth writing here" and "input i was active here", accumulated exactly on
    every slot we can afford to remember.

    `WRITE_DVH=False`: a shadow slot is invisible to the forward, so it must not
    feed the input gradient.
    """
    N, K = idx.shape
    C, KO = adj_track.shape[1], oi.shape[1]
    BK = min(32, K)
    # NOTE fp32 atomics: evidence is NOT bitwise rerun-reproducible (unlike the
    # int32 sketch). It feeds a top-k over accumulated windows, where last-bit
    # drift can flip near-ties -- accepted.
    _bwd_gate[(N, K // BK)](
        idx.contiguous(), val.float().contiguous(), gain,
        adj_track, adj_track, oi, ddg, ev, ev2, ev, eps,
        K=K, D=C, KO=KO, BK=BK, DIAG_UNIT=False, WRITE_DVH=False,
        WANT_SQ=True, num_warps=4)
    return ev


@triton.jit
def _nominate(idx_ptr, val_ptr, gain_ptr, oi_ptr, ddg_ptr, res_ptr, eps, seed,
              K: tl.constexpr, KO: tl.constexpr, P: tl.constexpr,
              BK: tl.constexpr, PD: tl.constexpr):
    """WEIGHTED-RESERVOIR nomination (v2; Efraimidis-Spirakis A-Res).

    v1 kept the largest single |delta x| observation per slot -- a
    max-statistic, i.e. an outlier hunter: the window's winner was typically
    one freak token. v2 gives each observation a RANDOMIZED priority

        key = w / e,   w = |delta_j x_i|,   e ~ Exp(1) from a per-observation
                                                hash of (seed, token, slot, j)

    and keeps the max KEY. Properties (both exact, not approximations):
      * a target observed n times with weight w has the max of n draws, which
        is distributed as ONE draw with weight n*w -- so the reservoir samples
        proportional to (occurrence count x magnitude), as specified;
      * max is mergeable, so the cross-rank all_reduce(MAX) still yields a
        correct weighted sample over the union of all ranks' streams.
    A freak token now holds one lottery ticket with a big weight, not a
    guaranteed win. Cost over v1: a hash and a divide per pair, in a kernel
    that is compare-bound.

    Packing unchanged: bits 62..31 fp32 key (nonneg floats sort correctly),
    bit 30 sign of g (kept for the unpack ABI; v2 seeds evidence at ZERO so
    the payload magnitude is never consumed), bits 29..0 target id.
    """
    n = tl.program_id(0)
    b = tl.program_id(1)
    kk = tl.arange(0, K)
    v = tl.load(val_ptr + n * K + kk).to(tl.float32)
    r = 1.0 / tl.sqrt(tl.maximum(tl.sum(v * v) / K, 1e-30) + eps)

    kb = b * BK + tl.arange(0, BK)
    i = tl.load(idx_ptr + n * K + kb).to(tl.int64)
    xi = tl.load(val_ptr + n * K + kb).to(tl.float32) * r \
        * tl.load(gain_ptr + i).to(tl.float32)

    pp = tl.arange(0, P)
    best = tl.zeros([BK, P], dtype=tl.int64)
    for t in tl.static_range(PD):
        j = tl.load(oi_ptr + n * KO + t)
        d = tl.load(ddg_ptr + n * KO + t)
        # a zero-gradient target (the padding of a deduplicated target
        # list) has w = 0 everywhere and cannot change best: skip it
        if d != 0:
            g = d * xi                                # [BK]
            w = tl.abs(g)
            # per-observation exponential draw: splitmix-ish hash of
            # (seed, token n, input lane, target j) -> u in (0,1) -> e = -ln u
            # seed and n are scalars; kb/j are tensors -- mix with int64 tensor ops
            h = (kb.to(tl.int64) * 2654435761 + j.to(tl.int64) * 40503
                 + seed * 805459861 + n * 2097593)
            h = (h ^ (h >> 16)) * 73244475
            h = h ^ (h >> 16)
            u = (h % 16777216).to(tl.float32) * 5.9604645e-08 + 2.9802322e-08
            u = tl.where(u <= 0, 1e-7, u)     # % can be negative in triton
            e = -tl.log(u)                                # Exp(1), in (~3e-8, 17)
            key = w / e                                   # [BK] nonneg fp32
            kbits = key.to(tl.uint32, bitcast=True).to(tl.int64) << 31
            pack = kbits | (tl.where(g < 0, 1, 0).to(tl.int64) << 30) | j.to(tl.int64)
            # a weight-0 observation (zero-valued stream entry, or no gradient)
            # is no evidence: its key-0 pack would still beat an empty slot
            pack = tl.where(w > 0, pack, 0)
            slot = ((j.to(tl.int64) * 0x9E3779B1) & 0x7FFFFFFF) % P
            hit = pp[None, :] == slot
            best = tl.where(hit & (pack[:, None] > best), pack[:, None], best)
    tl.atomic_max(res_ptr + i[:, None] * P + pp[None, :], best,
                  mask=best > 0)


@triton.jit
def _nominate_t(idx_ptr, val_ptr, gain_ptr, oi_ptr, ddg_ptr, res_ptr, eps,
                seed, K: tl.constexpr, KO: tl.constexpr, P: tl.constexpr,
                BK: tl.constexpr, PD: tl.constexpr):
    """_nominate with its target loop rolled (tl.range instead of
    static_range) and each atomic max issued only where the tile beats the
    slot's current value. Same expressions, same tile orientation and
    warps, so the same lowered arithmetic: the reservoir is bit-identical
    (tests/test_nominate.py; SEAM_NOMINATE_REF=1 runs _nominate).

    Measured on a real-text capture of the W_Q
    nomination at step 23 (8,192 tokens, pool 32, 32 targets after the cut
    of which ~12 nonzero), ms per call at layers 23 / 12 / 0:
    0.64 / 0.77 / 0.35 -> 0.28 / 0.31 / 0.19. The full unroll of 32
    iterations, each behind a data-dependent branch, was the cost: with
    the atomics cut the original took the same time (0.64), with the
    draws cut 0.34 at a denser tile.
    The read-before-atomic is exact: the reservoir only grows during the
    kernel, so a value read is never above the final one; >99% of the max
    operations change nothing there (-1%).
    NEGATIVE / NOT TAKEN: (1) the tile transposed to [P, BK] with 2 warps
    (input lanes on the fast axis; each lane's draw computed by one thread
    instead of being replicated across 32) plus the read-before-atomic
    took 0.09 / 0.095 / 0.07, but its keys differ from _nominate's in the
    last bits for ~2% of slots on random inputs (equal on the capture),
    which can change which target holds a slot: a different sample, not
    taken. (Found later: tl.sum's butterfly leaves each lane with its own
    total in the last bit, its first step being fma(v_l, v_l, a_{l^16}),
    and the [BK, P] tile computes the draw of candidate (k, slot p) on lane
    p with that lane's r; another tile shape pairs other lanes' r. With
    bf16-valued coefficients (the recipe's) the sum is usually exact and
    the lanes agree, hence the equality on the capture. cuda/nominate.cu
    reproduces the pairing exactly.) The same holds for this orientation at 1 warp. (2) The draws
    for 4 or 8 targets at once as a [BK, TC] tile with the slot-wise max
    as a reduction: 2.1-2.5. (3) The targets loaded once into registers
    and picked per iteration, and stopping at the count of nonzero
    targets: within 2%. (4) 8 or 16 warps: slower."""
    n = tl.program_id(0)
    b = tl.program_id(1)
    kk = tl.arange(0, K)
    v = tl.load(val_ptr + n * K + kk).to(tl.float32)
    r = 1.0 / tl.sqrt(tl.maximum(tl.sum(v * v) / K, 1e-30) + eps)
    kb = b * BK + tl.arange(0, BK)
    i = tl.load(idx_ptr + n * K + kb).to(tl.int64)
    xi = tl.load(val_ptr + n * K + kb).to(tl.float32) * r \
        * tl.load(gain_ptr + i).to(tl.float32)
    pp = tl.arange(0, P)
    best = tl.zeros([BK, P], dtype=tl.int64)
    for t in tl.range(0, PD):
        j = tl.load(oi_ptr + n * KO + t)
        d = tl.load(ddg_ptr + n * KO + t)
        if d != 0:
            g = d * xi                                # [BK]
            w = tl.abs(g)
            h = (kb.to(tl.int64) * 2654435761 + j.to(tl.int64) * 40503
                 + seed * 805459861 + n * 2097593)
            h = (h ^ (h >> 16)) * 73244475
            h = h ^ (h >> 16)
            u = (h % 16777216).to(tl.float32) * 5.9604645e-08 + 2.9802322e-08
            u = tl.where(u <= 0, 1e-7, u)
            e = -tl.log(u)
            key = w / e
            kbits = key.to(tl.uint32, bitcast=True).to(tl.int64) << 31
            pack = kbits | (tl.where(g < 0, 1, 0).to(tl.int64) << 30) \
                | j.to(tl.int64)
            pack = tl.where(w > 0, pack, 0)
            slot = ((j.to(tl.int64) * 0x9E3779B1) & 0x7FFFFFFF) % P
            hit = pp[None, :] == slot
            best = tl.where(hit & (pack[:, None] > best), pack[:, None], best)
    ptr = res_ptr + i[:, None] * P + pp[None, :]
    cur = tl.load(ptr, mask=best > 0, other=0)
    tl.atomic_max(ptr, best, mask=best > cur)


_nom_ext = None
_nom_err = None


def _nom_load():
    """cuda/nominate.cu (the nomination, one warp per token)."""
    global _nom_ext, _nom_err
    if _nom_ext is not None or _nom_err is not None:
        return _nom_ext
    try:
        from torch.utils.cpp_extension import load
        d = _os.path.join(_os.path.dirname(__file__), "cuda")
        bdir = _os.path.join(d, ".torch_ext_build")
        _os.makedirs(bdir, exist_ok=True)
        _nom_ext = load(name="seam_nominate",
                        sources=[_os.path.join(d, "nominate.cu")],
                        extra_cuda_cflags=["-O3"], verbose=False,
                        build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _nom_err = e
    return _nom_ext


def nominate(idx, val, gain, oi, ddg, res, seed=0, p_d=32, eps=0.0):
    """Feed the reservoir from this batch's (input, survivor) pairs.

    Truncates the target side to the top-`p_d` |ddg| per token before the
    kernel (heavy-tailed delta: the tail cannot win a max)."""
    N, K = idx.shape
    KO = oi.shape[1]
    P = res.shape[1]
    pd = min(p_d, KO)
    if pd < KO:
        # narrow rows: a full sort beats torch.topk ([16k, 64] k=32 on an
        # H200: topk is ~2x a sort at widths <= 256)
        key = ddg.abs()
        top = key.sort(dim=1, descending=True).indices[:, :pd] \
            if KO <= 256 else key.topk(pd, dim=1).indices
        oi_t = torch.gather(oi, 1, top).contiguous()
        ddg_t = torch.gather(ddg, 1, top).contiguous()
    else:
        oi_t, ddg_t = oi.contiguous(), ddg.contiguous()
    BK = min(32, K)
    if (K == 32 and P == 32 and pd <= 32 and idx.is_cuda
            and not _os.environ.get("SEAM_NOMINATE_REF")
            and not _os.environ.get("SEAM_NOMINATE_TRITON")
            and _nom_load() is not None):
        # cuda/nominate.cu: the same draws bit for bit, a warp per token
        # (the Triton arithmetic as lowered, incl. its per-lane r; 0.28 ->
        # ~0.04 ms per call on the step-23 capture, the reservoir equal);
        # SEAM_NOMINATE_TRITON=1: _nominate_t, SEAM_NOMINATE_REF=1:
        # _nominate
        _nom_load().nominate(idx.int().contiguous(),
                             val.float().contiguous(),
                             gain.float().contiguous(),
                             oi_t.int().contiguous(),
                             ddg_t.float().contiguous(), res, float(eps),
                             int(seed))
        return
    if _os.environ.get("SEAM_NOMINATE_REF"):    # the original kernel
        _nominate[(N, K // BK)](idx.contiguous(), val.float().contiguous(),
                                gain, oi_t, ddg_t, res, eps, int(seed),
                                K=K, KO=pd, P=P, BK=BK, PD=pd, num_warps=4)
        return
    _nominate_t[(N, K // BK)](idx.contiguous(), val.float().contiguous(),
                              gain, oi_t, ddg_t, res, eps, int(seed),
                              K=K, KO=pd, P=P, BK=BK, PD=pd, num_warps=4)


def unpack_reservoir(res):
    """[m, P] int64 -> (ids int32, signed priority fp32); empty slots id=-1."""
    ids = (res & ((1 << 30) - 1)).to(torch.int32)
    mag = ((res >> 31) & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
    sign = torch.where((res >> 30) & 1 == 1, -1.0, 1.0)
    ids = torch.where(res > 0, ids, torch.full_like(ids, -1))
    return ids, mag * sign
