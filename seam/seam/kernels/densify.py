"""Triton parity-hash densify: h = (1/sqrt(K)) sum_k vhat_k * table[idx_k].

Packed-table and on-the-fly variants. Called for the pool hash of every
attention layer, the readout, and the eviction-dump deposits. The original
torch path gathered full [m, d] bf16 sign rows: measured 14.3 ms against a
0.54 ms roofline (26x off) at B=16, T=1024.

The torch path gathers full [m, d] bf16 sign rows (2 KB/feature); at pilot
scale that is ~1 GB of HBM traffic per 128-token chunk and dominates the
step (27% in one profile). Signs are one bit, so here the table
is packed to int32 words ([m, d/32], 128 B/feature — 16x less traffic) and
unpacked in registers.

Accumulation is fp32 (matches the cuBLAS-accumulated einsum path; bitwise on
sign-valued suites where every sum is a small integer). Forward computes h
per (token, d-tile); backward computes d_vhat per token by the transposed
reduction. The packed table is cached per (data_ptr, device) of the bf16
sign table, which is a fixed model buffer that lives for the process.

ON-THE-FLY CODES (the [m, *] tables are the large-m
blocker). The codes were never free-standing data: phi_i = R(M bits(i)) with
M in F_2^{d x r} (hash.sample_M), so the [m, d] table -- and the [m, d/32]
packed copy above -- are pure caches of a function whose true description is
M: d int32 row masks, 4 KB at d=1024 (config caps m <= 2^24, so r <= 24 fits
int32). HASH_MODE="otf" regenerates each sign IN-REGISTERS as
popcount(mask[dim] & feature_id) << 31 instead of gathering packed words:
the kernel then touches no m-sized object at all, which is what unblocks
m >> 2^24. BITWISE-IDENTICAL to the packed path: the same
sign bits feed the same XOR trick, and the fp32 additions are in the same
order BECAUSE both modes share one autotuned tile config per (K, D) -- OTF
is deliberately NOT in the autotune key; different BK groupings differ in
the last ulp on general bf16 inputs (see the in-kernel note). Pinned by
tests/test_densify_otf.py.

MEASURED (1x H100 NVL, triton 3.7.1, kernel and
recipe-shaped step benches): OTF LOSES -- 0.54-0.82x per kernel at every
production shape and every m up to 2^24, uniform AND zipf ids, and -13%%
of a full recipe-shaped step. These kernels are int-ALU/latency-bound, not
table-bandwidth-bound: the packed gather (128 B/feature at d=1024) rides
L2 even at m=2^24 while POPC+AND adds two ops per (feature, dim) to a
3-op inner loop. So the DEFAULT STAYS "packed"; "otf" is the escape hatch
for m where even the packed table is unaffordable. The MEMORY fix that
follows from the same measurement is different: build the [m, d/32] packed
table straight from M (hash.packed_table) and never materialize the [m, d]
bf16 table -- 16x smaller at full speed. That is the packed representation
(the DEFAULT): the model's phi_table/sign_table buffers ARE
int32 packed tables, packed_for/_code_for pass them through, and the few
float-row consumers unpack gathered rows transiently (hash.unpack_rows).

Masks are DERIVED from the code table and exhaustively VERIFIED against it
once per table (derive_masks: bit k of mask_j = sign of feature 2^k at dim
j, since bits(2^k) = e_k): a table that is not exactly the parity code of
some M -- e.g. a test's random sign table -- fails verification and falls
back to the packed-gather path silently. masks_from_M builds masks straight
from M for callers that never materialize a table (the large-m path).
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

HASH_MODE = os.environ.get("SEAM_HASH_MODE", "packed")  # "packed" | "otf"

_PACKED: dict[tuple, torch.Tensor] = {}
_MASKS: dict[tuple, tuple] = {}


@triton.jit
def _popc_u32(x):
    """Popcount via PTX inline assembly (popc.b32); one instruction/lane.
    (Same helper as sparse-nanogpt's cayley_scoring, where the seed-matrix
    sign-flip GEMM measured faster than any materialized-float table.)"""
    return tl.inline_asm_elementwise(
        "popc.b32 $0, $1;", "=r,r", args=[x.to(tl.uint32)],
        dtype=tl.int32, is_pure=True, pack=1)


def pack_sign_table(table: torch.Tensor) -> torch.Tensor:
    """[m, d] ±1 -> [m, d/32] int32; bit j set where the sign is negative."""
    m, d = table.shape
    assert d % 32 == 0, "d must be a multiple of 32 for packing"
    lanes = torch.arange(32, device=table.device, dtype=torch.int64)
    words = ((table < 0).view(m, d // 32, 32).long() << lanes).sum(-1)
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)


def packed_for(table: torch.Tensor) -> torch.Tensor:
    """Cache the packed table per source tensor.

    The cache key includes data_ptr, so the entry must also hold a REFERENCE
    to the source table: without it the table can be freed, the allocator can
    hand the same address to a different table of the same shape, and the
    cache silently returns the previous packing. That cannot happen in fwa,
    where one sign table lives for the process, but it is immediate as soon as
    two models (or two tests) exist. Caught by tests/test_densify.py.
    """
    if table.dtype == torch.int32:
        return table                    # already the packed representation
    key = (table.data_ptr(), tuple(table.shape), str(table.device))
    hit = _PACKED.get(key)
    if hit is not None and hit[0] is table:
        return hit[1]
    packed = pack_sign_table(table)
    _PACKED[key] = (table, packed)
    return packed


def masks_from_M(M: torch.Tensor) -> torch.Tensor:
    """Packed seed-matrix rows [d] int32 from M [d, r] uint8 bits (LSB-first,
    hash.pack_rows convention). The whole hash in 4 KB at d=1024; the
    large-m entry point that never materializes an [m, *] table."""
    from seam.hash import pack_rows
    masks = pack_rows(M)
    if M.shape[1] > 31:
        raise ValueError(f"r={M.shape[1]} exceeds int32 masks (m <= 2^31)")
    return masks.to(torch.int32)


def derive_masks(table: torch.Tensor) -> torch.Tensor | None:
    """Recover the packed M rows from a parity-generated code table (either
    representation: [m, d] float signs or [m, d/32] int32 packed bits), or
    None if the table is not exactly the parity code of any M.

    bits(2^k) = e_k, so bit k of mask_j is just the sign of feature 2^k at
    dim j. The recovery is then VERIFIED EXHAUSTIVELY (parity of every
    (feature, dim) recomputed and compared -- one pass over the table, once
    per process per table): a random table -- a test's random sign table, or
    a randomly drawn packed table -- fails here and the caller falls
    back to the packed-gather path, so the OTF kernels can never silently
    compute a different code than the table they claim to represent."""
    from seam.hash import _parity, unpack_rows
    m = table.shape[0]
    packed = table.dtype == torch.int32
    d = code_width(table)
    r = max(1, (m - 1).bit_length())
    if r > 31 or m < 2:
        return None
    dev = table.device
    ks = 1 << torch.arange(r, device=dev, dtype=torch.int64)   # ids 2^k < m

    def rows_neg(ids):
        return (unpack_rows(table, ids, torch.int8) < 0) if packed \
            else (table[ids] < 0)

    masks64 = (rows_neg(ks).to(torch.int64) * ks[:, None]).sum(0)   # [d]
    chunk = max(1, (1 << 25) // d)          # ~256 MB int64 transient
    for i0 in range(0, m, chunk):
        idx = torch.arange(i0, min(i0 + chunk, m), device=dev,
                           dtype=torch.int64)
        p = _parity(idx[:, None] & masks64[None, :]) != 0
        if not torch.equal(p, rows_neg(idx)):
            return None
    return masks64.to(torch.int32)


def masks_for(table: torch.Tensor) -> torch.Tensor | None:
    """Cache derive_masks per source tensor (incl. negative results: a
    random table must not pay the verification pass on every call). Same
    identity discipline as packed_for -- hold a reference to the source so
    an allocator-reused data_ptr cannot alias."""
    key = (table.data_ptr(), tuple(table.shape), str(table.device))
    hit = _MASKS.get(key)
    if hit is not None and hit[0] is table:
        return hit[1]
    masks = derive_masks(table)
    _MASKS[key] = (table, masks)
    return masks


def code_width(table: torch.Tensor) -> int:
    """d of a code table in either representation (int32 = packed words)."""
    return table.shape[1] * 32 if table.dtype == torch.int32 else table.shape[1]


def _code_for(table: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """(code tensor, on_the_fly) for the kernels: [d] int32 masks when the
    table verifies as parity-generated and HASH_MODE says so, else the
    [m, d/32] packed table (which an int32 input already IS)."""
    if HASH_MODE == "otf":
        mk = masks_for(table)
        if mk is not None:
            return mk, True
    return packed_for(table), False


_FWD_CONFIGS = [
    triton.Config({"BK": bk, "BD": bd}, num_warps=w)
    for bk in (16, 32, 64) for bd in (32, 64, 128, 256) for w in (1, 2, 4, 8)
]


@triton.autotune(configs=_FWD_CONFIGS, key=["K", "D"])
@triton.jit
def _densify_fwd(
    idx_ptr, vhat_ptr, code_ptr, out_ptr, scale,
    K: tl.constexpr, D: tl.constexpr, OTF: tl.constexpr,
    BK: tl.constexpr, BD: tl.constexpr,
):
    # code_ptr: OTF=0 -> [m, D/32] packed sign words; OTF=1 -> [D] int32
    # seed-matrix row masks (sign regenerated in-registers, no m-sized read)
    pid = tl.program_id(0)          # flattened token
    pid_d = tl.program_id(1)        # d tile
    d_off = pid_d * BD + tl.arange(0, BD)
    wa = pid_d * (BD // 32) + tl.arange(0, BD // 32)
    wmask = wa < D // 32
    lanes = tl.arange(0, 32)
    if OTF:
        mask_d = tl.load(code_ptr + d_off, mask=d_off < D, other=0)
    acc = tl.zeros((BD,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        kmask = ks < K
        feats = tl.load(idx_ptr + pid * K + ks, mask=kmask, other=0)
        vh = tl.load(vhat_ptr + pid * K + ks, mask=kmask, other=0.0).to(tl.float32)
        # sign-apply via fp32 sign-bit XOR: (±1)*x == bitcast(x_bits ^ b<<31)
        # — exact (same additions, no convert/multiply), bitwise-suite safe
        if OTF:
            # parity(mask & id) IS the packed bit (hash.py convention), so
            # both branches build identical sb -- and identical fp32 sums
            # PROVIDED the tile config matches, which is why OTF is NOT in
            # the autotune key: per-mode tuning let the two modes draw
            # different BK, whose different K-block addition trees differ
            # in the last ulp on general bf16 inputs (caught by
            # the bench's torch.equal; sign-valued inputs are order-
            # invariant, so the bitwise suites alone would not have seen
            # it). One shared winner per (K, D) restores unconditional
            # in-process equality. (`popc & 1` kept for explicitness;
            # dropping the AND measured zero gain.)
            sb = (_popc_u32(feats[:, None] & mask_d[None, :]) & 1) << 31
        else:
            # 2-op extract: shift the bit straight to position 31 and mask
            words = tl.load(code_ptr + feats[:, None] * (D // 32) + wa[None, :],
                            mask=kmask[:, None] & wmask[None, :], other=0)
            sb = tl.reshape((words[:, :, None] << (31 - lanes)[None, None, :])
                            & (-2147483648), (BK, BD))
        vb = vh.to(tl.int32, bitcast=True)
        acc += tl.sum((vb[:, None] ^ sb).to(tl.float32, bitcast=True), axis=0)
    tl.store(out_ptr + pid * D + d_off, acc * scale, mask=d_off < D)


@triton.autotune(configs=_FWD_CONFIGS, key=["K", "D"])
@triton.jit
def _densify_bwd(
    idx_ptr, dh_ptr, code_ptr, dv_ptr, scale,
    K: tl.constexpr, D: tl.constexpr, OTF: tl.constexpr,
    BK: tl.constexpr, BD: tl.constexpr,
):
    pid = tl.program_id(0)          # flattened token
    ks = tl.program_id(1) * BK + tl.arange(0, BK)
    kmask = ks < K
    feats = tl.load(idx_ptr + pid * K + ks, mask=kmask, other=0)
    lanes = tl.arange(0, 32)
    acc = tl.zeros((BK,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        d_off = d0 + tl.arange(0, BD)
        dmask = d_off < D
        dh = tl.load(dh_ptr + pid * D + d_off, mask=dmask, other=0.0).to(tl.float32)
        if OTF:
            mask_d = tl.load(code_ptr + d_off, mask=dmask, other=0)
            sb = (_popc_u32(feats[:, None] & mask_d[None, :]) & 1) << 31
        else:
            wa = d0 // 32 + tl.arange(0, BD // 32)
            words = tl.load(code_ptr + feats[:, None] * (D // 32) + wa[None, :],
                            mask=kmask[:, None] & (wa < D // 32)[None, :],
                            other=0)
            sb = tl.reshape((words[:, :, None] << (31 - lanes)[None, None, :])
                            & (-2147483648), (BK, BD))
        db = dh.to(tl.int32, bitcast=True)
        acc += tl.sum((db[None, :] ^ sb).to(tl.float32, bitcast=True), axis=1)
    tl.store(dv_ptr + pid * K + ks, acc * scale, mask=kmask)


# ---------------------------------------------------------------------------
# COUNTED variants: rows whose trailing entries are zero-valued.
# The eviction dump's deposit stream (model._fused_evict_densify) keeps each
# token's nonzero deposits first and pads to the batch's widest token: at 24
# layers a token holds ~900 of them, the widest ~1,100, and the padded width
# was the next power of two, 2,048, so 57% of the densify's work was on
# zeros. Here every token carries its own count and the kernels stop there
# (the forward at the end of the count's BK block: the zeros in it add
# nothing). K is a runtime argument, so one compiled, autotuned kernel per
# code width serves every deposit width (the constexpr-K kernels above are
# autotuned per width, which is why the padded path used power-of-two
# buckets). Same block sums in the same order as the kernels above WHEN the
# tile config is the same; the autotuned BK is not, in general, so the
# output agrees with theirs at fp32 rounding (as their own output does
# between two autotune outcomes).
# ---------------------------------------------------------------------------

@triton.autotune(configs=_FWD_CONFIGS, key=["D"])
@triton.jit
def _densify_fwd_n(
    idx_ptr, vhat_ptr, cnt_ptr, code_ptr, out_ptr, scale, K,
    D: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr,
):
    pid = tl.program_id(0)          # flattened token
    pid_d = tl.program_id(1)        # d tile
    d_off = pid_d * BD + tl.arange(0, BD)
    wa = pid_d * (BD // 32) + tl.arange(0, BD // 32)
    wmask = wa < D // 32
    lanes = tl.arange(0, 32)
    n = tl.load(cnt_ptr + pid)
    acc = tl.zeros((BD,), dtype=tl.float32)
    for k0 in range(0, n, BK):
        ks = k0 + tl.arange(0, BK)
        kmask = ks < K
        feats = tl.load(idx_ptr + pid * K + ks, mask=kmask, other=0)
        vh = tl.load(vhat_ptr + pid * K + ks, mask=kmask, other=0.0).to(tl.float32)
        words = tl.load(code_ptr + feats[:, None] * (D // 32) + wa[None, :],
                        mask=kmask[:, None] & wmask[None, :], other=0)
        sb = tl.reshape((words[:, :, None] << (31 - lanes)[None, None, :])
                        & (-2147483648), (BK, BD))
        vb = vh.to(tl.int32, bitcast=True)
        acc += tl.sum((vb[:, None] ^ sb).to(tl.float32, bitcast=True), axis=0)
    tl.store(out_ptr + pid * D + d_off, acc * scale, mask=d_off < D)


@triton.autotune(configs=_FWD_CONFIGS, key=["D"])
@triton.jit
def _densify_bwd_n(
    idx_ptr, dh_ptr, cnt_ptr, code_ptr, dv_ptr, scale, K,
    D: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr,
):
    pid = tl.program_id(0)          # flattened token
    k0 = tl.program_id(1) * BK
    ks = k0 + tl.arange(0, BK)
    n = tl.load(cnt_ptr + pid)
    kmask = ks < n                  # the token's own entries
    lanes = tl.arange(0, 32)
    acc = tl.zeros((BK,), dtype=tl.float32)
    if k0 < n:
        feats = tl.load(idx_ptr + pid * K + ks, mask=kmask, other=0)
        for d0 in range(0, D, BD):
            d_off = d0 + tl.arange(0, BD)
            dmask = d_off < D
            dh = tl.load(dh_ptr + pid * D + d_off, mask=dmask,
                         other=0.0).to(tl.float32)
            wa = d0 // 32 + tl.arange(0, BD // 32)
            words = tl.load(code_ptr + feats[:, None] * (D // 32) + wa[None, :],
                            mask=kmask[:, None] & (wa < D // 32)[None, :],
                            other=0)
            sb = tl.reshape((words[:, :, None] << (31 - lanes)[None, None, :])
                            & (-2147483648), (BK, BD))
            db = dh.to(tl.int32, bitcast=True)
            acc += tl.sum((db[None, :] ^ sb).to(tl.float32, bitcast=True),
                          axis=1)
    # entries past the count (zero-valued in the forward) get no gradient
    tl.store(dv_ptr + pid * K + ks, tl.where(kmask, acc * scale, 0.0),
             mask=ks < K)


def counted_ok(x: torch.Tensor, table: torch.Tensor) -> bool:
    """Whether the counted kernels take this call (packed-table mode)."""
    return (x.is_cuda and x.dtype != torch.float64 and HASH_MODE != "otf"
            and (table.dtype == torch.int32 or table.shape[1] % 32 == 0))


_dc_ext = None
_dc_err: Exception | None = None


def _dc_load():
    """cuda/densify_counted.cu: the counted pair as CUDA kernels."""
    global _dc_ext, _dc_err
    if _dc_ext is not None or _dc_err is not None:
        return _dc_ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build")
        os.makedirs(bdir, exist_ok=True)
        _dc_ext = load(name="seam_densify_counted",
                       sources=[os.path.join(d, "densify_counted.cu")],
                       extra_cuda_cflags=["-O3"], verbose=False,
                       build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _dc_err = e
    return _dc_ext


def _dc_usable(code, d) -> bool:
    """The CUDA pair (a thread per table word, d / 32 per token, d a
    multiple of 1024 up to 32768); SEAM_DENSIFY_COUNTED_TRITON=1 keeps the
    Triton kernels below (the reference: same sums in another order).

    Measured on the eviction dump's capture at step 23 (8,192 tokens, d =
    4,096, 7.3M deposits forward / 8.2M backward; bf16): forward 4.16 ->
    3.09 ms, backward 6.29 -> 4.74 ms. The Triton pair's autotune picked
    BK 16, BD 256, ONE warp: a [16, 256] tile per thread-group, 255
    registers with spills. Here each thread keeps its word's 32 sums in
    registers and the CTA reads each deposit's row once, coalesced. Not
    load-bound: loading 2, 4 or 8 rows ahead gave 3.09 / 3.18 / 3.19 ms
    forward, loading a backward round's 32 rows first 6.05 (registers),
    two interleaved add chains per backward dot product 4.77 vs 4.74;
    the backward's 32 bf16 dh values per thread as four 16-byte loads
    instead of 32 two-byte loads: 4.77 vs 4.74 (one load per stage per
    thread already dominates nothing here);
    at ~3 instructions per sign-add (shift, xor, add) 30G sign-adds is
    ~2.4 ms of the B200's integer / fp32 issue rate.
    NOT for the fixed-width densifies (constexpr K, densify_fwd /
    densify_bwd): there the same autotuned tile is as fast or faster
    (8 x 1,024 tokens; K 32, d 1,024 (attention.densify, _Score):
    forward 0.045 Triton vs 0.082 this pair (one warp per token walking 32
    rows), backward 0.055 vs 0.055; K 128, d 4,096 (densify_unembed):
    forward 0.635 vs 0.647, backward 0.857 vs 0.836)."""
    return (not os.environ.get("SEAM_DENSIFY_COUNTED_TRITON")
            and d % 1024 == 0 and d <= 32768 and _dc_load() is not None)


def densify_fwd_counted(idx, vhat, cnt, table, scale):
    """densify_fwd for rows whose entries past cnt [B, T] (int32) are zero:
    h = scale * sum_{k < cnt} vhat_k * table[idx_k]."""
    B, T, K = idx.shape
    d = code_width(table)
    code = packed_for(table)
    if _dc_usable(code, d):
        return _dc_load().dc_fwd(idx.contiguous(), vhat.contiguous(),
                                 cnt.contiguous(), code, float(scale))
    out = torch.empty(B, T, d, dtype=vhat.dtype, device=vhat.device)
    grid = lambda META: (B * T, triton.cdiv(d, META["BD"]))
    _densify_fwd_n[grid](idx.contiguous(), vhat.contiguous(),
                         cnt.contiguous(), code, out, scale, K, D=d)
    return out


def densify_bwd_counted(idx, dh, cnt, table, scale):
    """d vhat [B, T, K] of densify_fwd_counted: the transposed reduction for
    k < cnt, zero past it."""
    B, T, K = idx.shape
    d = code_width(table)
    code = packed_for(table)
    if _dc_usable(code, d):
        return _dc_load().dc_bwd(idx.contiguous(), dh.contiguous(),
                                 cnt.contiguous(), code, float(scale))
    dv = torch.empty(B, T, K, dtype=dh.dtype, device=dh.device)
    grid = lambda META: (B * T, triton.cdiv(K, META["BK"]))
    _densify_bwd_n[grid](idx.contiguous(), dh.contiguous(), cnt.contiguous(),
                         code, dv, scale, K, D=d)
    return dv


def densify_fwd(idx: torch.Tensor, vhat: torch.Tensor, table: torch.Tensor,
                scale: float | None = None) -> torch.Tensor:
    """`scale` (default the kernel's own K^-1/2) is folded into the epilogue.

    seam passes d^-1/2 instead of rescaling the [B, T, d] output afterwards:
    that post-multiply cost two full-size fp32 temporaries per call — 800 MB
    per layer at B=64 — for one FMA of real work.
    """
    B, T, K = idx.shape
    d = code_width(table)
    code, otf = _code_for(table)
    out = torch.empty(B, T, d, dtype=vhat.dtype, device=vhat.device)
    grid = lambda META: (B * T, triton.cdiv(d, META["BD"]))
    _densify_fwd[grid](idx.contiguous(), vhat.contiguous(), code, out,
                       K ** -0.5 if scale is None else scale, K=K, D=d,
                       OTF=int(otf))
    return out


def densify_bwd(idx: torch.Tensor, dh: torch.Tensor, table: torch.Tensor,
                scale: float | None = None) -> torch.Tensor:
    B, T, K = idx.shape
    d = code_width(table)
    code, otf = _code_for(table)
    dv = torch.empty(B, T, K, dtype=dh.dtype, device=dh.device)
    grid = lambda META: (B * T, triton.cdiv(K, META["BK"]))
    _densify_bwd[grid](idx.contiguous(), dh.contiguous(), code, dv,
                       K ** -0.5 if scale is None else scale, K=K, D=d,
                       OTF=int(otf))
    return dv
