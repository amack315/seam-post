"""Parity-hash feature dictionary ([ARCH] §3).

Feature i maps to phi_i = (1/sqrt(d)) * R(M bits(i)) with M in F_2^{d x r}
uniform random, bits(i) the binary expansion of i (identity bit assignment,
LSB-first), and R: 0 -> +1, 1 -> -1.

This module provides:
  - sample_M(seed, d, r): sample M, exhaustively verify coherence over all
    2^r - 1 XOR cosets, resample until accepted ([ARCH] §3).
  - signs(M, idx): the ±1 blocks R(M bits(i)) — WITHOUT the 1/sqrt(d) factor,
    which densify applies ([ARCH] §4).
  - sign_table(M, m): precomputed [m, d] ±1 table (hash_mode=table_bf16).

M is sampled on CPU so results are device-independent; the coherence check
runs on GPU when available (acceptance: < 1 s at pilot scale, spec M0).
"""

from __future__ import annotations

import math

import torch

# parity of a byte, indexed by value; cached per device
_PARITY8: dict[str, torch.Tensor] = {}


def _parity8_lut(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _PARITY8:
        _PARITY8[key] = torch.tensor(
            [bin(i).count("1") & 1 for i in range(256)], dtype=torch.int64, device=device
        )
    return _PARITY8[key]


def _parity(x: torch.Tensor) -> torch.Tensor:
    """Elementwise parity (popcount mod 2) of non-negative int64 values."""
    x = x ^ (x >> 32)
    x = x ^ (x >> 16)
    x = x ^ (x >> 8)
    return _parity8_lut(x.device)[x & 0xFF]


def pack_rows(M: torch.Tensor) -> torch.Tensor:
    """Pack each row of M [d, r] (uint8 bits) into an int64 mask, LSB-first.

    Row j becomes mask_j = sum_k M[j, k] << k, so that
    (M bits(i))_j = parity(mask_j & i): the F_2 matrix-vector product is one
    AND + popcount per output bit ([ARCH] §3, [IMPL] §5).
    """
    d, r = M.shape
    if r > 62:
        raise ValueError(f"r={r} exceeds int64 packing")
    weights = 2 ** torch.arange(r, dtype=torch.int64, device=M.device)
    return (M.to(torch.int64) * weights).sum(dim=-1)


def signs(M_or_masks: torch.Tensor, idx: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """±1 sign blocks R(M bits(i)) for each index in idx.

    Accepts either M [d, r] (uint8 bits) or pre-packed row masks [d] (int64).
    Returns idx.shape + (d,). Materializes idx.numel() x d — chunk at the
    call site for large batches (v0 uses the precomputed table instead).
    """
    masks = M_or_masks if M_or_masks.dim() == 1 else pack_rows(M_or_masks)
    masks = masks.to(idx.device)
    p = _parity(idx.to(torch.int64).unsqueeze(-1) & masks)
    return (1 - 2 * p).to(dtype)


def sign_table(
    M: torch.Tensor,
    m: int,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
    chunk: int = 4096,
) -> torch.Tensor:
    """Precomputed [m, d] table of ±1 signs (hash_mode=table_bf16 default path).

    phi_i = table[i] / sqrt(d); the scaling stays at the densify site.
    """
    device = device or "cpu"
    masks = pack_rows(M).to(device)
    d = masks.shape[0]
    out = torch.empty(m, d, dtype=dtype, device=device)
    for start in range(0, m, chunk):
        idx = torch.arange(start, min(start + chunk, m), dtype=torch.int64, device=device)
        out[start : start + idx.shape[0]] = signs(masks, idx, dtype)
    return out


def packed_table(
    M: torch.Tensor,
    m: int,
    device: torch.device | str | None = None,
    chunk: int | None = None,
) -> torch.Tensor:
    """[m, d/32] int32 packed sign words straight from M -- bit j of word w
    of row i is the parity bit of dim 32w+j (1 = negative), the exact bits
    kernels/densify.py's pack_sign_table extracts from the bf16 table. The
    bf16 [m, d] table never exists (16x less resident memory, and the
    kernels read this representation anyway)."""
    device = device or "cpu"
    masks = pack_rows(M).to(device)
    d = masks.shape[0]
    assert d % 32 == 0, "d must be a multiple of 32 for packing"
    if chunk is None:
        chunk = max(1, (1 << 24) // d)   # ~128 MB int64 transient
    lanes = torch.arange(32, device=device, dtype=torch.int64)
    out = torch.empty(m, d // 32, dtype=torch.int32, device=device)
    for start in range(0, m, chunk):
        idx = torch.arange(start, min(start + chunk, m), dtype=torch.int64,
                           device=device)
        p = _parity(idx[:, None] & masks[None, :])           # [c, d] 0/1
        words = (p.view(-1, d // 32, 32) << lanes).sum(-1)
        out[start:start + idx.shape[0]] = torch.where(
            words >= 2**31, words - 2**32, words).to(torch.int32)
    return out


def unpack_rows(
    packed: torch.Tensor,
    idx: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """±1 rows idx.shape + (d,) from an [m, d/32] int32 packed table -- the
    row-gather compatibility shim for the few consumers that need float code
    rows (reference paths, oracles, the shadow probe). Gathers 16x less than
    a bf16 table would; the unpack is transient."""
    words = packed[idx.long()]                               # [..., d/32]
    lanes = torch.arange(32, device=packed.device, dtype=torch.int32)
    bits = (words.unsqueeze(-1) >> lanes) & 1
    return (1 - 2 * bits).reshape(*idx.shape, -1).to(dtype)


def default_threshold(m: int, d: int) -> float:
    """Coherence acceptance threshold sqrt(2 ln m / d) ([ARCH] §3)."""
    return math.sqrt(2.0 * math.log(m) / d)


def coherence_profile(
    M: torch.Tensor,
    device: torch.device | str | None = None,
    chunk: int = 8192,
) -> torch.Tensor:
    """|<phi_i, phi_j>| = |1 - 2 wt(Mc)/d| for every nonzero coset c in [1, 2^r).

    The Gram value depends only on the coset c = bits(i) XOR bits(j), so the
    2^r - 1 values below are the exhaustive off-diagonal coherence set.
    Returns a [2^r - 1] fp32 tensor (entry c-1 corresponds to coset c).
    """
    d, r = M.shape
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    masks = pack_rows(M).to(device)
    n = (1 << r) - 1
    out = torch.empty(n, dtype=torch.float32, device=device)
    for start in range(1, n + 1, chunk):
        cs = torch.arange(start, min(start + chunk, n + 1), dtype=torch.int64, device=device)
        wt = _parity(cs.unsqueeze(-1) & masks).sum(dim=-1)
        out[start - 1 : start - 1 + cs.shape[0]] = (1.0 - 2.0 * wt.to(torch.float32) / d).abs()
    return out


def max_coherence(M: torch.Tensor, device: torch.device | str | None = None) -> float:
    return coherence_profile(M, device=device).max().item()


def sample_M(
    seed: int,
    d: int,
    r: int,
    m: int | None = None,
    threshold: float | None = None,
    max_tries: int = 100,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Sample M in F_2^{d x r} (uint8 [d, r]), resampling until the exhaustive
    coherence check passes ([ARCH] §3). Deterministic given seed: the RNG
    stream continues across rejected draws, so the accepted M is a pure
    function of (seed, d, r, threshold).
    """
    if m is None:
        m = 1 << r
    if threshold is None:
        threshold = default_threshold(m, d)
    g = torch.Generator().manual_seed(seed)
    for _ in range(max_tries):
        M = torch.randint(0, 2, (d, r), dtype=torch.uint8, generator=g)
        if max_coherence(M, device=device) <= threshold:
            return M
    raise RuntimeError(
        f"sample_M: no M passed coherence <= {threshold:.4f} in {max_tries} tries "
        f"(d={d}, r={r}); threshold is likely too tight for these shapes"
    )
