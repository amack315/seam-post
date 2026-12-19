"""Fused gate + top-K_out for the value decode (spec §3.4 steps 1-4).

`torch.topk` over the candidate axis was the largest single item in this
package's stage profile: 4.7 of the 8.2 ms one layer's decode took at B=64,
moving 1.2 GB per layer at 240 GiB/s — 4% of B200 HBM. It is a bitonic sort,
O(N log^2 N), and it re-reads a block that only needs reading once.

Two kernels here, both one program per (sequence, token) with the whole
candidate row resident in registers.

`_gate_select` — bit-serial RADIX SELECT. Binary-search the top-K threshold one
bit at a time; each step is a register reduction `count(key >= test)` over the
resident row, so the 16 (bf16 key) or 32 (fp32) passes cost no HBM traffic.
The threshold-search + cumsum slot assignment is adapted from a radix top-K in
the CayleySAE Triton kernels. It solves the shape sca's `compaction.py` does
not: sca selects top-A of ~1e6 for 8-56 rows and so needs four launches,
grid-wide dependencies and 256-way-replicated histogram atomics; here every row
fits one program, so no atomics, no global scan, one launch.

Measured against torch.topk per layer at B=64: 3.90 ms (16-bit) / 5.45 ms
(32-bit) vs 4.65 ms. It wins below N = 4096 and loses above, because the cost
is rows x next_pow2(W) x BITS — pure ALU, independent of the real width. That
is why it is the FALLBACK, not the main path.

`_gate_compact` — the main path, one pass instead of sixteen. The gate already
rejects most candidates (measured at the proving config, gate_c=2: 172
survivors per token on average, 357 at the maximum, against N_c up to 8192), so
gate, cumsum and scatter the survivors into a `cap`-wide buffer and take an
exact top-K_out of THAT. Three full-tile ops instead of 16-32.

Exactness does not depend on the gate being selective: a row whose gate passes
more than `cap` candidates has been truncated in candidate order, which is not
its top-K, so `_gate_select` runs afterwards over the full width and overwrites
exactly those rows. It early-outs on `n <= cap`, which is every row in
practice, so the fallback launch costs a 4 KB read. `gate_mode="off"` passes
every legal candidate and therefore always takes the fallback — correct, and
only used by the tests and the fp64 oracle.

SELECTION PRECISION. The score block is bf16 out of the GEMM, so `BITS=16` is
not an approximation — it is the exact ordering of the values that exist, which
is why `bits` is chosen from `s.dtype` rather than configured independently.
An fp32 block would pay 32 passes.

TIE-BREAK DEVIATION (pinned-semantics note): exact ties in |s| resolve by
LEDGER POSITION (first-write time, then arrival), not by the normative
feature-ascending rule — carrying the 15-bit feature id in the radix key would
need a 47-bit key. Reachable only on exact bitwise ties between two 1024-term
signed sums; the residual merge still applies the normative rule exactly.
Deterministic either way; `tests/test_select.py` pins that and pins agreement
with the torch reference.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MODE = {"rms": 0, "fixed": 1, "off": 2, "znorm": 3}


@triton.jit
def _thr(v, legal, gate_c, thr_fixed, thr_ptr, pid, MODE: tl.constexpr):
    """Gate threshold, clamped above zero so illegal entries (score forced to 0)
    can never pass.

    MODE 3 ("znorm") reads a PRECOMPUTED per-token threshold and needs no pass
    over the scores at all: sigma_t = ||z_hat_t||/sqrt(d) is the closed form of
    MODE 0's empirical RMS (attention.py amendment A1). MODE 0 keeps the
    empirical reduction as the reference the closed form is validated against.
    """
    if MODE == 0:
        ssq = tl.sum(tl.where(legal, v * v, 0.0))
        cnt = tl.sum(legal.to(tl.int32))
        t = gate_c * tl.sqrt(ssq / tl.maximum(cnt, 1).to(tl.float32))
    elif MODE == 3:
        t = tl.load(thr_ptr + pid)
    else:
        t = thr_fixed
    return tl.maximum(t, 1e-30)


@triton.jit
def _radix_key(v, valid, BITS: tl.constexpr):
    """Order-preserving unsigned key from |v|. |v| >= 0, so the float bit pattern
    is already monotone -- no sign flip needed. Invalid entries key to 0 and
    every survivor keys to >= 1, so `test >= 1` excludes them for free."""
    a = tl.abs(v)
    if BITS == 16:
        return tl.where(valid, a.to(tl.bfloat16).to(tl.uint16, bitcast=True)
                        .to(tl.uint32), 0).to(tl.uint32)
    return tl.where(valid, a.to(tl.uint32, bitcast=True),
                    tl.zeros_like(a).to(tl.uint32)).to(tl.uint32)


@triton.jit
def _radix_slots(key, valid, K: tl.constexpr, BITS: tl.constexpr):
    """Bit-serial radix select: binary-search the top-K threshold one bit at a
    time (each step a register reduction over the resident row), then assign
    output slots 0..K-1 by cumsum. Returns -1 for entries not selected.

    Ties at the threshold fill the remaining slots in row order, which is
    deterministic. Keys are distinct in the merge's use and may tie here (see the
    tie-break note in the module docstring)."""
    kthr = tl.zeros([1], dtype=tl.uint32)
    for i in range(BITS):
        test = (kthr | (1 << (BITS - 1 - i)).to(tl.uint32)).to(tl.uint32)
        if tl.sum((key >= test).to(tl.int32)) >= K:
            kthr = test
    above = (key > kthr) & valid
    equal = (key == kthr) & valid       # empty when kthr == 0 (survivors < K)
    n_above = tl.sum(above.to(tl.int32))
    ap = tl.cumsum(above.to(tl.int32))
    ep = tl.cumsum(equal.to(tl.int32))
    return tl.maximum(tl.where(above, ap - 1, -1),
                      tl.where(equal & (ep <= K - n_above), n_above + ep - 1, -1))


@triton.autotune(
    configs=[triton.Config({}, num_warps=w, num_stages=s)
             for w in (1, 2, 4, 8) for s in (1, 2)],
    key=["CAP", "K"],
)
@triton.jit
def _select_compacted(cval_ptr, cfeat_ptr, wi_ptr, wv_ptr, al_ptr,
                      K: tl.constexpr, CAP: tl.constexpr, BITS: tl.constexpr):
    """Exact top-K of an already-gated, already-compacted survivor buffer.

    Replaces `torch.topk(cval.abs(), K)` plus two gathers, which was 1.358 of the
    decode's 4.10 ms per layer at B=64 -- 33%, on a buffer only CAP=512 wide,
    moving ~200 MB at 150 GB/s. Dead slots hold value 0 and every survivor has
    |value| > thr > 0, so `valid` needs no separate mask.
    """
    pid = tl.program_id(0).to(tl.int64)
    off = tl.arange(0, CAP)
    v = tl.load(cval_ptr + pid * CAP + off).to(tl.float32)
    slot = _radix_slots(_radix_key(v, v != 0.0, BITS), v != 0.0, K, BITS)
    ks = tl.arange(0, K)
    tl.store(wi_ptr + pid * K + ks, tl.zeros([K], tl.int32))
    tl.store(wv_ptr + pid * K + ks, tl.zeros([K], tl.float32).to(wv_ptr.dtype.element_ty))
    tl.store(al_ptr + pid * K + ks, tl.zeros([K], tl.int8))
    feat = tl.load(cfeat_ptr + pid * CAP + off)
    tl.store(wi_ptr + pid * K + slot, feat, mask=slot >= 0)
    tl.store(wv_ptr + pid * K + slot, v.to(wv_ptr.dtype.element_ty), mask=slot >= 0)
    tl.store(al_ptr + pid * K + slot, tl.full(slot.shape, 1, tl.int8), mask=slot >= 0)


@triton.autotune(
    configs=[triton.Config({}, num_warps=w, num_stages=s)
             for w in (4, 8, 16) for s in (1, 2)],
    key=["N", "CAP", "MODE", "HAS_G"],
)
@triton.jit
def _gate_compact(s_ptr, tau_ptr, cand_ptr, g_ptr, cval_ptr, cfeat_ptr, n_ptr,
                  thr_ptr, t0, C, W, gate_c, thr_fixed,
                  CAP: tl.constexpr, N: tl.constexpr, MODE: tl.constexpr,
                  HAS_G: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // C
    t = t0 + (pid % C)
    off = tl.arange(0, N)
    inb = off < W
    tau = tl.load(tau_ptr + b * W + off, mask=inb, other=0x7FFFFFFF)
    v = tl.load(s_ptr + pid * W + off, mask=inb, other=0.0).to(tl.float32)
    legal = inb & (tau < t)
    # gain contract: the GATE tests the RAW score
    # (calibrated null-hypothesis test; a biased gate would permanently lock
    # the tail out), while the survivor VALUE -- which downstream both ranks
    # and emits -- carries the per-feature gain.
    keep = legal & (tl.abs(v) > _thr(v, legal, gate_c, thr_fixed,
                                    thr_ptr, pid, MODE))
    if HAS_G:
        v = v * tl.load(g_ptr + b * W + off, mask=inb, other=1.0)

    slot = tl.cumsum(keep.to(tl.int32)) - 1        # stable: candidate order
    tl.store(n_ptr + pid, tl.sum(keep.to(tl.int32)))
    w = keep & (slot < CAP)
    feat = tl.load(cand_ptr + b * W + off, mask=inb, other=0)
    tl.store(cval_ptr + pid * CAP + slot, v.to(cval_ptr.dtype.element_ty), mask=w)
    tl.store(cfeat_ptr + pid * CAP + slot, feat, mask=w)


@triton.autotune(
    configs=[triton.Config({}, num_warps=w, num_stages=s)
             for w in (8, 16, 32) for s in (1, 2)],
    key=["N", "K", "MODE", "BITS", "HAS_G"],
)
@triton.jit
def _gate_select(s_ptr, tau_ptr, cand_ptr, g_ptr, wi_ptr, wv_ptr, al_ptr,
                 n_ptr, thr_ptr, t0, C, W, gate_c, thr_fixed,
                 K: tl.constexpr, N: tl.constexpr, MODE: tl.constexpr,
                 BITS: tl.constexpr, CAP_CHK: tl.constexpr,
                 HAS_G: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    if CAP_CHK > 0:                    # fallback mode: only overflowing rows
        if tl.load(n_ptr + pid) <= CAP_CHK:
            return
    b = pid // C
    t = t0 + (pid % C)
    off = tl.arange(0, N)
    inb = off < W
    tau = tl.load(tau_ptr + b * W + off, mask=inb, other=0x7FFFFFFF)
    v = tl.load(s_ptr + pid * W + off, mask=inb, other=0.0).to(tl.float32)
    legal = inb & (tau < t)
    # gate on the RAW score; rank and emit the gain-scaled one (see
    # _gate_compact's decode-bias note)
    valid = legal & (tl.abs(v) > _thr(v, legal, gate_c, thr_fixed,
                                     thr_ptr, pid, MODE))
    if HAS_G:
        v = v * tl.load(g_ptr + b * W + off, mask=inb, other=1.0)

    key = _radix_key(v, valid, BITS)
    slot = _radix_slots(key, valid, K, BITS)

    base = pid * K
    ks = tl.arange(0, K)                # clear the row: it may hold a truncated
    tl.store(wi_ptr + base + ks, tl.zeros([K], tl.int32))     # compaction result
    tl.store(wv_ptr + base + ks, tl.zeros([K], tl.float32).to(wv_ptr.dtype.element_ty))
    tl.store(al_ptr + base + ks, tl.zeros([K], tl.int8))
    feat = tl.load(cand_ptr + b * W + off, mask=inb, other=0)
    tl.store(wi_ptr + base + slot, feat, mask=slot >= 0)
    tl.store(wv_ptr + base + slot, v.to(wv_ptr.dtype.element_ty), mask=slot >= 0)
    tl.store(al_ptr + base + slot, tl.full(slot.shape, 1, tl.int8), mask=slot >= 0)


def gate_topk(s: torch.Tensor, tau: torch.Tensor, cand: torch.Tensor, t0: int,
              mode: str, gate_c: float, sigma_fixed: float, k_out: int,
              cap: int = 512, thr: torch.Tensor | None = None,
              gain: torch.Tensor | None = None
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """s [B, C, W] scores, tau/cand [B, W] ledger -> (win_idx, win_val, alive),
    each [B, C, k_out]; dead slots are (feature 0, value 0, False).

    `cap = 0` forces the single-kernel radix path (used by the tests to pin the
    two against each other).

    `gain` [B, W] fp32 (aligned with cand) or None: the gate keeps
    testing the RAW |s| against thr, but ranking and the emitted win_val use
    s * gain — the scale-free decode prior. None = both on raw s, unchanged.
    """
    B, C, W = s.shape
    assert tau.shape == (B, W) and cand.shape == (B, W), (tau.shape, cand.shape)
    dev = s.device
    s = s.contiguous()
    tau, cand = tau.contiguous(), cand.contiguous()
    has_g = gain is not None
    if has_g:
        assert gain.shape == (B, W) and gain.dtype == torch.float32, \
            (gain.shape, gain.dtype)
        gain = gain.contiguous()
    else:
        gain = torch.empty(1, dtype=torch.float32, device=dev)
    bits = 16 if s.dtype == torch.bfloat16 else 32
    thr_fixed = {"rms": 0.0, "znorm": 0.0, "off": 0.0,
                 "fixed": gate_c * sigma_fixed}[mode]
    N = triton.next_power_of_2(W)
    two_stage = cap > 0 and mode != "off"
    if mode == "znorm":
        assert thr is not None and thr.shape == (B, C), "znorm needs thr [B, C]"
        thr = thr.contiguous()
    else:
        thr = torch.empty(1, dtype=torch.float32, device=dev)

    if two_stage:
        cval = torch.zeros(B, C, cap, dtype=s.dtype, device=dev)
        cfeat = torch.zeros(B, C, cap, dtype=torch.int32, device=dev)
        n = torch.empty(B, C, dtype=torch.int32, device=dev)
        _gate_compact[(B * C,)](s, tau, cand, gain, cval, cfeat, n, thr, t0,
                                C, W, gate_c, thr_fixed, CAP=cap, N=N,
                                MODE=_MODE[mode], HAS_G=has_g)
        win_idx = torch.zeros(B, C, k_out, dtype=torch.int32, device=dev)
        win_val = torch.zeros(B, C, k_out, dtype=s.dtype, device=dev)
        alive = torch.zeros(B, C, k_out, dtype=torch.int8, device=dev)
        _select_compacted[(B * C,)](cval, cfeat, win_idx, win_val, alive,
                                    K=k_out, CAP=cap, BITS=bits)
    else:
        n = torch.zeros(B * C, dtype=torch.int32, device=dev)
        win_idx = torch.zeros(B, C, k_out, dtype=torch.int32, device=dev)
        win_val = torch.zeros(B, C, k_out, dtype=s.dtype, device=dev)
        alive = torch.zeros(B, C, k_out, dtype=torch.int8, device=dev)

    _gate_select[(B * C,)](s, tau, cand, gain, win_idx, win_val, alive, n, thr,
                           t0, C, W, gate_c, thr_fixed, K=k_out, N=N,
                           MODE=_MODE[mode], BITS=bits,
                           CAP_CHK=cap if two_stage else 0, HAS_G=has_g)
    return win_idx, win_val, alive.bool()
