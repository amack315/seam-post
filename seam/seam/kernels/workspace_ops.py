"""Kernels of the linear workspace (seam/workspace.py, --ws-rank): four
per-token Triton kernels; the reference they are tested against is the
plain-torch path of seam/workspace.py (SEAM_WS_REF=1).

    code_fwd   c[n] = sum_k xh[n,k] s_{h(k)} E[core(k)]           [N, r]
               with x_hat formed in the kernel from the site's input
               stream (xh = val rsqrt(mean val^2 + eps) gain[idx], the
               site's arithmetic); also stores the per-token rsqrt
    code_bwd   from dc [N, r]: dxh = s <E[core], dc>, the per-channel ds
               terms, dE[core] += xh s dc (atomics), and the rmsnorm
               backward (dval, dgain[idx] += dxh val rsqrt; atomics) --
               the site's _rms_bwd arithmetic
    gather_dot out[n, j] = <T[ids[n, j]], x[n]>    (the site term <R_j, q>)
    gather_sum out[n] = sum_j w[n, j] T[ids[n, j]] (the site's dq), with
               dT[ids] += w x[n] in the same walk (dR; atomics)

ONE PROGRAM PER TOKEN, THE SLOTS AS THE TILE'S ROWS. A program gathers
its token's K rows of the table as one [K, r] fp32 tile (K = 128 stream
slots or 64 outputs, r = 128: 64 registers a thread at 8 warps), so every
per-slot quantity is a [K] vector in registers: the dots are one row
reduction of the tile, the code one column reduction, and the rmsnorm
backward (which needs sum_k over the token) needs no second walk. Head
handling: a packed attention id m_core + h m_head + i (seam/heads.py)
reads E[i] scaled by the head's s[h] (core slots by 1), resolved in
the kernel; no [N, K] core / channel tensors exist.

ATOMICS. dE, dR and dgain are fp32 atomic sums (Triton emits
atom.global.v4.f32 for the row tiles): not order-fixed, so they agree
with the reference at fp32 rounding and two calls differ in the last
bits. Rank identity holds because these are gradients, which
DDP all-reduces before the update.

NEGATIVE RESULTS (B200, 65,536 tokens of a real stream):
  * token-BLOCK kernels (a [32 tokens, r] tile, a runtime loop over the
    K slots, one [32] column of scalars per step): the forward was fine
    (code 0.36 ms) but the code backward took 2.1 ms with or without its
    atomics (2.30 / 2.11 ms) -- the per-step row reduction and the
    layout conversions of the [32] columns, not the atomics, cost.
  * feature-major scatters instead of atomics: torch.sort of the ids
    (0.45 ms for both) + a segmented associative_scan over [CH, r] tiles
    with one row atomic per run: 1.9-3.1 ms per call (CH 32-128), far
    slower than the atomics; argsort + a feature->token CSR + cuSPARSE
    SpMM for the site's dR: 0.8 ms
    against 0.6 ms for the fused atomics.
  * merging a token's repeated E rows (a core feature and its attention
    copies: 47 of 128 rows per token are repeats) through an in-register
    [K, K] equality tile, to gather each row once and issue 37% fewer dE
    atomics: code backward 1.57 -> 4.97 ms, forward 0.36 -> 2.52 ms (the
    [128, 128] compare/reduce tiles cost far more than the bytes saved).
  * 8 warps per program instead of 4: code backward 1.6 -> 2.5-3.0 ms;
    2 warps 1.8 ms.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _ids(ids, m_core, m_head, HEADS: tl.constexpr):
    """(table row, channel) of a packed stream id; channel 0 = core."""
    if HEADS:
        att = ids >= m_core
        rel = tl.where(att, ids - m_core, 0)
        h = tl.where(att, rel // m_head + 1, 0)
        row = tl.where(att, rel % m_head, ids)
        return row, h
    else:
        return ids, ids * 0


@triton.jit
def _scale(s_ptr, h):
    """The channel scale: 1 for core slots (h = 0), s[h - 1] for head h."""
    return tl.where(h > 0, tl.load(s_ptr + h - 1, mask=h > 0, other=1.0),
                    1.0)


@triton.jit
def _code_fwd_k(idx_ptr, val_ptr, gain_ptr, E_ptr, s_ptr, c_ptr, r_ptr,
                eps, m_core, m_head, K: tl.constexpr, R: tl.constexpr,
                HEADS: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    kk = tl.arange(0, K)
    rr = tl.arange(0, R)
    i = tl.load(idx_ptr + n * K + kk)
    v = tl.load(val_ptr + n * K + kk).to(tl.float32)
    rs = 1.0 / tl.sqrt(tl.maximum(tl.sum(v * v, 0) / K, 1e-30) + eps)
    tl.store(r_ptr + n, rs)
    w = v * rs * tl.load(gain_ptr + i).to(tl.float32)
    row, h = _ids(i, m_core, m_head, HEADS)
    if HEADS:
        w = w * _scale(s_ptr, h)
    T = tl.load(E_ptr + row.to(tl.int64)[:, None] * R + rr[None, :])
    tl.store(c_ptr + n * R + rr, tl.sum(T * w[:, None], 0))


@triton.jit
def _code_bwd_k(idx_ptr, val_ptr, gain_ptr, r_ptr, E_ptr, s_ptr, dc_ptr,
                dval_ptr, dgain_ptr, dE_ptr, part_ptr, m_core, m_head,
                K: tl.constexpr, R: tl.constexpr, HEADS: tl.constexpr,
                NHP: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    kk = tl.arange(0, K)
    rr = tl.arange(0, R)
    i = tl.load(idx_ptr + n * K + kk)
    v = tl.load(val_ptr + n * K + kk).to(tl.float32)
    g = tl.load(gain_ptr + i).to(tl.float32)
    rs = tl.load(r_ptr + n)
    xh = v * rs * g
    dc = tl.load(dc_ptr + n * R + rr)
    row, h = _ids(i, m_core, m_head, HEADS)
    off = row.to(tl.int64)[:, None] * R + rr[None, :]
    d = tl.sum(tl.load(E_ptr + off) * dc[None, :], 1)
    if HEADS:
        # ds partials of this token: sum over head h's slots of xh d
        hh = tl.arange(0, NHP)
        tl.store(part_ptr + n * NHP + hh,
                 tl.sum(tl.where((h - 1)[:, None] == hh[None, :],
                                 (d * xh)[:, None], 0.0), 0))
        sc = _scale(s_ptr, h)
        w = xh * sc
        d = d * sc
    else:
        w = xh
    tl.atomic_add(dE_ptr + off, w[:, None] * dc[None, :], sem="relaxed")
    # rmsnorm backward (kernels/gated_sparse_mlp._rms_bwd), the r-path
    # term in fp64 as the site's mlp_bwd_post: with norm_eps = 0 an
    # all-zero stream row has r = 1e15 and r^3 overflows fp32 (inf * 0 =
    # NaN; seen at step 18 of a 24-layer run, a NaN-skipped step). Below
    # the forward's clamp (mean val^2 < 1e-30) the term is 0, as the
    # reference's clamp_min backward makes it.
    dot = tl.sum((d * g * v).to(tl.float64), 0)
    r64 = rs.to(tl.float64)
    c3 = tl.where(tl.sum(v * v, 0) / K >= 1e-30, r64 * r64 * r64 / K * dot,
                  0.0)
    tl.store(dval_ptr + n * K + kk,
             (d * g * rs).to(tl.float64) - c3 * v.to(tl.float64))
    tl.atomic_add(dgain_ptr + i, d * v * rs, sem="relaxed")


@triton.jit
def _gather_dot_k(ids_ptr, T_ptr, x_ptr, out_ptr, Kc, KB: tl.constexpr,
                  R: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    kk = tl.arange(0, KB)
    km = kk < Kc
    rr = tl.arange(0, R)
    i = tl.load(ids_ptr + n * Kc + kk, mask=km, other=0)
    x = tl.load(x_ptr + n * R + rr)
    T = tl.load(T_ptr + i.to(tl.int64)[:, None] * R + rr[None, :],
                mask=km[:, None], other=0.0)
    tl.store(out_ptr + n * Kc + kk, tl.sum(T * x[None, :], 1), mask=km)


@triton.jit
def _gather_sum_k(ids_ptr, w_ptr, T_ptr, x_ptr, out_ptr, dT_ptr, Kc,
                  KB: tl.constexpr, R: tl.constexpr, SCATTER: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    kk = tl.arange(0, KB)
    km = kk < Kc
    rr = tl.arange(0, R)
    i = tl.load(ids_ptr + n * Kc + kk, mask=km, other=0)
    w = tl.load(w_ptr + n * Kc + kk, mask=km, other=0.0)
    off = i.to(tl.int64)[:, None] * R + rr[None, :]
    T = tl.load(T_ptr + off, mask=km[:, None], other=0.0)
    tl.store(out_ptr + n * R + rr, tl.sum(T * w[:, None], 0))
    if SCATTER:
        x = tl.load(x_ptr + n * R + rr)
        tl.atomic_add(dT_ptr + off, w[:, None] * x[None, :],
                      mask=km[:, None], sem="relaxed")


def _nw(kind):
    """Warps per program (SEAM_WS_NW_<KIND> overrides, for tuning): a
    [128, 128] fp32 tile is 64 registers a thread at 8 warps (wider tiles spill)."""
    return int(os.environ.get("SEAM_WS_NW_" + kind.upper(),
                              os.environ.get("SEAM_WS_NW", "4")))


def _heads(s, m_core, m_head):
    return s is not None and bool(m_head) and m_core > 0


def code_fwd(idx, val, gain, E, s, eps, m_core, m_head):
    """(c [N, r] fp32, rsqrt per token [N]) from the stream: idx int32
    [N, K] contiguous, val [N, K] (any float dtype), gain [m], E fp32
    [m_core, r], s [n_heads] fp32 or None."""
    N, K = idx.shape
    R = E.shape[1]
    c = torch.empty(N, R, dtype=torch.float32, device=E.device)
    rs = torch.empty(N, dtype=torch.float32, device=E.device)
    heads = _heads(s, m_core, m_head)
    _code_fwd_k[(N,)](idx, val, gain, E, s if heads else c, c, rs,
                      float(eps), m_core, max(m_head, 1), K=K, R=R,
                      HEADS=heads, num_warps=_nw("cf"))
    return c, rs


def code_bwd(idx, val, gain, rs, E, s, dc, m_core, m_head, dE=None):
    """(dval [N, K] fp32, dgain [m] fp32, dE [m_core, r] fp32, ds
    [n_heads] or None) for code_fwd given dc [N, r] fp32; dE: an fp32
    buffer to add into (E's .grad) instead of a fresh zeroed one."""
    N, K = idx.shape
    R = E.shape[1]
    heads = _heads(s, m_core, m_head)
    nhp = triton.next_power_of_2(s.shape[0]) if heads else 1
    dval = torch.empty(N, K, dtype=torch.float32, device=E.device)
    dgain = torch.zeros(gain.shape[0], dtype=torch.float32, device=E.device)
    if dE is None:
        dE = torch.zeros(E.shape, dtype=torch.float32, device=E.device)
    part = (torch.empty(N, nhp, dtype=torch.float32, device=E.device)
            if heads else dval)
    _code_bwd_k[(N,)](idx, val, gain, rs, E, s if heads else dval, dc,
                      dval, dgain, dE, part, m_core, max(m_head, 1), K=K,
                      R=R, HEADS=heads, NHP=nhp, num_warps=_nw("cb"))
    ds = part.sum(0)[:s.shape[0]] if heads else None
    return dval, dgain, dE, ds


def gather_dot(ids, T, x):
    """[N, Kc] fp32: <T[ids[n, j]], x[n]> (ids int32, T / x fp32)."""
    N, Kc = ids.shape
    R = T.shape[1]
    out = torch.empty(N, Kc, dtype=torch.float32, device=T.device)
    _gather_dot_k[(N,)](ids, T, x, out, Kc, KB=triton.next_power_of_2(Kc),
                        R=R, num_warps=_nw("gd"))
    return out


def gather_sum(ids, w, T, x=None, dT=None):
    """[N, r] fp32: sum_j w[n, j] T[ids[n, j]]; with x / dT also
    dT[ids[n, j]] += w[n, j] x[n] (atomics) in the same walk."""
    N, Kc = ids.shape
    R = T.shape[1]
    out = torch.empty(N, R, dtype=torch.float32, device=T.device)
    sc = dT is not None
    _gather_sum_k[(N,)](ids, w, T, x if sc else out, out, dT if sc else out,
                        Kc, KB=triton.next_power_of_2(Kc), R=R, SCATTER=sc,
                        num_warps=_nw("gs"))
    return out
