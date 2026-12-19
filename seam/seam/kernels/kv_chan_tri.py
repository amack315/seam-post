"""Triton kernels of the channel-split scan's backward
(seam/kernels/kv_chan_cuda.py).

intra_bwd_gather: the intra-chunk read is z(t, g, v) = sum_s A_g[t, s]
Vw[s, v] with Vw[s, v] = sum_u [vsid[s, u] = v] vc[s, u] (nu writes per
token). Its backward

  dA_g[t, s] = sum_u dZ(t, g, vsid[s, u]) vc[s, u]
  dvc[s, u]  = sum_{t, g} A_g[t, s] dZ(t, g, vsid[s, u])

touches only the C * nu written slots, where the dense form (two bmms over
all n1v value slots: dZ Vw^T and A^T dZ, then a gather of the C * nu used
entries of the second) multiplies through the n1v - nu zeros of every Vw
row. One program per (token, batch row) gathers its dZ rows at the
chunk's writes; dvc is summed over tokens from per-token partials (no
atomics). (Masking the causal half, s > t, of the gathers: 0.585 -> 0.630
ms per layer, the full [C, nu] tile still issues; the stores of dA and
the partials dominate, not the dZ reads.)"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _intra_bwd_gather(dz_ptr, a_ptr, sa_b, vs_ptr, vc_ptr, da_ptr, sda_b,
                      part_ptr, T, t0, C, G, Nv, NU,
                      CP: tl.constexpr, NUP: tl.constexpr):
    t = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    s = tl.arange(0, CP)
    u = tl.arange(0, NUP)
    ok = (s[:, None] < C) & (u[None, :] < NU)            # [CP, NUP]
    w = (b * C + s[:, None]) * NU + u[None, :]
    vid = tl.load(vs_ptr + w, mask=ok, other=0)
    vcv = tl.load(vc_ptr + w, mask=ok, other=0.0).to(tl.float32)
    acc = tl.zeros([CP, NUP], dtype=tl.float32)
    for g in range(G):
        row = dz_ptr + ((b * T + t0 + t) * G + g) * Nv
        dz = tl.load(row + vid, mask=ok, other=0.0).to(tl.float32)
        # dA_g[t, s] = sum_u dz[s, u] vc[s, u]
        da = tl.sum(dz * vcv, 1)
        tl.store(da_ptr + b * sda_b + (g * C + t) * C + s, da, mask=s < C)
        a = tl.load(a_ptr + b * sa_b + (g * C + t) * C + s, mask=s < C,
                    other=0.0).to(tl.float32)
        acc += a[:, None] * dz
    tl.store(part_ptr + (b * C + t) * (C * NU) + s[:, None] * NU + u[None, :],
             acc, mask=ok)


def intra_bwd_gather(dZ, A_j, vs, vc, dA_j, t0):
    """dZ [B, T, G, Nv] (contiguous), A_j [B, G, C, C] (a chunk of the
    match block, any batch stride), vs / vc [B, C, nu] the chunk's value
    writes; writes dA_j [B, G, C, C] (fp32, any batch stride) and returns
    the chunk's dvc [B, C, nu] (fp32)."""
    B, T, G, Nv = dZ.shape
    C, nu = vs.shape[1], vs.shape[2]
    part = torch.empty(B, C, C * nu, dtype=torch.float32, device=dZ.device)
    _intra_bwd_gather[(C, B)](dZ, A_j, A_j.stride(0), vs.contiguous(),
                              vc.contiguous(), dA_j, dA_j.stride(0), part,
                              T, t0, C, G, Nv, nu,
                              CP=triton.next_power_of_2(C),
                              NUP=triton.next_power_of_2(nu), num_warps=8)
    return part.sum(1).reshape(B, C, nu)


@triton.jit
def _intra_bwd_gather_sp(pos_ptr, dzz_ptr, a_ptr, sa_b, vs_ptr, vc_ptr,
                         da_ptr, sda_b, part_ptr, T, t0, C, G, Nv, NU, KV,
                         CP: tl.constexpr, NUP: tl.constexpr):
    """_intra_bwd_gather for a score gradient given at each token's KV
    selected slots only: dzz [B, T, G, KV] and pos [B, T, Nv] (a slot's
    position among the token's selected ones, -1 if not selected). One
    gather of pos per write instead of G gathers from a [G, Nv] gradient
    block; the same products and sums.

    Only the writes of tokens s <= t are read: the match row A_g[t, s] is
    zero for s > t (causal), so those writes add nothing to the value
    gradient, and the match gradient dA_g[t, s] is consumed at causal
    pairs only (kv_chan.cu intra_bwd_ch, causal_range) and is left
    unwritten for s > t. On text every token's gradient reaches nearly
    every write through the few value slots most tokens write, so this was
    half of the kernel's gathers and stores."""
    t = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    s = tl.arange(0, CP)
    u = tl.arange(0, NUP)
    ok = (s[:, None] <= t) & (u[None, :] < NU)           # [CP, NUP]
    w = (b * C + s[:, None]) * NU + u[None, :]
    vid = tl.load(vs_ptr + w, mask=ok, other=0)
    vcv = tl.load(vc_ptr + w, mask=ok, other=0.0).to(tl.float32)
    tok = b * T + t0 + t
    p = tl.load(pos_ptr + tok * Nv + vid, mask=ok, other=-1).to(tl.int64)
    hit = ok & (p >= 0)
    acc = tl.zeros([CP, NUP], dtype=tl.float32)
    for g in range(G):
        row = dzz_ptr + (tok * G + g) * KV
        dz = tl.load(row + p, mask=hit, other=0.0).to(tl.float32)
        da = tl.sum(dz * vcv, 1)
        tl.store(da_ptr + b * sda_b + (g * C + t) * C + s, da, mask=s <= t)
        a = tl.load(a_ptr + b * sa_b + (g * C + t) * C + s, mask=s <= t,
                    other=0.0).to(tl.float32)
        acc += a[:, None] * dz
    tl.store(part_ptr + (b * C + t) * (C * NU) + s[:, None] * NU + u[None, :],
             acc, mask=(s[:, None] < C) & (u[None, :] < NU))


def intra_bwd_gather_sp(pos, dzz, A_j, vs, vc, dA_j, t0):
    """intra_bwd_gather with the score gradient at the selected slots:
    pos [B, T, Nv] int16, dzz [B, T, G, KV] (contiguous)."""
    B, T, G, KV = dzz.shape
    Nv = pos.shape[2]
    C, nu = vs.shape[1], vs.shape[2]
    part = torch.empty(B, C, C * nu, dtype=torch.float32, device=dzz.device)
    _intra_bwd_gather_sp[(C, B)](pos, dzz, A_j, A_j.stride(0),
                                 vs.contiguous(), vc.contiguous(), dA_j,
                                 dA_j.stride(0), part, T, t0, C, G, Nv, nu,
                                 KV, CP=triton.next_power_of_2(C),
                                 NUP=triton.next_power_of_2(nu), num_warps=8)
    return part.sum(1).reshape(B, C, nu)


@triton.jit
def _intra_gemm(a_ptr, sa_b, vw_ptr, z_ptr, nu_ptr, T, t0, C, G, Nv, n1v,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                IEEE: tl.constexpr):
    """Z[b, t0 + t, g, v] = sum_s A_g[t, s] Vw[s, v] for one (token tile,
    value tile, b * G + g); zero for v >= n1v. A_g[t, s] = 0 for s > t
    (causal), so the s-tiles past the token tile are skipped."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    bg = tl.program_id(2)
    b = (bg // G).to(tl.int64)
    g = bg % G
    tt = pm * BM + tl.arange(0, BM)
    vv = pn * BN + tl.arange(0, BN)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    # the ledger's slots are first-write ordered: sequence b has written
    # only slots < nused[b] by this chunk's end; the rest of Vw is zero
    nub = tl.minimum(tl.load(nu_ptr + b), n1v)
    if pn * BN < nub:
        kmax = tl.minimum(C, (pm + 1) * BM)
        for k0 in range(0, kmax, BK):
            kk = k0 + tl.arange(0, BK)
            a = tl.load(a_ptr + b * sa_b + (g * C + tt[:, None]) * C
                        + kk[None, :],
                        mask=(tt[:, None] < C) & (kk[None, :] < C), other=0.0)
            w = tl.load(vw_ptr + (b * C + kk[:, None]) * n1v + vv[None, :],
                        mask=(kk[:, None] < C) & (vv[None, :] < n1v),
                        other=0.0)
            if IEEE:
                acc += tl.dot(a, w, input_precision="ieee")
            else:
                acc += tl.dot(a, w)
    o = z_ptr + ((b * T + t0 + tt[:, None]) * G + g) * Nv + vv[None, :]
    tl.store(o, acc.to(z_ptr.dtype.element_ty),
             mask=(tt[:, None] < C) & (vv[None, :] < Nv))


def intra_gemm_into(A_j, Vw, Z, t0, nused):
    """(Not the default read: kv_chan.cu chunk_read takes the match row's
    nonzeros instead, 1.46 -> 1.05 ms per layer with the carry; this dense
    form runs under SEAM_CHAN_GEMM_READ=1.)
    The intra-chunk read A_j [B, G, C, C] @ Vw [B, C, n1v] written
    straight into Z [B, T, G, Nv] rows t0 .. t0 + C (zeros past n1v): no
    (g, t)-ordered intermediate for a layout pass, no separate zero fill
    of the tail. nused [B] int32: the value slots sequence b has written by
    the chunk's end (value tiles past it are written as zeros, not
    multiplied)."""
    B, T, G, Nv = Z.shape
    C, n1v = Vw.shape[1], Vw.shape[2]
    # tiles: H200, B = 16, G = 9, C = 512, Nv = 4096, both chunks: 128 x
    # 256 x 64 / 8 warps 0.78 ms per layer (64 x 128 x 64 / 4 warps 0.89;
    # 128 x 128 0.79-0.82; 64 x 64 1.16); chunk 1 at torch.bmm's time
    BM, BN, BK = 128, 256, 64
    grid = (triton.cdiv(C, BM), triton.cdiv(Nv, BN), B * G)
    _intra_gemm[grid](A_j, A_j.stride(0), Vw.contiguous(), Z, nused, T, t0,
                      C, G, Nv, n1v, BM=BM, BN=BN, BK=BK,
                      IEEE=Z.dtype == torch.float32, num_warps=8,
                      num_stages=3)
