"""The channel-split read for selected values only (cfg.out_sel ==
"abs_sum"; seam/heads.py).

The decode keeps out_kv value-ledger slots per token, chosen by the
magnitude of the single-channel read |sum_g z(v, g)|, and needs the
per-channel scores z(v, g) only at those slots. KvChanSelFn runs the
channel scan's state and intra-chunk match block exactly as
KvChanScanFn (kv_chan_cuda._chan_forward) but replaces its read: per
chunk, one single-channel read (the match block summed over channels
times the chunk's values, plus the carry read with every query in one
channel) to select, then the per-channel scores of the selected slots
only:

  intra:  z(t, v, g) += sum_{s, u: vsid[s, u] = v} A_g[t, s] vc[s, u]
  carry:  z(t, v, g) += rscale_t sum_{k: qch_k = g} qc_k
                        sum_e [S_id[qs_k, e] = v] S_c[qs_k, e]

(_intra_sel, _carry_sel). The dense score block Z [B, T, G, Nv] is never
written in the forward. The backward scatters the selected scores'
gradient into a dense dZ and runs KvChanScanFn's backward unchanged.

Equivalent to selecting on the dense channel scan's Z summed over
channels (heads.head_attention's reference path) up to rounding of the
selection key and the scores (fp32; in bf16 the within-chunk products
take A in bf16, as the dense read's bmm does)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from seam.kernels.kv_chan_cuda import KvChanScanFn, _chan_forward, _load


@triton.jit
def _intra_sel(a_ptr, sa_b, vs_ptr, vc_ptr, sel_ptr, out_ptr, C, G,
               KV: tl.constexpr, NU: tl.constexpr, NUP: tl.constexpr,
               GP: tl.constexpr, BS: tl.constexpr, LOGKV: tl.constexpr,
               BF16: tl.constexpr):
    """One token t of a chunk: out[t, g, i] = sum over the chunk's writes
    (s, u), s <= t, of slot sel[t, i] of A_g[t, s] * vc[s, u]: A's row
    times P[s, i] = sum_u [vsid[s, u] = sel[t, i]] vc[s, u]. BF16: on
    tensor cores with A in bf16 (the dense read's bmm also takes A in the
    stream dtype); else in fp32."""
    t = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    kv = tl.arange(0, KV)
    gg = tl.arange(0, GP)
    sb = tl.arange(0, BS)
    uu = tl.arange(0, NUP)
    selb = sel_ptr + (b * C + t) * KV
    acc = tl.zeros([GP, KV], dtype=tl.float32)
    for s0 in range(0, t + 1, BS):         # causal: A_g[t, s > t] = 0
        s = s0 + sb
        ok = (s[:, None] < C) & (uu[None, :] < NU)            # [BS, NUP]
        off = (b * C + s[:, None]) * NU + uu[None, :]
        vid = tl.load(vs_ptr + off, mask=ok, other=-1)
        vcv = tl.load(vc_ptr + off, mask=ok, other=0.0).to(tl.float32)
        lo = tl.zeros([BS, NUP], dtype=tl.int32)
        for i in tl.static_range(LOGKV):
            mid = lo + (KV >> (i + 1))
            pv = tl.load(selb + mid)
            lo = tl.where(pv <= vid, mid, lo)
        found = (tl.load(selb + lo) == vid) & ok
        # P[s, i]: the token's writes placed at their selected slot
        hit = (lo[:, :, None] == kv[None, None, :]) & found[:, :, None]
        place = tl.sum(tl.where(hit, vcv[:, :, None], 0.0), 1)  # [BS, KV]
        a = tl.load(a_ptr + b * sa_b + (gg[:, None] * C + t) * C + s[None, :],
                    mask=(gg[:, None] < G) & (s[None, :] < C), other=0.0)
        if BF16:
            acc += tl.dot(a.to(tl.bfloat16), place.to(tl.bfloat16))
        else:
            acc += tl.dot(a, place, input_precision="ieee")
    o = out_ptr + ((b * C + t) * G + gg[:, None]) * KV + kv[None, :]
    tl.store(o, acc, mask=gg[:, None] < G)


@triton.jit
def _carry_sel(sid_ptr, sc_ptr, qs_ptr, qc_ptr, qch_ptr, rs_ptr, sel_ptr,
               out_ptr, C, KQ, Nk1, T, t0, G, R: tl.constexpr,
               KV: tl.constexpr, GP: tl.constexpr, LOGKV: tl.constexpr):
    """One token t of a chunk: out[t, g, i] += rscale_t * sum over its
    channel-g queries k of qc_k * (the chunk-start state row qs_k's entry
    for slot sel[t, i]). (Two query rows per step with a tf32 one-hot
    product was 3.4x slower than this per-row reduction.)"""
    t = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    kv = tl.arange(0, KV)
    gg = tl.arange(0, GP)
    e = tl.arange(0, R)
    selb = sel_ptr + (b * C + t) * KV
    qb = (b * C + t) * KQ
    acc = tl.zeros([GP, KV], dtype=tl.float32)
    for k in range(KQ):
        w = tl.load(qc_ptr + qb + k)
        if w != 0.0:
            row = tl.load(qs_ptr + qb + k).to(tl.int64)
            ch = tl.load(qch_ptr + qb + k)
            base = (b * Nk1 + row) * R
            vid = tl.load(sid_ptr + base + e)
            sc = tl.load(sc_ptr + base + e)
            lo = tl.zeros([R], dtype=tl.int32)
            for i in tl.static_range(LOGKV):
                mid = lo + (KV >> (i + 1))
                pv = tl.load(selb + mid)
                lo = tl.where(pv <= vid, mid, lo)
            found = tl.load(selb + lo) == vid
            contrib = tl.where(found, w * sc, 0.0)
            rowres = tl.sum(tl.where(lo[:, None] == kv[None, :],
                                     contrib[:, None], 0.0), 0)
            acc += tl.where(gg[:, None] == ch, rowres[None, :], 0.0)
    rs = tl.load(rs_ptr + b * T + t0 + t)
    o = out_ptr + ((b * C + t) * G + gg[:, None]) * KV + kv[None, :]
    m = gg[:, None] < G
    tl.store(o, tl.load(o, mask=m, other=0.0) + rs * acc, mask=m)


class KvChanSelFn(torch.autograd.Function):
    """(vsel [B, T, KV] int64, ascending; zz [B, T, G, KV] fp32): the KV
    value-ledger slots of largest |single-channel read| per token and
    their per-channel scores. Arguments as KvChanScanFn plus KV."""

    @staticmethod
    def forward(ctx, qsid, qch, ksid, vsid, qc, kc, vc, rscale, winv,
                lread, lc, Nk, Nv, kq, kk, nu, R, grace_F, lag, G, KV):
        B, T, _ = ksid.shape
        C = lread.shape[2]
        dev = vc.device
        gd = vc.dtype
        ext = _load()
        Zs = torch.empty(B, T, 1, Nv, dtype=gd, device=dev)
        vsel = torch.empty(B, T, KV, dtype=torch.int64, device=dev)
        zz = torch.zeros(B, T, G, KV, dtype=torch.float32, device=dev)
        one_ch = torch.zeros(B, C, kq, dtype=torch.int32, device=dev)
        GP = max(16, triton.next_power_of_2(G))
        LOGKV = KV.bit_length() - 1
        vcf = vc.float()

        def read(j, t0, n1v, vs, vcj, mk_vw, A_j, S_id, S_c, qs_j, qc_j,
                 qch_j, rsc):
            Vw = mk_vw()
            # selection: the single-channel read (all queries in channel 0)
            zin = torch.bmm(A_j.sum(1).to(gd), Vw).reshape(B, 1, C, n1v)
            ext.carry_into(S_id, S_c, qs_j, qc_j, one_ch, zin, rsc, Zs, n1v,
                           1, t0, 1 if j else 0, 0, None)
            tot = Zs[:, t0:t0 + C, 0, :n1v].float().abs()
            sel = tot.topk(KV, -1).indices.sort(-1).values.contiguous()
            vsel[:, t0:t0 + C] = sel
            out = torch.empty(B, C, G, KV, dtype=torch.float32, device=dev)
            _intra_sel[(C, B)](A_j, A_j.stride(0), vs.contiguous(),
                               vcf[:, t0:t0 + C].contiguous(), sel, out, C,
                               G, KV=KV, NU=nu,
                               NUP=triton.next_power_of_2(nu), GP=GP, BS=64,
                               LOGKV=LOGKV, BF16=gd == torch.bfloat16,
                               num_warps=4)
            if j:
                _carry_sel[(C, B)](S_id, S_c, qs_j, qc_j, qch_j, rsc, sel,
                                   out, C, kq, S_id.shape[1], T, t0, G,
                                   R=S_id.shape[2], KV=KV, GP=GP,
                                   LOGKV=LOGKV, num_warps=4)
            zz[:, t0:t0 + C] = out

        _chan_forward(ctx, read, qsid, qch, ksid, vsid, qc, kc, vc, rscale,
                      winv, lread, lc, Nk, Nv, kq, kk, nu, R, grace_F, lag,
                      G, extra=(vsel,), use_prep=False)
        ctx.mark_non_differentiable(vsel)
        return vsel, zz

    @staticmethod
    def backward(ctx, dvsel, dzz):
        vsel = ctx.saved_tensors[16]
        B, T, KV = vsel.shape
        Nv, G = ctx.meta[1], ctx.meta[9]
        gd = ctx.saved_tensors[6].dtype
        dZ = torch.zeros(B, T, G, Nv, dtype=gd, device=dzz.device)
        dZ.scatter_(3, vsel[:, :, None, :].expand(-1, -1, G, -1),
                    dzz.to(gd))
        return KvChanScanFn.backward(ctx, dZ) + (None,)
