"""Triton kernels for the circuit search's MLP recomputation (analysis only;
circuit_lib.Circ.mlp, the fast path; SEAM_CIRC_REF=1 runs the torch ops).

DRIVE: u[r, n] = sum over the row's slots k and the drive table's columns
s of g1[ii[r, k], s] * dm[row[r, k], s] * x_hat[r, k] at n = a1s[ii[r, k],
s] (dm: the edge stage's drive-edge masks, absent = 1), plus the driven
mask (some slot targets n). The torch path materialises the [N, K * sm_delta] int64 targets, weights and products
(gathers from the [m, sm_delta] tables: 21% of a step's GPU time at the
code model) and keeps them for the backward; the kernel reads
the table rows in place, accumulates with fp32 atomics (as torch's
scatter_add does: the summation order is not fixed either way), and the
backward re-reads the rows: grad x_hat[r, k] = sum_s w * du[r, a1s[ii, s]]
(deterministic), grad dm[row, s] += x_hat * g1 * du[r, a1s[ii, s]]
(index_add).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _drive_fwd(ii_ptr, x_ptr, a1s_ptr, g1_ptr, dm_ptr, row_ptr, u_ptr,
               drv_ptr, K, NH, D: tl.constexpr, BK: tl.constexpr,
               HAS_DM: tl.constexpr):
    r = tl.program_id(0)
    kb = tl.program_id(1)
    k = kb * BK + tl.arange(0, BK)
    km = k < K
    ids = tl.load(ii_ptr + r * K + k, mask=km, other=0).to(tl.int64)
    x = tl.load(x_ptr + r * K + k, mask=km, other=0.0)
    s = tl.arange(0, D)
    off = ids[:, None] * D + s[None, :]
    m2 = km[:, None]
    tgt = tl.load(a1s_ptr + off, mask=m2, other=0).to(tl.int64)
    w = tl.load(g1_ptr + off, mask=m2, other=0.0).to(tl.float32)
    if HAS_DM:
        rw = tl.load(row_ptr + r * K + k, mask=km, other=0).to(tl.int64)
        w = w * tl.load(dm_ptr + rw[:, None] * D + s[None, :], mask=m2,
                        other=0.0)
    dst = r.to(tl.int64) * NH + tgt
    tl.atomic_add(u_ptr + dst, w * x[:, None], mask=m2, sem="relaxed")
    tl.store(drv_ptr + dst, tl.full([BK, D], 1, tl.int8), mask=m2)


@triton.jit
def _drive_bwd(ii_ptr, x_ptr, a1s_ptr, g1_ptr, dm_ptr, row_ptr, du_ptr,
               gx_ptr, gw_ptr, K, NH, D: tl.constexpr, BK: tl.constexpr,
               HAS_DM: tl.constexpr, GRAD_DM: tl.constexpr):
    r = tl.program_id(0)
    kb = tl.program_id(1)
    k = kb * BK + tl.arange(0, BK)
    km = k < K
    ids = tl.load(ii_ptr + r * K + k, mask=km, other=0).to(tl.int64)
    s = tl.arange(0, D)
    off = ids[:, None] * D + s[None, :]
    m2 = km[:, None]
    tgt = tl.load(a1s_ptr + off, mask=m2, other=0).to(tl.int64)
    g = tl.load(g1_ptr + off, mask=m2, other=0.0).to(tl.float32)
    du = tl.load(du_ptr + r.to(tl.int64) * NH + tgt, mask=m2, other=0.0)
    w = g
    if HAS_DM:
        rw = tl.load(row_ptr + r * K + k, mask=km, other=0).to(tl.int64)
        w = g * tl.load(dm_ptr + rw[:, None] * D + s[None, :], mask=m2,
                        other=0.0)
    gx = tl.sum(w * du, axis=1)
    tl.store(gx_ptr + r * K + k, gx, mask=km)
    if GRAD_DM:
        x = tl.load(x_ptr + r * K + k, mask=km, other=0.0)
        po = (r.to(tl.int64) * K + k[:, None]) * D + s[None, :]
        tl.store(gw_ptr + po, g * du * x[:, None], mask=m2)


def _launch_dims(K):
    BK = 16
    return BK, triton.cdiv(K, BK)


class DriveFn(torch.autograd.Function):
    """(x_hat [N, K] fp32, ii [N, K] int, a1s [m, D] int, g1 [m, D],
    dm [R, D] fp32 or None, row [N, K] int (dm's row of each slot) or None,
    nh) -> (u [N, nh] fp32, driven [N, nh] bool)."""

    @staticmethod
    def forward(ctx, x, ii, a1s, g1, dm, row, nh):
        N, K = ii.shape
        D = a1s.shape[1]
        x = x.contiguous().float()
        ii = ii.contiguous()
        u = torch.zeros(N, nh, device=x.device, dtype=torch.float32)
        drv = torch.zeros(N, nh, device=x.device, dtype=torch.int8)
        has = dm is not None
        dmc = dm.detach().contiguous().float() if has else u
        rowc = row.contiguous() if has else ii
        BK, nkb = _launch_dims(K)
        _drive_fwd[(N, nkb)](ii, x, a1s, g1, dmc, rowc, u, drv, K, nh, D=D,
                             BK=BK, HAS_DM=has)
        ctx.save_for_backward(x, ii, a1s, g1, dmc if has else None,
                              rowc if has else None)
        ctx.nh, ctx.has = nh, has
        ctx.dm_shape = dm.shape if has else None
        ctx.mark_non_differentiable(drv)
        return u, drv.bool()

    @staticmethod
    def backward(ctx, du, _ddrv):
        x, ii, a1s, g1, dmc, rowc = ctx.saved_tensors
        N, K = ii.shape
        D = a1s.shape[1]
        du = du.contiguous().float()
        gx = torch.empty(N, K, device=x.device, dtype=torch.float32)
        gdm = ctx.has and ctx.needs_input_grad[4]
        gw = (torch.empty(N, K, D, device=x.device, dtype=torch.float32)
              if gdm else gx)
        BK, nkb = _launch_dims(K)
        _drive_bwd[(N, nkb)](ii, x, a1s, g1, dmc if ctx.has else gx,
                             rowc if ctx.has else ii, du, gx, gw, K, ctx.nh,
                             D=D, BK=BK, HAS_DM=ctx.has, GRAD_DM=gdm)
        g_dm = None
        if gdm:
            g_dm = torch.zeros(ctx.dm_shape, device=x.device,
                               dtype=torch.float32).index_add_(
                0, rowc.reshape(-1).long(), gw.view(N * K, D))
        return gx, None, None, None, g_dm, None, None


# PUSH GATHER: z[r, k] = sum_d w_in[j, d] h[r, n_in[j, d]] for the selected
# id j = oi[r, k] < m_write (0 for an attention id), from the push table by
# target (Circ._push_in, padded with weight 0). The torch path gathers the
# [N, Kout, D] neuron ids and weights (int64: 15% of a step's GPU time);
# the backward adds dz w into dh with fp32 atomics (torch's gather backward
# is a scatter_add with atomics too).

@triton.jit
def _push_fwd(oi_ptr, h_ptr, nin_ptr, win_ptr, z_ptr, KO, NH, MW,
              D: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0)
    kb = tl.program_id(1)
    k = kb * BK + tl.arange(0, BK)
    km = k < KO
    j = tl.load(oi_ptr + r * KO + k, mask=km, other=0).to(tl.int64)
    ok = km & (j < MW)
    j = tl.minimum(j, MW - 1)
    d = tl.arange(0, D)
    off = j[:, None] * D + d[None, :]
    m2 = ok[:, None]
    n = tl.load(nin_ptr + off, mask=m2, other=0).to(tl.int64)
    w = tl.load(win_ptr + off, mask=m2, other=0.0)
    hv = tl.load(h_ptr + r.to(tl.int64) * NH + n, mask=m2, other=0.0)
    z = tl.sum(w * hv, axis=1)
    tl.store(z_ptr + r * KO + k, z, mask=km)


@triton.jit
def _push_bwd(oi_ptr, dz_ptr, nin_ptr, win_ptr, dh_ptr, KO, NH, MW,
              D: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0)
    kb = tl.program_id(1)
    k = kb * BK + tl.arange(0, BK)
    km = k < KO
    j = tl.load(oi_ptr + r * KO + k, mask=km, other=0).to(tl.int64)
    ok = km & (j < MW)
    j = tl.minimum(j, MW - 1)
    dz = tl.load(dz_ptr + r * KO + k, mask=ok, other=0.0)
    d = tl.arange(0, D)
    off = j[:, None] * D + d[None, :]
    m2 = ok[:, None]
    n = tl.load(nin_ptr + off, mask=m2, other=0).to(tl.int64)
    w = tl.load(win_ptr + off, mask=m2, other=0.0)
    tl.atomic_add(dh_ptr + r.to(tl.int64) * NH + n, w * dz[:, None],
                  mask=m2 & (w != 0.0), sem="relaxed")


class PushFn(torch.autograd.Function):
    """(h [N, nh] fp32, oi [N, Kout] int, n_in [m_write, D] int32, w_in
    [m_write, D] fp32 (D a power of two), m_write) -> z [N, Kout] fp32."""

    @staticmethod
    def forward(ctx, h, oi, nin, win, mw):
        N, KO = oi.shape
        NH = h.shape[1]
        D = nin.shape[1]
        h = h.contiguous().float()
        oi = oi.contiguous()
        z = torch.empty(N, KO, device=h.device, dtype=torch.float32)
        BK = 16
        _push_fwd[(N, triton.cdiv(KO, BK))](oi, h, nin, win, z, KO, NH, mw,
                                            D=D, BK=BK)
        ctx.save_for_backward(oi, nin, win)
        ctx.NH, ctx.mw = NH, mw
        return z

    @staticmethod
    def backward(ctx, dz):
        oi, nin, win = ctx.saved_tensors
        N, KO = oi.shape
        D = nin.shape[1]
        dh = torch.zeros(N, ctx.NH, device=dz.device, dtype=torch.float32)
        BK = 16
        _push_bwd[(N, triton.cdiv(KO, BK))](oi, dz.contiguous().float(), nin,
                                            win, dh, KO, ctx.NH, ctx.mw, D=D,
                                            BK=BK)
        return dh, None, None, None, None


# ROW DOT: out[s, o] = <A[idx[s, o]], v[s]> for a table A [M, r] and
# vectors v [S, r] (the workspace term R_o . q at the selected outputs, and
# the edge terms R_o . P_k); the torch path gathers A[idx] as an [S, Ko, r]
# tensor (512 MB per layer at 8192 rows) and keeps it for the backward.
# Backward (v only; A is a constant): dv[s] = sum_o dout[s, o] A[idx[s, o]]
# (deterministic).

@triton.jit
def _rowdot_fwd(a_ptr, idx_ptr, v_ptr, o_ptr, KO, R: tl.constexpr,
                BO: tl.constexpr):
    s = tl.program_id(0)
    ob = tl.program_id(1)
    o = ob * BO + tl.arange(0, BO)
    om = o < KO
    j = tl.load(idx_ptr + s.to(tl.int64) * KO + o, mask=om, other=0).to(
        tl.int64)
    rr = tl.arange(0, R)
    v = tl.load(v_ptr + s.to(tl.int64) * R + rr)
    a = tl.load(a_ptr + j[:, None] * R + rr[None, :], mask=om[:, None],
                other=0.0)
    tl.store(o_ptr + s.to(tl.int64) * KO + o, tl.sum(a * v[None, :], axis=1),
             mask=om)


@triton.jit
def _rowdot_bwd(a_ptr, idx_ptr, do_ptr, dv_ptr, KO, R: tl.constexpr,
                BO: tl.constexpr):
    s = tl.program_id(0)
    rr = tl.arange(0, R)
    acc = tl.zeros([R], dtype=tl.float32)
    for o0 in range(0, KO, BO):
        o = o0 + tl.arange(0, BO)
        om = o < KO
        j = tl.load(idx_ptr + s.to(tl.int64) * KO + o, mask=om,
                    other=0).to(tl.int64)
        g = tl.load(do_ptr + s.to(tl.int64) * KO + o, mask=om, other=0.0)
        a = tl.load(a_ptr + j[:, None] * R + rr[None, :], mask=om[:, None],
                    other=0.0)
        acc += tl.sum(a * g[:, None], axis=0)
    tl.store(dv_ptr + s.to(tl.int64) * R + rr, acc)


class RowDotFn(torch.autograd.Function):
    """(A [M, r] fp32 contiguous, idx [S, Ko] int, v [S, r] fp32) -> [S, Ko]
    fp32; r a power of two."""

    @staticmethod
    def forward(ctx, A, idx, v):
        S, KO = idx.shape
        R = A.shape[1]
        idx = idx.contiguous()
        v = v.contiguous().float()
        out = torch.empty(S, KO, device=v.device, dtype=torch.float32)
        BO = 32
        _rowdot_fwd[(S, triton.cdiv(KO, BO))](A, idx, v, out, KO, R=R, BO=BO)
        ctx.save_for_backward(A, idx)
        return out

    @staticmethod
    def backward(ctx, do):
        A, idx = ctx.saved_tensors
        S, KO = idx.shape
        R = A.shape[1]
        dv = torch.empty(S, R, device=do.device, dtype=torch.float32)
        _rowdot_bwd[(S,)](A, idx, do.contiguous().float(), dv, KO, R=R, BO=32)
        return None, None, dv
