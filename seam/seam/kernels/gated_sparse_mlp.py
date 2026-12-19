"""GatedSparseMLP -- fused site (semantics in
reference/gated_sparse_mlp.py).

Built entirely from kernels that already exist:

  WHERE  gate_cuda.gate_fwd / gate_bwd   the gated MLP's gate: selection by
         |G x_hat| with the identity slot, tracked-set evidence + nomination
         for G's re-wiring ride its backward exactly as in the gated recipe.
         gate_fwd also computes a dense u = act(W1 x_hat); we hand it a zero
         [m, 8] dummy W1 (K*8 gathers, negligible) and drop that output.
  WHAT   sst_fwd with k_out = K*Delta1 (cap 4096): the half-A segment sum
         emits EVERY driven neuron, sentinel-padded -- there is no neuron
         TopK. sst_gather_sum (the tread-backward walk without dG) drives
         the value table V onto the same neuron list. sst_tread_fwd/bwd,
         called with the OUTPUT ids as the "source" rows, is the bounded
         fan-in read: each selected output gathers its own D2 neurons.

Sentinel entries (id = N_h) in the neuron list never match a target, carry
u = 0, and receive du = 0 (dh is 0 there), so every kernel below is safe
on the padded list.
"""

from __future__ import annotations

import os

import torch

from seam.kernels import gate_cuda, mlp_glue, selmode
from seam.kernels.support import _residual_slot
from seam.kernels.act import _ACT_GELU
from seam.kernels.sparse_mlp_ext import _gelu_grad, _load

_W1_DUMMY = {}


def _w1_dummy(m, dtype, device):
    k = (m, dtype, device)
    w = _W1_DUMMY.get(k)
    if w is None:
        w = torch.zeros(m, 8, dtype=dtype, device=device)
        _W1_DUMMY[k] = w
    return w


_ONE = {}

# Direct gradient accumulation. The training loop sets
# SeamModel._grad_direct before each forward: True when no cross-GPU
# gradient sum follows that micro-batch's backward (one rank, or a DDP
# no_sync micro-batch); SeamModel.forward copies it here and each site's
# forward records it. Then, when a table parameter (gadj, g1s, g2s) already
# has an fp32 .grad, the backward kernels add that table's gradient
# straight into .grad and the Function returns None for it: no zeroed
# [m, D] buffer and no AccumulateGrad add of it (~84 + 84 + 21 MB written
# per layer twice). The step's first micro-batch (.grad None) and a
# micro-batch whose backward is followed by the gradient sum keep the
# normal path (DDP's hooks must fire there). The sums are the same fp32
# terms added in another order (equal at fp32 rounding; the atomics' order
# was not fixed either). SEAM_GRAD_DIRECT_REF=1 (read per backward) keeps
# the normal path everywhere.
GRAD_DIRECT = False


def _f32_gain(g):
    """g.float().contiguous(). NOT cached: a cache keyed by
    the parameter's version counter (630fc4a) went stale -- optimizers
    write parameters through .data / foreach copies, which do not bump the
    version counter, so the site kept reading the gain of the first step
    (a model change; found by the 4-rank rank_check's swap counts)."""
    if g.dtype == torch.float32 and g.is_contiguous():
        return g
    return g.float().contiguous()


def _sq_mean(valf):
    """valf.pow(2).mean(1, keepdim=True) in one launch: stream_ops' sq_mean
    runs torch.mean's summation order (checked against torch once per
    shape by stream_ops._tree_ok, else torch's two launches). The same
    bits; SEAM_MLP_GLUE_REF=1 keeps torch."""
    if not os.environ.get("SEAM_MLP_GLUE_REF") and valf.is_cuda:
        from seam.kernels import stream_ops
        if stream_ops.available() and stream_ops._tree_ok(valf):
            return stream_ops._load().sq_mean(valf)
    return valf.pow(2).mean(1, keepdim=True)


def _grad_into(ctx, p):
    """p.grad when this backward may add into it directly, else None."""
    if not ctx.direct or os.environ.get("SEAM_GRAD_DIRECT_REF"):
        return None
    g = p.grad
    if (g is None or g.dtype != torch.float32 or not g.is_cuda
            or not g.is_contiguous() or g.shape != p.shape):
        return None
    return g


def _one(device):
    """A cached fp32 [1] one (the drive kernels' unused scale argument)."""
    w = _ONE.get(device)
    if w is None:
        w = torch.ones(1, dtype=torch.float32, device=device)
        _ONE[device] = w
    return w


def _rf(name):
    """A profiler region label (torch.profiler.record_function) while a
    profiler runs, else nothing (the SEAM_PROFILE tables name the site's
    stages: mlp.gate / mlp.drive / mlp.read / mlp.push_* forward,
    mlp.*_bwd backward)."""
    if torch.autograd._profiler_enabled():
        return torch.profiler.record_function(name)
    import contextlib
    return contextlib.nullcontext()


def _rms_bwd(dxh, valf, gain_idx, r, K):
    """rmsnorm backward for x_hat = val * r * gain[idx] (r per token)."""
    dot = (dxh * gain_idx * valf).sum(1, keepdim=True)
    dval = dxh * gain_idx * r - (r ** 3 / K) * dot * valf
    dgain_c = dxh * valf * r
    return dval, dgain_c


class _SparseMLP2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, idx, val, gain, adj_g, gadj, a1, g1, a2, g2, av, vw,
                gamma, gamma_p, eps, k_out, ev, stash_to, Nh, n_cap, gate,
                agg=("sort",), lookup="search", ws_q=None, ws_R=None,
                push_b=None, push_w=None,
                beta=None, push_mode=None):
        ext = _load()
        # push_mode: None (the read table a2 / g2), or (m_out, general):
        # the push table push_b / push_w (seam/push_mlp.py); general =
        # beta is not statically 0 (the selection then waits for h)
        push = push_mode is not None
        general = push and bool(push_mode[1])
        # push_mode[2]: None, or lam = the SWITCHED push MLP
        # (seam/push_mlp.py "SWITCHED ROLES": the neurons select and give
        # the linear term, the gate multiplies); torch selection only
        sw = push and len(push_mode) > 2 and push_mode[2] is not None
        # lookup = "bitmap": the read and the backward find a target's
        # position in the kept list through a bitmap + rank instead of a
        # binary search (sparse_mlp.cu "bitmap + rank lookup"): the same
        # positions, so the same numbers
        # "bitmap-fused": also the drive backward's input gradients from
        # the same walk (sums in a different fixed order: equal at
        # rounding, not bit for bit)
        bm = lookup in ("bitmap", "bitmap-fused")
        N, K = idx.reshape(-1, idx.shape[-1]).shape
        idxf = idx.reshape(N, K).contiguous()
        valf = val.reshape(N, K).float().contiguous()
        gnf = gain.detach().contiguous()
        m, D1 = a1.shape
        gamf = gamma.detach().reshape(1).float().contiguous()
        gpf = gamma_p.detach().reshape(1).float().contiguous()
        one = _one(val.device)
        gnff = _f32_gain(gnf)
        # the elementwise chains around the kernels as fused kernels
        # (kernels/mlp_glue: the same values bit for bit; None = the torch
        # chains below, the reference)
        ge = mlp_glue.ext() if (av is None and valf.is_cuda) else None
        # ---- WHERE: gate selection (og = gate score p_j, ores = residual)
        if not (general or sw):
            with _rf("mlp.gate"):
                w1d = _w1_dummy(m, gnf.dtype, val.device)
                _u, oi, og, ores = gate_cuda.gate_fwd(
                    idxf, valf, gnf, w1d, adj_g.contiguous(),
                    gadj.detach().contiguous(), eps, False, _ACT_GELU, k_out)
                oi = oi.contiguous()
        # ---- WHAT: every driven neuron
        KOn = min(4096, K * D1) if not n_cap else min(int(n_cap), K * D1)
        g1d = g1.detach().contiguous()
        _r_drive = _rf("mlp.drive")
        _r_drive.__enter__()
        if agg[0] == "sort":
            nidx, u = ext.sst_fwd(idxf, valf, gnff,
                                  a1.contiguous(), g1d,
                                  None, None, one, KOn, Nh, eps, True, 0.0)
        else:
            # sort-free drive (kernels/agg_select.py): the same ascending,
            # sentinel-padded list
            from seam.kernels import agg_select
            nidx, u = agg_select.drive(
                agg, idxf, valf, gnff, a1.contiguous(),
                g1d, KOn, Nh, eps)
        _r_drive.__exit__(None, None, None)
        nt = None if stash_to is None else stash_to.__dict__.get("ntier_ref")
        if nt is not None:
            # --push-tiers (train/tiers.py on neuron rows): this micro-batch's
            # kept neurons; the sentinel id Nh counts weight 0
            nf = nidx.reshape(-1)
            nt.observe(nf.clamp(max=Nh).long(), (nf < Nh).float())
        if ge is not None:
            # the mean of squares stays torch's reduction (its summation
            # order); the clamp, rsqrt, gain gather and x_hat in one kernel
            msq = _sq_mean(valf)
            r = torch.empty_like(msq)
            xh = torch.empty_like(valf)
            ge.mlp_pre(valf, idxf, gnff, msq, r, xh, float(eps))
        else:
            r = (valf.pow(2).mean(1, keepdim=True).clamp_min(1e-30)
                 + eps).rsqrt()
            gidx = gnff[idxf.long()]
            xh = (valf * r * gidx).contiguous()
        h = torch.nn.functional.gelu(u)
        v = None
        if av is not None:
            if bm:
                v = ext.sst_gather_sum_bm(idxf, av.contiguous(),
                                          vw.detach().contiguous(), nidx, xh,
                                          Nh)
            else:
                v = ext.sst_gather_sum(idxf, av.contiguous(),
                                       vw.detach().contiguous(), nidx, xh)
            h = h * v
        h = h.contiguous()
        okey = None
        # the push MLP's kernels (kernels/push_ops.py; SEAM_PUSH_REF=1 keeps
        # the torch path of seam/push_mlp.py, their reference)
        pfast = False
        if push:
            from seam.kernels import push_ops
            pfast = push_ops.enabled(valf)
        _r_sel = _rf("mlp.push_select") if general else None
        if general:
            _r_sel.__enter__()
        if general:
            # the push selection over gate candidates + pushed targets
            # (seam/push_mlp.py select_general)
            if pfast and push_ops.select_fits(
                    K, nidx.shape[1], adj_g.shape[1], push_b.shape[1],
                    k_out, push_mode[0]):
                oi, og, ores, okey = push_ops.select(
                    idxf, valf, gnff, adj_g, gadj, eps, nidx, h, push_b,
                    push_w, beta, k_out, push_mode[0])
            else:
                from seam import push_mlp
                oi, og, ores, okey = push_mlp.select_general(
                    idxf, valf, gnff, adj_g, gadj, eps, nidx, h, push_b,
                    push_w, beta, k_out, Nh, push_mode[0])
        if general:
            _r_sel.__exit__(None, None, None)
        ssw = None
        if sw:
            # the switched selection: key z_push + lam s (torch; NOT the
            # beta kernel, whose key is p + beta z)
            from seam import push_mlp
            with _rf("mlp.push_select"):
                oi, og, ores, okey, ssw = push_mlp.select_switch(
                    idxf, valf, gnff, adj_g, gadj, eps, nidx, h, push_b,
                    push_w, push_mode[2], k_out, Nh, push_mode[0])
        plan = None
        # ---- read at the selected outputs
        _r_read = _rf("mlp.push_pull" if push else "mlp.read")
        _r_read.__enter__()
        if push and pfast:
            z = push_ops.pull_fwd(oi, nidx, h, push_b, push_w, push_mode[0])
        elif push:
            from seam import push_mlp
            plan = push_mlp.pull_plan(oi, nidx, push_b, Nh, push_mode[0])
            z = push_mlp.pull_fwd(plan, push_w, h, oi.numel()) \
                .view(oi.shape)
        elif bm:
            z = ext.sst_tread_fwd_bm(oi, a2.contiguous(),
                                     g2.detach().contiguous(), nidx, h, Nh)
        else:
            z = ext.sst_tread_fwd(oi, a2.contiguous(),
                                  g2.detach().contiguous(), nidx, h)
        _r_read.__exit__(None, None, None)
        zw = None
        if ws_q is not None:
            # the linear workspace (seam/workspace.py): z_j += <R_j, q> at
            # the selected outputs; everything below sees the sum
            from seam import workspace as _ws
            zw = _ws.site_terms(oi, ws_q.detach(), ws_R.detach())
            z = (z + zw).contiguous()
        if sw:
            # SWITCHED: y = res + z (gamma_p + gamma p); gamma_p is g_z
            y = ores + z * (gpf + gamf * og)
        elif ge is not None:
            y = torch.empty_like(z)
            ge.mlp_post(ores.contiguous(), og.contiguous(), z.contiguous(),
                        gpf, gamf, y, bool(gate))
        elif gate:
            # variant B: the gate score multiplies (linear floor + read)
            y = ores + og * (gpf + gamf * z)
        else:
            y = ores + gpf * og + gamf * z
        ctx.pos = None
        if sw:
            ctx.pos = (okey > 0) & (y > 0)
            ctx.ste = None
            y = torch.where(ctx.pos, y, torch.zeros_like(y))
        elif general:
            # the push's own term; an output keeps its value only if its
            # key and its value are positive
            y = y + beta.detach().float() * z
            ctx.pos = (okey > 0) & (y > 0)
            ctx.ste = None
            y = torch.where(ctx.pos, y, torch.zeros_like(y))
        elif selmode.on("gate"):
            # signed selection (kernels/selmode.py): an output keeps its
            # value only if its gate is positive and the value came out
            # positive; the rest are exact zeros with no gradient
            ctx.pos = (og > 0) & (y > 0)
            # cfg.pos_ste: the outputs zeroed for their value alone
            ctx.ste = (og > 0) & ~ctx.pos \
                if os.environ.get("SEAM_POS_STE") else None
            y = torch.where(ctx.pos, y, torch.zeros_like(y))
        ctx.gate = bool(gate)
        ctx.direct = bool(GRAD_DIRECT)
        ctx.tables = (gadj, g1, g2)
        ctx.push = push
        ctx.general = general
        ctx.sw = sw
        ctx.sw_s = ssw
        ctx.plan = plan
        ctx.pfast = pfast
        ctx.push_t = (push_b, push_w, beta) if push else None
        ctx.m_out = push_mode[0] if push else 0
        ctx.save_for_backward(idxf, valf, gain, adj_g, gadj, a1, g1, a2, g2,
                              gamma, gamma_p, oi, og, nidx, u, z, xh, r,
                              *(() if av is None else (av, vw, v)),
                              *(() if ws_q is None else (ws_q, ws_R)))
        ctx.ws = ws_q is not None
        ctx.ws_R_param = ws_R
        ctx.zw = zw
        ctx.eps = eps
        ctx.ev = ev
        ctx.stash_to = stash_to
        ctx.has_v = av is not None
        ctx.nh = Nh
        ctx.bm = bm
        ctx.fuse_dx = lookup == "bitmap-fused"
        ctx.y_out = y if push else None
        shp = idx.shape[:-1] + (k_out,)
        return oi.view(shp), y.to(val.dtype).view(shp)

    @staticmethod
    def backward(ctx, _doi, dy):
        ext = _load()
        saved = ctx.saved_tensors
        (idxf, valf, gain, adj_g, gadj, a1, g1, a2, g2, gamma, gamma_p, oi,
         og, nidx, u, z, xh, r) = saved[:18]
        av = vw = v = None
        if ctx.has_v:
            av, vw, v = saved[18:21]
        eps = ctx.eps
        N, K = idxf.shape
        KO = oi.shape[1]
        if ctx.pos is not None:
            m = ctx.pos.view(dy.shape)
            if ctx.ste is not None:
                m = m | (ctx.ste.view(dy.shape) & (dy < 0))
            dy = dy * m.to(dy.dtype)
        gnf = gain.detach().contiguous()
        gamf = gamma.detach().reshape(1).float().contiguous()
        gpf = gamma_p.detach().reshape(1).float().contiguous()
        one = _one(valf.device)
        gnff = _f32_gain(gnf)
        ge = mlp_glue.ext() if (not ctx.has_v and valf.is_cuda) else None
        # the switched value has no fused pre-kernel: torch below
        gpre = None if ctx.sw else ge
        dyf = dy.reshape(N, KO).contiguous().float()
        if gpre is not None:
            # d p, d z, the residual passthrough and the tokens' terms of
            # d gamma_p / d gamma in one kernel (mlp_glue.mlp_bwd_pre)
            ddg = torch.empty_like(dyf)
            dz = torch.empty_like(dyf)
            dval_res = torch.empty_like(valf)
            part = torch.empty(N, 2, dtype=torch.float64, device=valf.device)
            ge.mlp_bwd_pre(dyf, oi, idxf, og.contiguous(), z.contiguous(),
                           gpf, gamf, ddg, dz, dval_res, part,
                           bool(ctx.gate))
            ps = part.sum(0)
            dgamma_p, dgamma = ps[0], ps[1]
        else:
            # residual passthrough: y_j includes res_j for j in the input
            # support
            inv = _residual_slot(oi, idxf)                # [N, K] slot or -1
            dval_res = torch.where(inv >= 0, dyf.gather(1, inv.clamp_min(0)),
                                   torch.zeros_like(valf))
        if gpre is not None:
            pass
        elif ctx.sw:
            # y = res + z (gp + gam p): dz = dy (gp + gam p), dp = dy gam z
            # (the gate's evidence for i -> j is x_hat_i dp_j, the push
            # table's h_n dz_j: both from these)
            dgamma_p = (z * dyf).sum()
            dgamma = (og * z * dyf).sum()
            ddg = (gamf * z * dyf).contiguous()
            dz = ((gpf + gamf * og) * dyf).contiguous()
        elif ctx.gate:
            # y = res + p (gp + gam z): dp = dy (gp + gam z), dz = dy gam p
            dgamma_p = (og * dyf).sum()
            dgamma = (og * z * dyf).sum()
            ddg = (dyf * (gpf + gamf * z)).contiguous()
            dz = (gamf * og * dyf).contiguous()
        else:
            dgamma_p = (og * dyf).sum()
            dgamma = (z * dyf).sum()
            # d gate score = gamma_p * dy (independent of the read)
            ddg = (gpf * dyf).contiguous()
            dz = (gamf * dyf).contiguous()
        dbeta = dpw = None
        if ctx.general:
            # y += beta z: dz += beta dy, d beta = sum z dy
            betaf = ctx.push_t[2].detach().float()
            dz = (dz + betaf * dyf).contiguous()
            dbeta = (z * dyf).sum()
        dws_q = dws_R = None
        if ctx.ws:
            # the linear workspace's q and R (seam/workspace.py): dw = dz
            from seam import workspace as _ws
            ws_q, ws_R = saved[-2:]
            # dR straight into ws_R.grad when allowed (GRAD_DIRECT above)
            into_R = _grad_into(ctx, ctx.ws_R_param)
            dws_q, dws_R = _ws.site_grads(oi, ws_q.detach(),
                                          ws_R.detach(), dz, into=into_R)
            dws_q = dws_q.to(ws_q.dtype)
            dws_R = None if into_R is not None else dws_R.to(ws_R.dtype)
        # ---- WHERE backward: the gate's gradient; evidence/nomination ride it
        tr = evt = ev2t = filt = res = None
        seed = 0
        if ctx.ev is not None:
            tr, evt, ev2t, filt, res, seed = ctx.ev
        # seed: the step (legacy A-Res) or, under cfg.rw_race, the
        # shared-draw race's args list (block._gate_ev; seam/rw_race.py)
        race = seed if isinstance(seed, (list, tuple)) else None
        p_gadj, p_g1, p_g2 = ctx.tables
        into_gadj = _grad_into(ctx, p_gadj)
        _r = _rf("mlp.gate_bwd")
        _r.__enter__()
        dgadj, dxh_g = gate_cuda.gate_bwd(idxf, valf, gnf, gadj.contiguous(),
                                          adj_g.contiguous(), oi, ddg,
                                          tr, evt, ev2t, filt, res,
                                          seed=0 if race else seed,
                                          p_d=32, eps=eps, diag_unit=False,
                                          race=race, dgadj_out=into_gadj)
        _r.__exit__(None, None, None)
        # ---- read backward
        _r = _rf("mlp.push_pull_bwd" if ctx.push else "mlp.read_bwd")
        _r.__enter__()
        h = torch.nn.functional.gelu(u)
        hv = (h * v).contiguous() if v is not None else h.contiguous()
        bm, nh = ctx.bm, ctx.nh
        into_g2 = _grad_into(ctx, p_g2) if (bm and not ctx.push) else None
        if ctx.push and ctx.pfast:
            # the push table's backward (kernels/push_ops.py)
            from seam.kernels import push_ops
            dpw, dh = push_ops.pull_bwd(oi, nidx, hv, dz, ctx.push_t[0],
                                        ctx.push_t[1], ctx.m_out)
            dg2 = None
        elif ctx.push:
            # the push table's backward on the forward's pull plan
            from seam import push_mlp
            dpw, dh = push_mlp.pull_bwd(ctx.plan, ctx.push_t[1], hv, dz)
            dg2 = None
        elif into_g2 is not None:
            dg2, dh = ext.sst_tread_bwd_bm_into(oi, a2.contiguous(),
                                                g2.contiguous(), nidx, hv,
                                                dz, nh, into_g2)
        elif bm:
            dg2, dh = ext.sst_tread_bwd_bm(oi, a2.contiguous(),
                                           g2.contiguous(), nidx, hv, dz, nh)
        else:
            dg2, dh = ext.sst_tread_bwd(oi, a2.contiguous(), g2.contiguous(),
                                        nidx, hv, dz)
        _r.__exit__(None, None, None)
        dxh = dxh_g.float()
        dvw = None
        if v is not None:
            dv = (dh * h).contiguous()
            du = dh * _gelu_grad(u) * v
            # dV[i,s] = x_hat_i * dv[AV[i,s]]  (tread bwd with h := dv, dtr := x_hat)
            if bm:
                dvw, _ = ext.sst_tread_bwd_bm(idxf, av.contiguous(),
                                              vw.contiguous(), nidx, dv, xh,
                                              nh)
                # d x_hat_i += sum_s vw[i,s] dv[AV[i,s]]
                dxh = dxh + ext.sst_tread_fwd_bm(
                    idxf, av.contiguous(), vw.contiguous(), nidx, dv, nh)
            else:
                dvw, _ = ext.sst_tread_bwd(idxf, av.contiguous(),
                                           vw.contiguous(), nidx, dv, xh)
                dxh = dxh + ext.sst_tread_fwd(
                    idxf, av.contiguous(), vw.contiguous(), nidx, dv)
        elif ge is not None:
            dv = None
            du = torch.empty_like(u)
            ge.gelu_grad_mul(dh.contiguous(), u, du)
        else:
            dv = None
            du = dh * _gelu_grad(u)
        du = du.contiguous()
        # ---- drive backward (rmsnorm inside the kernel)
        _r = _rf("mlp.drive_bwd")
        _r.__enter__()
        into_g1 = _grad_into(ctx, p_g1) if bm else None
        if into_g1 is not None:
            dg1, dval_n, _dd, dgain_c, _g0 = ext.sst_bwd_bm_into(
                idxf, valf, gnff, a1.contiguous(),
                g1.contiguous(), None, nidx, du, one, eps, True, nh,
                ctx.fuse_dx, into_g1)
        elif bm:
            dg1, dval_n, _dd, dgain_c, _g0 = ext.sst_bwd_bm(
                idxf, valf, gnff, a1.contiguous(),
                g1.contiguous(), None, nidx, du, one, eps, True, nh,
                ctx.fuse_dx)
        else:
            dg1, dval_n, _dd, dgain_c, _g0 = ext.sst_bwd(
                idxf, valf, gnff, a1.contiguous(),
                g1.contiguous(), None, nidx, du, one, eps, True)
        _r.__exit__(None, None, None)
        # rmsnorm backward for the gate + V paths' d x_hat
        dgain = torch.zeros_like(gain, dtype=torch.float32)
        if ge is not None:
            dval = torch.empty_like(valf)
            ge.mlp_bwd_post(dxh.contiguous(), valf, idxf, gnff, r,
                            dval_res, dval_n.contiguous(),
                            dgain_c.contiguous(), dval, dgain)
        else:
            gidx = gnff[idxf.long()]
            dval_x, dgain_c2 = _rms_bwd(dxh, valf, gidx, r, K)
            dval = dval_res + dval_n + dval_x
            dgain.scatter_add_(0, idxf.reshape(-1).long(),
                               (dgain_c + dgain_c2).reshape(-1))
        tp = (getattr(ctx.stash_to, "_sm_track_pack", None)
              if ctx.stash_to is not None else None)
        if tp is not None:
            # a1s / a2s tracked evidence + race (seam/sm_rewire.py): the
            # drive's rows are the inputs (x_hat, du on the kept neurons),
            # the read's the selected outputs (dz, h on the same list)
            from seam import sm_rewire
            du_e = du.detach()
            if ctx.push:
                # a1 as always; the push table's rows are the kept
                # neurons (h), its targets the selected outputs (dz)
                from seam import push_mlp
                with _rf("mlp.a1_evidence"):
                    sm_rewire.accumulate(tp["a1"], idxf, xh, nidx, du_e,
                                         ctx.nh)
                if "push" in tp:
                    with _rf("mlp.push_evidence"):
                        push_mlp.accumulate(tp["push"], nidx, hv, oi, dz,
                                            ctx.m_out)
            else:
                with _rf("mlp.a1a2_evidence"):
                    sm_rewire.accumulate_pair(tp["a1"], idxf, xh, du_e,
                                              tp["a2"], oi, dz, hv, nidx,
                                              ctx.nh)
        if ctx.stash_to is not None:
            # refresh scorer inputs (model.rewire_step): per-token sources,
            # activations, gradients for the three what-tables
            ctx.stash_to._sm_stash = {
                "idx": idxf, "xhat": xh, "val": valf, "nidx": nidx, "h": hv,
                "u": u, "du": du.detach(), "oi": oi, "dz": dz, "og": og,
                "z": z,
                **({"dv": dv} if dv is not None else {}),
                **({"z_ws": ctx.zw} if ctx.zw is not None else {}),
                **({"push_plan": ctx.plan, "y": ctx.y_out}
                   if ctx.push else {}),
                **({"sw_s": ctx.sw_s} if ctx.sw else {}),
            }
        # a table added into its .grad above returns None (no AccumulateGrad)
        return (None, dval.view(dy.shape[:-1] + (K,)).to(dy.dtype),
                dgain.to(gain.dtype), None,
                None if into_gadj is not None else dgadj.to(gadj.dtype),
                None, None if into_g1 is not None else dg1.to(g1.dtype),
                None, (None if (into_g2 is not None or dg2 is None)
                       else dg2.to(g2.dtype)),
                None, None if dvw is None else dvw.to(vw.dtype),
                dgamma.to(gamma.dtype), dgamma_p.to(gamma_p.dtype),
                None, None, None, None, None, None, None, None, None,
                dws_q, dws_R, None,
                None if dpw is None else dpw.to(ctx.push_t[1].dtype),
                (None if dbeta is None or not ctx.push_t[2].requires_grad
                 else dbeta.to(ctx.push_t[2].dtype).reshape(
                     ctx.push_t[2].shape)), None)


def sparse_mlp2_site(idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gamma,
                     gamma_p, av=None, vw=None, eps=0.0, k_out=None, ev=None,
                     stash_to=None, n_h=None, n_cap=0, gate=False,
                     agg=("sort",), lookup="search", ws_q=None,
                     ws_R=None, push_b=None, push_w=None, beta=None,
                     m_out=None, switch=None):
    """Fused drop-in for seam.reference.gated_sparse_mlp.sparse_mlp2_site.

    ev: the gated gate's (adj_track, ev_track, ev2_track, filt, res, seed)
    tuple, or None; stash_to: block whose `_sm_stash` receives the refresh
    scorer's inputs. n_h: neuron count (default m). ws_q [N, r] / ws_R [m_write, r]: the linear
    workspace (seam/workspace.py), z_j += <ws_R[j], ws_q> at the selected
    outputs; None = absent (the site is then unchanged bit for bit).
    push_b / push_w [n_h, C]: the push table in place of a2 / g2
    (seam/push_mlp.py; m_out = the id space it writes); beta None = the
    static 0 (today's selection by gate_fwd), else a 0-dim tensor >= 0.
    switch: None, or lam: the switched push MLP (seam/push_mlp.py
    "SWITCHED ROLES"; beta must be None; the selection is torch)."""
    if switch is not None and (push_b is None or beta is not None):
        raise ValueError("switch needs the push table and no beta")
    K = idx.shape[-1]
    k_out = K if k_out is None else k_out
    n_h = a1.shape[0] if n_h is None else int(n_h)
    return _SparseMLP2.apply(idx, val, gain, adj_g, gadj, a1, g1, a2, g2,
                             av, vw, gamma, gamma_p, eps, k_out, ev,
                             stash_to, n_h, int(n_cap), bool(gate),
                             tuple(agg), str(lookup), ws_q, ws_R, push_b,
                             push_w,
                             beta,
                             None if push_b is None else
                             (int(m_out if m_out is not None
                                  else a1.shape[0]), beta is not None,
                              None if switch is None else float(switch)))
