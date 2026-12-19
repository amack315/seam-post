"""GatedSparseMLP -- fp reference oracle.

Separates the routing decision from the value, with every matrix a
bounded-degree edge table:

    WHERE   p_j = sum_{i in S, s: G[i,s] = j} g_G[i,s] * x_hat_i      (gate scores;
            slot 0 of G is the identity slot, so every active feature is a
            candidate with p_i ~ x_hat_i at init)
            out = top_K |p_j|                                       (the gated MLP's
            selection, reference/gate.py::gate_scores + its tie rule)

    WHAT    u_n = sum_{i in S, s: A1[i,s] = n} g1[i,s] * x_hat_i     (drive; bounded
            fan-out; EVERY driven neuron is live -- no neuron TopK)
            v_n = sum_{i in S, s: AV[i,s] = n} vw[i,s] * x_hat_i     (mode "prod" only)
            h_n = gelu(u_n)            ("add")   |   gelu(u_n) * v_n   ("prod")
            z_j = sum_{s} g2[j,s] * h_{A2[j,s]}                       (read; A2 is a
            bounded FAN-IN list per OUTPUT feature j, gathered only at the K
            selected outputs)
            y_j = res_j + gamma_p * p_j + gamma * z_j                  ("add"/"prod")
            y_j = res_j + p_j * (gamma_p + gamma * z_j)                ("gate", variant B)

"gate": the gated MLP's multiplicative form with the
linear floor. Its point is the GATE'S GRADIENT: dL/dp_j = dy_j * (gamma_p
+ gamma z_j), so the evidence that re-wires G is weighted by the nonlinear
content at the target -- G learns to route toward targets where the read
has something to say, as the gated MLP's gate does (dL/dog = gamma z dy).
In "add" the gate's gradient is gamma_p dy regardless of z, so G is
trained as a purely linear routing map.

res_j is the residual value of j when j is in the input support (0
otherwise). The linear proposal gamma_p * p_j is the value's backbone: a
routed target whose read neurons are all silent still receives a nonzero,
differentiable value, which is what lets G's re-wiring (the gated gate's
scorer, which sees absent targets) learn routing. z adds nonlinear
content wherever j's fan-in neurons are driven; re-wiring A2 toward
neurons active when j is written is how nonlinearity accumulates at
routed targets. "prod" makes each neuron a gated product (sparse SwiGLU
with the linear skip): once AV's slot diverges from A1's, the neuron is
an explicit two-feature product.

Dense in m/N_h; fp64-capable; the oracle for kernels/gated_sparse_mlp.py.
"""

from __future__ import annotations

import torch

from seam.reference.gate import gate_scores
from seam.sparse import rms_normalize


def sparse_mlp2_site(idx, val, gain, adj_g, gadj, a1, g1, a2, g2, gamma,
                     gamma_p, av=None, vw=None, eps=0.0, k_out=None,
                     n_h=None, n_cap=0, gate=False, ws_q=None, ws_R=None,
                     push_b=None,
                     push_w=None, beta=None, switch=None):
    """(idx [., K] int32 asc, val) -> (idx_out [., K_out] asc, val_out).

    adj_g/gadj [m, Dg] (gate; slot 0 = self), a1/g1 [m, D1] (drive),
    a2/g2 [m, D2] (per-OUTPUT-feature fan-in read), av/vw [m, D1] or None
    (value drive, mode "prod"). n_h: neuron count (default m).
    ws_q [N, r] / ws_R [m_write, r] or None: the linear workspace
    (seam/workspace.py): z_j += <ws_R[j], ws_q> at every selected output.
    push_b [n_h, C] / push_w [n_h, C] or None: the PUSH table in place of
    the read table (seam/push_mlp.py; a2 / g2 are then ignored): z_j =
    sum of push_w[n, s] h_n over push_b[n, s] = j. beta: None (the key is
    p: today's selection) or a 0-dim tensor >= 0 (key p + beta z_push over
    gate candidates and pushed targets; y gains + beta z). Needs the
    signed gate selection (kernels/selmode.py "gate").
    switch: None, or lam (a float): the SWITCHED push MLP (seam/push_mlp.py
    "SWITCHED ROLES"; needs the push table, beta None): key_j = z_push_j +
    lam s_j over the self-voted ids (s_j = the gate's identity-slot votes
    landing on j) and the pushed ids, y_j = res_j + z_j (gamma_p + gamma
    p_j) with p_j the gate's full score, an exact zero unless key_j > 0
    and y_j > 0.
    """
    lead = idx.shape[:-1]
    K = idx.shape[-1]
    K_out = K if k_out is None else k_out
    m, D1 = a1.shape
    Nh = m if n_h is None else n_h
    acc = torch.float64 if val.dtype == torch.float64 else torch.float32
    ii = idx.reshape(-1, K).long()
    # the site's arithmetic is fp32 (fp64 under the oracle suites) whatever
    # the stream's dtype, as in the fused site (valf = val.float()): a bf16
    # stream is promoted BEFORE the normalization, not after it. (Rounding
    # x_hat and the gate scores to bf16 here, as an earlier version did,
    # moved ~1e-3 of the selected ids of a recipe checkpoint (bf16) and
    # every value at bf16 rounding.) Only the output is cast back.
    vv = val.reshape(-1, K).to(acc)
    gain = gain.to(acc)
    N = ii.shape[0]

    # WHERE: the gated gate's scores and selection (normative tie rule)
    cand, gsc, res, is_last = gate_scores(idx.reshape(N, K), vv, gain,
                                           adj_g, gadj, eps=eps,
                                           diag_unit=False)
    from seam.kernels import selmode
    pos_gate, pos_ncap = selmode.on("gate"), selmode.on("ncap")
    push = push_b is not None
    if push and not pos_gate:
        raise ValueError("the push table needs the signed gate selection")
    sw = switch is not None
    if sw and not (push and beta is None):
        raise ValueError("switch needs the push table and no beta")
    if not (push and (beta is not None or sw)):
        # the selection key: |gate|, or max(gate, 0) (kernels/selmode.py)
        key = (gsc.detach().clamp_min(0) if pos_gate
               else gsc.detach().abs()).masked_fill(~is_last, -1.0)
        order = torch.argsort(key.float() if key.dtype != torch.float64
                              else key, dim=-1, descending=True,
                              stable=True)[..., :K_out]
        oi = torch.gather(cand, -1, order)
        og = torch.gather(gsc, -1, order).to(acc)
        ores = torch.gather(res, -1, order).to(acc)
        oi, o2 = oi.sort(dim=-1)
        og = torch.gather(og, -1, o2)
        ores = torch.gather(ores, -1, o2)

    # WHAT: drive every neuron fed by an active feature
    xhat = rms_normalize(idx.reshape(N, K), vv, gain, eps=eps).to(acc)
    tgt1 = a1.long()[ii].reshape(N, K * D1)
    w1 = g1.to(acc)[ii].reshape(N, K * D1)
    u = torch.zeros(N, Nh, dtype=acc, device=val.device)
    u.scatter_add_(1, tgt1, w1 * xhat.repeat_interleave(D1, dim=1))
    usel = u
    if n_cap:
        # soft cap: keep the top-n_cap neurons by |u| (desc, then id asc);
        # the rest are as if not driven
        if pos_ncap:
            # by max(u, 0); driven neurons at u <= 0 fill leftover room in
            # id order, ahead of undriven ones
            drv = torch.zeros_like(u, dtype=torch.bool).scatter_(
                1, tgt1, True)
            nkey = torch.where(drv, usel.clamp_min(0),
                               torch.full_like(u, -1.0))
        else:
            nkey = usel.abs()
        order = torch.argsort(-nkey, dim=1, stable=True)[:, :n_cap]
        keep = torch.zeros_like(u, dtype=torch.bool).scatter_(1, order, True)
        u = u * keep
    h = torch.nn.functional.gelu(u)
    if av is not None:
        tgtv = av.long()[ii].reshape(N, K * D1)
        wv = vw.to(acc)[ii].reshape(N, K * D1)
        v = torch.zeros(N, Nh, dtype=acc, device=val.device)
        v.scatter_add_(1, tgtv, wv * xhat.repeat_interleave(D1, dim=1))
        if n_cap:
            v = v * keep
        h = h * v
    if push:
        # the push table (seam/push_mlp.py): z over every id, dense in m
        Cp = push_b.shape[1]
        nb = torch.arange(Nh, device=val.device).repeat_interleave(Cp)
        Wf = torch.zeros(Nh * m, dtype=acc, device=val.device).scatter_add(
            0, nb * m + push_b.long().reshape(-1),
            push_w.to(acc).reshape(-1))
        zall = h @ Wf.view(Nh, m)                               # [N, m]
        if sw:
            # SWITCHED: candidates = the self-voted ids (slot 0 of every
            # input row) and every pushed id with z > 0; key max(z + lam s,
            # 0) on the self-voted, z on the pushed-only, -2 elsewhere;
            # equal keys by id
            zd = zall.detach()
            t0 = adj_g.long()[ii, 0]                            # [N, K]
            sv = torch.zeros(N, m, dtype=acc, device=val.device) \
                .scatter_add_(1, t0, (gadj.detach().to(acc)[ii, 0]
                                      * xhat.detach()))
            iss = torch.zeros(N, m, dtype=torch.bool, device=val.device) \
                .scatter_(1, t0, True)
            keys = torch.where(iss, (zd + float(switch) * sv).clamp_min(0),
                               torch.where(zd > 0, zd,
                                           torch.full_like(zd, -2.0)))
            o2 = torch.argsort(keys, dim=1, descending=True,
                               stable=True)[:, :K_out]
            oi = o2.sort(1).values
            okey = keys.gather(1, oi)
            # the gate's full score p_j at every id (dense; differentiable)
            tg = adj_g.long()[ii].reshape(N, -1)
            pd = torch.zeros(N, m, dtype=acc, device=val.device).scatter_add(
                1, tg, (gadj.to(acc)[ii] * xhat[..., None]).reshape(N, -1))
            og = pd.gather(1, oi)
            il_ = idx.reshape(N, K).long().contiguous()
            pos_ = torch.searchsorted(il_, oi.contiguous()).clamp_(max=K - 1)
            ores = torch.where(il_.gather(1, pos_) == oi, vv.gather(1, pos_),
                               torch.zeros_like(og))
        elif beta is not None:
            # candidates: the gate's slots and every pushed-only id with
            # beta z > 0; key max(p + beta z, 0), equal keys by id
            bt = beta.detach().to(acc)
            zd = zall.detach()
            kg = (gsc.detach() + bt * zd.gather(1, cand.long())) \
                .clamp_min(0).masked_fill(~is_last, -1.0)
            isg = torch.zeros(N, m, dtype=torch.bool, device=val.device) \
                .scatter_(1, cand.long(), True)
            kpp = bt * zd
            kp = torch.where(~isg & (kpp > 0), kpp, torch.full_like(kpp, -2.0))
            ar = torch.arange(m, device=val.device).expand(N, m)
            ids = torch.cat([cand.long(), ar], 1)
            keys = torch.cat([kg.to(acc), kp], 1)
            ogs = torch.cat([gsc.to(acc), torch.zeros_like(kpp)], 1)
            il_ = idx.reshape(N, K).long().contiguous()
            pos_ = torch.searchsorted(il_, ar.contiguous()).clamp_(max=K - 1)
            resp = torch.where(il_.gather(1, pos_) == ar, vv.gather(1, pos_),
                               torch.zeros_like(kpp))
            rs = torch.cat([res.to(acc), resp], 1)
            o1 = torch.argsort(ids, dim=1, stable=True)
            ids, keys = ids.gather(1, o1), keys.gather(1, o1)
            ogs, rs = ogs.gather(1, o1), rs.gather(1, o1)
            o2 = torch.argsort(keys, dim=1, descending=True,
                               stable=True)[:, :K_out]
            oi = ids.gather(1, o2)
            oi, o3 = oi.sort(1)
            o2 = o2.gather(1, o3)
            og, ores, okey = ogs.gather(1, o2), rs.gather(1, o2), \
                keys.gather(1, o2)
        z = zall.gather(1, oi.long())
        ol = oi.long()
    else:
        # read: each selected output gathers its own fan-in list
        ol = oi.long()
        D2 = a2.shape[1]
        tgt2 = a2.long()[ol]                                    # [N, KO, D2]
        w2 = g2.to(acc)[ol]
        z = (w2 * h.gather(1, tgt2.reshape(N, K_out * D2))
             .reshape(N, K_out, D2)).sum(-1)
    if ws_q is not None:
        # the linear workspace's term (seam/workspace.py)
        R_ = ws_R.to(acc)[ol]                                   # [N, KO, r]
        z = z + (R_ * ws_q.reshape(N, -1).to(acc)[:, None, :]).sum(-1)
    if sw:
        # SWITCHED: the neurons give the linear term, the gate multiplies
        y = ores + z * (gamma_p.to(acc) + gamma.to(acc) * og)
        y = torch.where(((okey > 0) & (y > 0)).detach(), y,
                        torch.zeros_like(y))
    elif gate:
        y = ores + og * (gamma_p.to(acc) + gamma.to(acc) * z)
    else:
        y = ores + gamma_p.to(acc) * og + gamma.to(acc) * z
    if sw:
        pass
    elif push and beta is not None:
        # the push's own term; the key replaces the gate in the clamp
        y = y + beta.to(acc) * z
        y = torch.where(((okey > 0) & (y > 0)).detach(), y,
                        torch.zeros_like(y))
    elif pos_gate:
        # no negative value leaves the site: an output with a non-positive
        # gate or value is an exact zero (no gradient)
        y = torch.where(((og > 0) & (y > 0)).detach(), y,
                        torch.zeros_like(y))
    return (oi.to(torch.int32).reshape(*lead, K_out),
            y.to(val.dtype).reshape(*lead, K_out))
