"""Linear workspace: a dense, linear rank-r path inside the gated sparse MLP
(cfg.ws_rank > 0; --ws-rank; off by default; the recipe uses rank 128).

WHAT. Per layer l, at the MLP site (the same input stream the neurons
read, the same normalised values x_hat, the same gate-selected outputs):

    c      = sum_k x_hat_k * s_{h(k)} * E[core(k)]          [r]  dense code
    q      = A_l c                                           [r]
    z_j   += <R_j, q>      for every gate-selected output j

so the workspace's term enters exactly where the neurons' read z_j does,
y_j = res_j + p_j (gamma_p + gamma_mlp z_j) (reference/gated_sparse_mlp.py
"gate" form; under --pos-sel the sign clamp sees the sum). The sum runs
over the whole stream: core slots (s = 1) and attention slots, where the
attention feature (i, h) (packed id m_core + h m_head + i, seam/heads.py)
reads E[i] scaled by the head's learned s_h. Parameters:
  ws_E [m_core, r]   one vector per core feature, shared by all layers,
                     init N(0, 1 / sqrt(r)) per entry;
  ws_R [m_core, r]   one vector per output (core) feature, shared by all
                     layers, init 0, so at step 0 the model IS the same
                     model without the workspace;
  ws_A [r, r]        per layer (Block.ws_A), init identity;
  ws_s [attn_heads]  per head, shared by all layers, init 1.
All are ordinary dense parameters (MasterAdamW at --lr, no weight decay;
DDP averages their gradients like any other; rank identity holds as for
every parameter stepped by the averaged gradient).

WHY (measured on a 24-layer model without the workspace, trained on
28.5B tokens, at step 26,000): the MLP's neurons collapse onto ~327 "hub"
neurons per layer
(top 1%), largely the ids the power-law drive init makes hubs; hubs hold
~93% of the neuron edges and carry real contextual information (zeroing
them +15 nats, a per-hub constant +4.35, a per-current-token mean +2.28),
and their per-token mean activations form a semantic, GPT-2-like
embedding. Reading: the hubs are an init-seeded DENSE CORE the sparse MLP
builds for itself. This factors the dense part out explicitly as
something simple (linear, rank r) and lets the neuron wiring start
uniform (--sm-a1-init uniform), to test whether the model performs the
same while the incentive to build hubs goes away.

MEASURED (4 layers, B=8, 6000 steps, one H200 per run):
the workspace lowers val by 0.03-0.06 against the same model without it on 3 seeds
(uniform start: -0.064 / -0.042 / -0.027; power-law start: -0.060 /
-0.026), for +28% step time. Hubs RE-FORM from the uniform start anyway
(top-1% input-edge share 0.011 -> 0.56-0.60 at 6000, still rising; without
the workspace 0.81), and with the power-law start the profile is the same: the
workspace does not remove the incentive to build hubs.

HOW (kernels, the default on CUDA; seam/kernels/workspace_ops.py). The
code comes straight from the site's input stream (code_stream /
_CodeStream): one Triton program per token gathers the token's K rows of
E as a [K, r] tile, forms x_hat itself (the site's arithmetic: val
rsqrt(mean val^2 + eps) gain[idx]) and scales attention slots by s_h;
its backward gives d val, d gain (the rmsnorm backward), dE and the ds
terms in one program. q = c A_l^T is a cuBLAS GEMM. The MLP site adds
<R_j, q> to z at its selected outputs j (gather_dot) and its backward
returns dq and dR (gather_sum, dR added in the same walk) -- the site
owns dz (kernels/gated_sparse_mlp.py, the reference's `ws_q` / `ws_R`
arguments). dE, dR and d gain are fp32 atomic sums (equal to the
reference at fp32 rounding; rank identity holds because they are
gradients, all-reduced by DDP), and under the site's GRAD_DIRECT (no
gradient sum after this micro-batch) dE / dR are added straight into
E.grad / R.grad: E and R are shared by every layer, so this saves a
zeroed [m_core, r] buffer and its accumulation per layer.

SEAM_WS_REF=1 (read per call) keeps the plain-torch path below, the
reference the kernels are tested against (tests/test_workspace.py):
x_hat in torch (xhat), the code as a chunked gather + bmm (_Code), the
site term / grads as chunked gathers + bmm with embedding-backward
scatters (site_terms / site_grads).

MEASURED (B200; on a 65,536-token
stream captured from a real 24-layer model with the workspace, workspace forward +
backward alone): plain torch 30.8 ms, kernels 3.0 ms (code backward
1.56 ms of which the dE atomics ~0.8, site backward 0.65, code forward
0.36, site term 0.20, GEMMs 0.16). At 8,192 tokens (the 8-GPU run's
micro-batch per GPU): 0.45 ms CUDA time. A training step (one rank,
B=8 x accum 8 = 65,536 tokens, 24 layers, rank 128 + --unembed-d 8192
--sm-read-core-rows): 1.66 s without the workspace, 1.76 s with the
kernels (+5.8%), 2.46 s on the plain-torch path (+49%); 4 ranks
(262,144 tokens/step): 1.69 s without, 1.79 s with the kernels (+6%). The dE / dR
atomics run at the hardware's atomic rate (uniform ids cost the same as
the real Zipf-heavy ones: no contention), so what is left is mostly
bytes; kernels/workspace_ops.py lists what was tried and was slower.

In the code: SeamModel builds ws_E / ws_R / ws_s (seam/model.py),
Block.ws_A and the call in Block._mlp_sparse (seam/reference/block.py);
tests/test_workspace.py checks code() and the site term against an
explicit loop, the fused site against the reference, and the kernels
against the plain-torch path (values and every gradient, the model
included, and the direct accumulation).
"""

from __future__ import annotations

import os

import torch

# rows of the [N, K_out, r] gather of R handled at once in site_terms
_CHUNK = 8192


def xhat(idx: torch.Tensor, val: torch.Tensor, gain: torch.Tensor,
         eps: float) -> torch.Tensor:
    """x_hat as the MLP site forms it (fp32): val * rsqrt(mean(val^2) +
    eps) * gain[idx], differentiable in val and gain."""
    v = val.float()
    r = (v.pow(2).mean(-1, keepdim=True).clamp_min(1e-30) + eps).rsqrt()
    # index_select, not gain[idx]: the advanced-indexing backward
    # (sort-based index_put) with ~1M Zipf-heavy indices into a short
    # vector was ~200 ms per call; index_select's is an index_add
    gi = gain.float().index_select(0, idx.reshape(-1).long()) \
        .view(idx.shape)
    return v * r * gi


def _ref() -> bool:
    """SEAM_WS_REF=1: the plain-torch path (the reference the kernels are
    tested against); read at call time."""
    return bool(os.environ.get("SEAM_WS_REF"))


_DBG = {"n": 0}


def _debug(tag, outs, ins):
    """SEAM_WS_DEBUG=1: stop at the first non-finite workspace output and
    save its inputs (a host sync per call; debugging only)."""
    if not os.environ.get("SEAM_WS_DEBUG"):
        return
    bad = [k for k, v in outs.items()
           if v is not None and not bool(torch.isfinite(v).all())]
    if bad:
        _DBG["n"] += 1
        f = os.path.join(os.environ.get("SEAM_WS_DEBUG_DIR", "."),
                         f"wsdump_{tag}_{os.getpid()}_{_DBG['n']}.pt")
        torch.save({k: (v.detach().cpu() if torch.is_tensor(v) else v)
                    for k, v in {**ins, **outs}.items()}, f)
        bin_ = [k for k, v in ins.items() if torch.is_tensor(v)
                and v.is_floating_point() and not bool(torch.isfinite(v).all())]
        print(f"[ws-debug] non-finite {bad} in {tag} (non-finite inputs: "
              f"{bin_}); saved {f}", flush=True)


def _fast(t: torch.Tensor) -> bool:
    return t.is_cuda and not _ref()


def code_stream(idx: torch.Tensor, val: torch.Tensor, gain: torch.Tensor,
                E: torch.Tensor, s: torch.Tensor | None, eps: float,
                m_core: int, m_head: int) -> torch.Tensor:
    """c [N, r] straight from the site's input stream: x_hat (xhat) and the
    code (code) in one, differentiable in val, gain, E and s. The kernels
    form x_hat inside the code's walk and fuse its rmsnorm backward into
    the code's backward (_CodeStream); SEAM_WS_REF=1 / CPU: xhat + code."""
    K = idx.shape[-1]
    pow2 = lambda x: x > 0 and x & (x - 1) == 0
    if not (_fast(E) and pow2(K) and pow2(E.shape[1])):
        # (the kernels' tiles need power-of-two K and r)
        return code(idx, xhat(idx, val, gain, eps), E, s, m_core, m_head)
    heads = s is not None and bool(m_head)
    return _CodeStream.apply(idx.reshape(-1, K), val.reshape(-1, K), gain,
                             E, s if heads else None, float(eps),
                             m_core if heads else 0, m_head if heads else 0)


def code(idx: torch.Tensor, xh: torch.Tensor, E: torch.Tensor,
         s: torch.Tensor | None, m_core: int, m_head: int) -> torch.Tensor:
    """c [N, r] = sum_k xh_k s_{h(k)} E[core(k)] over the K stream slots.
    idx/xh [..., K]; s [n_heads] or None (no attention channel)."""
    K = idx.shape[-1]
    ii = idx.reshape(-1, K).long()
    w = xh.reshape(-1, K).float()
    if s is not None and m_head:
        ch = torch.where(ii < m_core, torch.zeros_like(ii),
                         (ii - m_core).clamp_min(0) // m_head + 1)
        core = torch.where(ii < m_core, ii,
                           (ii - m_core).clamp_min(0) % m_head)
        s1 = torch.cat([torch.ones(1, dtype=torch.float32, device=s.device),
                        s.float()])
        # a one-hot matmul, not s1[ch]: ds is then a plain reduction (the
        # indexing backwards accumulate ~1M entries into 9 addresses)
        oh = torch.nn.functional.one_hot(ch, s1.shape[0]).float()
        w = w * (oh @ s1)
    else:
        core = ii
    return _Code.apply(core, w, E)


class _Code(torch.autograd.Function):
    """c [N, r] = sum_k w[n, k] E[core[n, k]] in chunks of rows (bmm over
    the gathered rows); dE through aten's embedding backward (sort-based).
    F.embedding_bag with per_sample_weights was 4.5x a whole 4-layer
    training step (2.2 s against 0.49 s; its weight backward on Zipf-heavy
    ids), hence this."""

    @staticmethod
    def forward(ctx, core, w, E):
        N, K = core.shape
        c = torch.empty(N, E.shape[1], dtype=torch.float32, device=E.device)
        Ef = E.float()
        for a in range(0, N, _CHUNK):
            b = min(N, a + _CHUNK)
            c[a:b] = torch.bmm(w[a:b].float().unsqueeze(1),
                               Ef[core[a:b]]).squeeze(1)
        ctx.save_for_backward(core, w, E)
        return c

    @staticmethod
    def backward(ctx, dc):
        core, w, E = ctx.saved_tensors
        N, K = core.shape
        r = E.shape[1]
        Ef = E.float()
        dc = dc.float()
        dw = torch.empty(N, K, dtype=torch.float32, device=E.device)
        dE = torch.zeros(E.shape[0], r, dtype=torch.float32, device=E.device)
        for a in range(0, N, _CHUNK):
            b = min(N, a + _CHUNK)
            dw[a:b] = torch.bmm(Ef[core[a:b]],
                                dc[a:b].unsqueeze(-1)).squeeze(-1)
            g = (w[a:b].float().unsqueeze(-1) * dc[a:b].unsqueeze(1))
            dE += torch.ops.aten.embedding_dense_backward(
                g.reshape(-1, r), core[a:b].reshape(-1), E.shape[0], -1,
                False)
        return None, dw.to(w.dtype), dE.to(E.dtype)


class _CodeStream(torch.autograd.Function):
    """code_stream on the kernels (kernels/workspace_ops.py code_fwd /
    code_bwd): one program per token each way; x_hat is formed in the
    forward, and the backward gives dxh, ds, dE and the rmsnorm backward
    (dval, dgain) in the same program. dE / dgain are fp32 atomic sums."""

    @staticmethod
    def forward(ctx, idx, val, gain, E, s, eps, m_core, m_head):
        from seam.kernels import workspace_ops as wo
        idx = idx.to(torch.int32).contiguous()
        val = val.contiguous()
        sf = None if s is None else s.float().contiguous()
        c, rs = wo.code_fwd(idx, val, gain.contiguous(),
                            E.float().contiguous(), sf, eps, m_core, m_head)
        _debug("code_fwd", {"c": c, "rs": rs},
               {"idx": idx, "val": val, "gain": gain, "E": E, "s": s})
        ctx.save_for_backward(idx, val, gain, E, s, rs)
        ctx.mm = (m_core, m_head)
        # dE straight into E.grad when no gradient sum follows this
        # backward (kernels/gated_sparse_mlp GRAD_DIRECT; E is shared by
        # every layer, so this saves 24 zeroed [m_core, r] buffers and
        # their accumulation per micro-batch)
        from seam.kernels import gated_sparse_mlp as _gsm
        ctx.direct = bool(_gsm.GRAD_DIRECT)
        ctx.E_param = E
        return c

    @staticmethod
    def backward(ctx, dc):
        from seam.kernels import workspace_ops as wo
        from seam.kernels import gated_sparse_mlp as _gsm
        idx, val, gain, E, s, rs = ctx.saved_tensors
        into = _gsm._grad_into(ctx, ctx.E_param)
        dval, dgain, dE, ds = wo.code_bwd(
            idx, val, gain.contiguous(), rs, E.float().contiguous(),
            None if s is None else s.float().contiguous(),
            dc.float().contiguous(), *ctx.mm, dE=into)
        _debug("code_bwd", {"dval": dval, "dgain": dgain, "ds": ds,
                            "dE": dE if into is None else None},
               {"idx": idx, "val": val, "gain": gain, "E": E, "s": s,
                "rs": rs, "dc": dc})
        return (None, dval.to(val.dtype), dgain.to(gain.dtype),
                None if into is not None else dE.to(E.dtype),
                None if s is None else ds.to(s.dtype), None, None, None)


def site_terms(oi: torch.Tensor, q: torch.Tensor, R: torch.Tensor):
    """w [N, K_out] = <R[oi], q> (no autograd; the site's backward calls
    site_grads)."""
    if _fast(R) and R.shape[1] & (R.shape[1] - 1) == 0:
        from seam.kernels import workspace_ops as wo
        w = wo.gather_dot(oi.to(torch.int32).contiguous(),
                          R.float().contiguous(), q.float().contiguous())
        _debug("site_fwd", {"w": w}, {"oi": oi, "q": q, "R": R})
        return w
    N, KO = oi.shape
    w = torch.empty(N, KO, dtype=torch.float32, device=q.device)
    Rf = R.float()
    for a in range(0, N, _CHUNK):
        b = min(N, a + _CHUNK)
        Rg = Rf[oi[a:b].long()]                        # [n, KO, r]
        w[a:b] = torch.bmm(Rg, q[a:b].float().unsqueeze(-1)).squeeze(-1)
    return w


def site_grads(oi: torch.Tensor, q: torch.Tensor, R: torch.Tensor,
               dw: torch.Tensor, into: torch.Tensor | None = None):
    """(dq [N, r], dR [m_rows, r]) for w = <R[oi], q> given dw [N, K_out].
    into: an fp32 buffer (R's .grad) the kernels add dR into instead; dR
    is then None (the plain-torch path adds its dR into it the same way)."""
    if _fast(R) and R.shape[1] & (R.shape[1] - 1) == 0:
        from seam.kernels import workspace_ops as wo
        oi32 = oi.to(torch.int32).contiguous()
        Rf = R.float().contiguous()
        qf = q.float().contiguous()
        dR = torch.zeros_like(Rf) if into is None else into
        dq = wo.gather_sum(oi32, dw.float().contiguous(), Rf, x=qf, dT=dR)
        _debug("site_bwd", {"dq": dq, "dR": dR if into is None else None},
               {"oi": oi, "q": q, "R": R, "dw": dw})
        return dq, (dR if into is None else None)
    N, KO = oi.shape
    Rf = R.float()
    dq = torch.empty(N, q.shape[1], dtype=torch.float32, device=q.device)
    dR = torch.zeros_like(Rf)
    dwf = dw.float()
    for a in range(0, N, _CHUNK):
        b = min(N, a + _CHUNK)
        o = oi[a:b].long()
        Rg = Rf[o]                                     # [n, KO, r]
        dq[a:b] = torch.bmm(dwf[a:b].unsqueeze(1), Rg).squeeze(1)
        dR += torch.ops.aten.embedding_dense_backward(
            (dwf[a:b].unsqueeze(-1) * q[a:b].float().unsqueeze(1))
            .reshape(-1, q.shape[1]), o.reshape(-1), Rf.shape[0], -1, False)
    if into is not None:
        into += dR
        return dq, None
    return dq, dR


class _SiteTerm(torch.autograd.Function):
    """w = <R[oi], q> with autograd (the reference site's form)."""

    @staticmethod
    def forward(ctx, oi, q, R):
        ctx.save_for_backward(oi, q, R)
        return site_terms(oi, q, R)

    @staticmethod
    def backward(ctx, dw):
        oi, q, R = ctx.saved_tensors
        dq, dR = site_grads(oi, q, R, dw)
        return None, dq.to(q.dtype), dR.to(R.dtype)


def site_term(oi, q, R):
    return _SiteTerm.apply(oi, q, R)


def init_params(cfg, device=None):
    """(E, R, s) at init, drawn from a generator of their own so that every
    other parameter is drawn exactly as without the workspace."""
    r = cfg.ws_rank
    g = torch.Generator().manual_seed(cfg.seed_init * 7919 + 17)
    E = torch.randn(cfg.m_write, r, generator=g) / r ** 0.5 \
        * cfg.ws_e_init
    R = torch.zeros(cfg.m_write, r)
    s = torch.ones(cfg.attn_heads) if cfg.attn_heads else None
    return E, R, s
