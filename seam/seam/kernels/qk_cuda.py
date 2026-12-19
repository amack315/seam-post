"""JIT loader + autograd Function for the fused sparse-QK selection
(cuda/qk_fwd.cu). Built lazily like gate_cuda; `available()` gates the
fast path and seam/attention.py falls back to the torch qk_select (with
checkpointing) when the build is unavailable.

The BACKWARD is exact and torch-side: winners' gradients are routed to
the contributing edges by membership test (per-token searchsorted of the
candidate ids against the sorted winner ids) -- an O(N * U) pass with no
recompute of the sort/segsum/select forward, which is what lets the
forward drop activation checkpointing (the checkpoint recompute was a
full extra forward per layer). dgain scatters use index_put_(accumulate)
atomics -- gradient-only, the same class as the embedding backward.
Degenerate pad rows (winners repeated at coefficient 0) may misattribute
their pad slots' gradient onto the real winner -- confined to pad rows,
same acceptance as gate_fwd.cu's pad note."""

from __future__ import annotations

import os

import torch

_ext = None
_err: Exception | None = None


def _load():
    global _ext, _err
    if os.environ.get("SEAM_DISABLE_QK_CUDA"):
        return None
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build_qk")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_qk_fwd",
                    sources=[os.path.join(d, "qk_fwd.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:                              # pragma: no cover
        _err = e
    return _ext


def available() -> bool:
    return _load() is not None


class QKSelectFn(torch.autograd.Function):
    """Fused forward (qk_fwd.cu) + exact membership backward. Inputs:
    in_idx [B,T,K] int32, in_c [B,T,K] (grad), adj [m,D] int32,
    g_q/g_k [m,D] fp32 (grad), qk_k, mbits."""

    @staticmethod
    def forward(ctx, in_idx, in_c, adj, g_q, g_k, qk_k, mbits,
                ev_pack=None, step=0):
        # ev_pack (qk_rewire): (adj_track, ev, ev2, res, ones) -- the
        # backward additionally accumulates tracked-slot evidence and feeds
        # the nomination reservoir (seam/qk_rewire.py). Non-differentiable
        # side state, the gated_mlp `ev` precedent.
        B, T, K = in_idx.shape
        xc = in_c.reshape(B * T, K).float().contiguous()
        ii = in_idx.reshape(B * T, K).contiguous()
        ext = _load()
        q_ids, q_c, k_ids, k_c, k_norm = ext.qk_fwd(
            ii, xc, adj, g_q, g_k, qk_k, mbits)
        ctx.save_for_backward(in_idx, in_c, adj, g_q, g_k,
                              q_ids, k_ids, k_c, k_norm)
        ctx.meta = (B, T, K, qk_k)
        ctx.qk_ev = (ev_pack, int(step))
        out = (k_ids.reshape(B, T, qk_k),
               k_c.reshape(B, T, qk_k).to(in_c.dtype),
               q_ids.reshape(B, T, qk_k),
               q_c.reshape(B, T, qk_k).to(in_c.dtype))
        ctx.mark_non_differentiable(out[0], out[2])
        return out

    @staticmethod
    def backward(ctx, _d_kids, d_kc, _d_qids, d_qc):
        in_idx, in_c, adj, g_q, g_k, q_ids, k_ids, k_c, k_norm = \
            ctx.saved_tensors
        B, T, K, KO = ctx.meta
        N = B * T
        D = adj.shape[1]
        dev = in_idx.device
        # k normalization chain: k = v / max(||v||, TINY)
        d_kc = d_kc.reshape(N, KO).float()
        d_qc = d_qc.reshape(N, KO).float()
        nrm = k_norm.clamp_min(1e-30).unsqueeze(-1)
        mask = (k_norm > 1e-30).float().unsqueeze(-1)
        kc = k_c
        dv_k = d_kc / nrm - mask * (kc * d_kc).sum(-1, keepdim=True) \
            * kc / nrm
        ev_pack, _step = getattr(ctx, "qk_ev", (None, 0))
        ext = _load()
        if ext is not None and hasattr(ext, "qk_bwd"):
            # in-SM membership routing (qk_bwd_kernel): replaces the
            # [N, K*D]-wide sort/searchsorted/index_add chain below
            ii = in_idx.reshape(N, K).contiguous()
            xcf = in_c.reshape(N, K).float().contiguous()
            d_in = torch.empty(N, K, dtype=torch.float32, device=dev)
            dg_q = torch.zeros_like(g_q)
            dg_k = torch.zeros_like(g_k)
            if ev_pack is not None and hasattr(ext, "qk_bwd_ev"):
                # FUSED rewiring epilogue: tracked evidence +
                # A-Res nomination ride the same kernel pass -- replaces the
                # standalone gate_evidence/nominate hooks (+1.4 s/step, and
                # their sorted-shadow search saw UNSORTED winners: evidence
                # was partially corrupted in the standalone era; the fused
                # kernel sorts winner lists in SMEM first).
                # ev_pack: tied -> one 5-tuple used for both sides; untied
                # -> (k_pack, q_pack).
                if isinstance(ev_pack[0], tuple):
                    pk_, pq_ = ev_pack
                else:
                    pk_ = pq_ = ev_pack
                # pack[5]: shared-draw race (k-side, q-side) args or None
                # (cfg.rw_race; seam/rw_race.py) -- same for both packs
                race = pk_[5] if len(pk_) > 5 else None
                rk, rq = race if race is not None else ([], [])
                ext.qk_bwd_ev(ii, xcf, adj, g_q, g_k, q_ids, k_ids,
                              d_qc.contiguous(), dv_k.contiguous(),
                              d_in, dg_q, dg_k,
                              pk_[0], pk_[1], pk_[2], pk_[3],
                              pq_[0], pq_[1], pq_[2], pq_[3],
                              _step * 2 + 0, _step * 2 + 1,
                              [int(v) for v in rk], [int(v) for v in rq])
            else:
                if ev_pack is not None:
                    raise RuntimeError("qk rewiring needs the qk_bwd_ev "
                                       "extension (stale build?)")
                ext.qk_bwd(ii, xcf, adj, g_q, g_k, q_ids, k_ids,
                           d_qc.contiguous(), dv_k.contiguous(),
                           d_in, dg_q, dg_k)
            return (None, d_in.reshape(B, T, K).to(in_c.dtype), None,
                    dg_q, dg_k, None, None, None, None)
        il = in_idx.reshape(N, K).long()
        ilr = il.repeat_interleave(D, dim=-1)               # [N, K*D]
        cand = adj[il].reshape(N, K * D)
        xrep = in_c.reshape(N, K).float().repeat_interleave(D, dim=-1)
        slots = (torch.arange(K * D, device=dev) % D).expand(N, K * D)
        d_in = torch.zeros(N, K, D, dtype=torch.float32, device=dev)
        dg_q = torch.zeros_like(g_q)
        dg_k = torch.zeros_like(g_k)
        for wid, dwin, dg, gside in ((q_ids, d_qc, dg_q, g_q),
                                     (k_ids, dv_k, dg_k, g_k)):
            ws, wo = wid.long().sort(-1)
            dws = dwin.gather(-1, wo)
            pos = torch.searchsorted(ws, cand).clamp_max(KO - 1)
            hit = ws.gather(-1, pos) == cand
            de = dws.gather(-1, pos) * hit.float()          # [N, K*D]
            d_in += (gside[ilr, slots] * de).reshape(N, K, D)
            # flat atomic index_add, NOT index_put_(accumulate=True): the
            # latter takes torch's sort-based path (5.5 of the 8.9 ms bwd
            # in a profile). Atomic grads = the accepted class.
            dg.view(-1).index_add_(0, (ilr * D + slots).reshape(-1),
                                   (xrep * de).reshape(-1))
        d_in = d_in.sum(-1).reshape(B, T, K).to(in_c.dtype)
        return None, d_in, None, dg_q, dg_k, None, None, None, None
