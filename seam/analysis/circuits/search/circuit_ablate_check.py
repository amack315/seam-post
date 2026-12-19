"""Sanity checks of circuit_lib's "const" / "zero" ablation (circuit_lib
docstring, ABLATION MODES).

    python circuit_ablate_check.py --tiny            # CPU
    python circuit_ablate_check.py --ckpt X --means M.pt \\
        --task-file T.jsonl --tasks a,b [--n-items 16] [--out J.json]

  1. all masks 1 (every candidate kept): "const" and "zero" against the
     unmodified model (max |logit diff| at every valid position).
  2. a slow reference for single pruned core features (one C[l] in the
     middle of the network, one C[L] at the readout, one C[0]): the stream
     literally WIDENED by one slot holding (F, mu_F) at every position of
     that layer (F's own slot zeroed), run through the model's own
     attention (heads.head_attention with K_core + 1) and the masked
     site's sparse path (gate_scores' segment sums, the drive scatter, the
     workspace code over the widened row), every normalisation patched to
     divide by the original K; against the masked "const" path (dense gate,
     constant tables, head_attention_virtual). With cfg.evict_dump the
     reference also makes the two eviction deposits of every block
     (reference/block.py _evict_deposit, the torch chain) and adds them to
     the readout's input, with the pruned feature depositing nothing (it
     is removed from the stream, and a virtual entry is written nowhere).
     Without them it is ~28 logits from the trained code model with
     NOTHING pruned (the tiny CPU model has evict_dump off, so the CPU test
     cannot see this). Check (2) therefore first reports
     the reference with no virtual entry against the model: on a bf16
     checkpoint that is the rounding floor the comparison is read against.
  3. all masks 0 under "const" (and "zero"): how much the logits still vary
     with the position: the spread over positions, sum_t |lg_t - mean_t
     lg| / T, against the unmodified model's, and the share of it that
     the current token explains (spread of the per-token means).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", ".."))  # the tree root (seam/)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import circuit_lib as CL  # noqa: E402


# ---------------------------------------------------------------- models
def tiny_model(**kw):
    """A tiny model with the code model's structure: head attention, push
    MLP, workspace, learned categories, copy readout (CPU reference)."""
    os.environ.setdefault("SEAM_POS_SEL", "ncap,gate,attn")
    from seam.config import SeamConfig
    from seam.model import SeamModel
    torch.manual_seed(0)
    cfg = SeamConfig(attn_heads=3, m_core=2048, m_head=1024, K=32,
                     K_core=16, L=4, T=48, d=64, vocab_size=300,
                     vocab_size_padded=320, embed_win=1, pool=8,
                     key_attn=2, nu=2, qk_k=16, qk_delta=4, pos_window=6,
                     pos_k=8, pos_out=8, out_kc=4, C_chunk=16,
                     kv_evict_every=16, kv_cap=16, mlp="gated_sparse",
                     sm_nh=256, sm_delta=4, sm_ncap=24, sm_d2=4,
                     mlp_delta=4, gate_track=8, unembed_d=64, dtype="fp32",
                     rewire=False, embed_metas=40, embed_meta_k=6,
                     meta_init="random", pos_sel="all", ws_rank=8,
                     sm_read_core_rows=True, mlp_out="push", push_c=6,
                     pool_split=True, backend="reference", **kw)
    model = SeamModel(cfg).eval()
    # untrained tables are near-trivial; perturb the learned scales so
    # every path carries signal
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            if p.dtype.is_floating_point:
                p.add_(0.3 * torch.randn(p.shape, generator=g) *
                       p.detach().abs().mean().clamp_min(0.05))
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def tiny_items(model, n, seed=0):
    rng = random.Random(seed)
    V = model.cfg.vocab_size
    out = []
    for _ in range(n):
        L = rng.randint(20, 40)
        ids = [rng.randrange(V) for _ in range(L)]
        out.append((ids, rng.randrange(V), rng.randrange(V)))
    return out


# ---------------------------------------------------------- forward helpers
def masked_logits(model, circ, X, fixed):
    circ.fixC, circ.fixA, circ.fixN = fixed
    circ.mode = "mask"
    circ._cur = circ.masks()
    with torch.no_grad():
        lg = model(X)["logits"].float()
    circ.mode = "plain"
    circ.fixC = circ.fixA = circ.fixN = None
    return lg


def plain_logits(model, circ, X):
    circ.mode = "plain"
    with torch.no_grad():
        return model(X)["logits"].float()


@contextlib.contextmanager
def rms_over(K0):
    """Every normalisation (and the readout's densify scale) divides by
    K0 instead of the row's width: a row widened by virtual slots is
    normalised as the K0-slot stream plus extra entries."""
    import seam.heads as H
    import seam.sparse as S
    import seam.workspace as W
    import seam.reference.gate as GB
    import seam.reference.unembed as U
    from seam.kernels import stream_ops as SO
    from seam.attention import _Densify

    def rms(idx, val, gain, eps=0.0):
        acc = torch.float64 if val.dtype == torch.float64 else torch.float32
        v = val.to(acc)
        ms = v.pow(2).sum(-1, keepdim=True) / K0
        g = gain.to(acc).index_select(0, idx.reshape(-1).long()) \
            .view(idx.shape)
        return (v * torch.rsqrt(ms.clamp_min(1e-24) + eps) * g
                ).to(val.dtype)

    def xhat(idx, val, gain, eps):
        return rms(idx, val.float(), gain, eps).float()

    def densify_unembed(idx, vhat, table):
        return _Densify.apply(idx, vhat, table, K0 ** -0.5)
    saved = [(H, "rms_normalize"), (S, "rms_normalize"),
             (S, "rms_normalize_ref"), (W, "xhat"), (GB, "rms_normalize"),
             (U, "rms_normalize"), (U, "densify_unembed"),
             (SO, "rms_top_usable")]
    old = [getattr(m, n) for m, n in saved]
    H.rms_normalize = S.rms_normalize = S.rms_normalize_ref = rms
    GB.rms_normalize = U.rms_normalize = rms
    W.xhat = xhat
    U.densify_unembed = densify_unembed
    SO.rms_top_usable = lambda *a, **k: False
    try:
        yield
    finally:
        for (m, n), o in zip(saved, old):
            setattr(m, n, o)


def widen_core(idx, val, Kc, F, c, dead):
    """The row with core feature F at value c at every position, in one
    extra core slot: where F is present its own slot takes c and the extra
    slot holds (dead, 0), an id absent from the whole batch (an absent
    entry; no id twice in a row); elsewhere the extra slot holds (F, c).
    Core ids kept ascending."""
    B, T, _ = idx.shape
    ci, cv = idx[..., :Kc], val[..., :Kc]
    has = (ci == F)
    cv = torch.where(has, torch.full_like(cv, float(c)), cv)
    ext = torch.where(has.any(-1, keepdim=True),
                      torch.full((B, T, 1), dead, dtype=ci.dtype,
                                 device=ci.device),
                      torch.full((B, T, 1), F, dtype=ci.dtype,
                                 device=ci.device))
    exv = torch.where(has.any(-1, keepdim=True), torch.zeros(
        B, T, 1, dtype=cv.dtype, device=cv.device), torch.full(
        (B, T, 1), float(c), dtype=cv.dtype, device=cv.device))
    ci = torch.cat([ci, ext], -1)
    cv = torch.cat([cv, exv], -1)
    ci, o = ci.long().sort(dim=-1, stable=True)
    cv = cv.gather(-1, o)
    return (torch.cat([ci.to(idx.dtype), idx[..., Kc:]], -1).contiguous(),
            torch.cat([cv, val[..., Kc:]], -1).contiguous())


def dead_id(idx, Kc, m_core):
    """A core id absent from every row of the batch."""
    used = torch.zeros(m_core, dtype=torch.bool, device=idx.device)
    used[idx[..., :Kc].reshape(-1).long()] = True
    return int((~used).nonzero()[0, 0])


def reference_logits(model, circ, X, virt):
    """Slow reference (module docstring, check 2): virt {layer: (F, c)},
    one core feature per layer (layer L = the readout)."""
    import seam.heads as H
    from seam.reference.unembed import unembed_logits
    cfg = model.cfg
    Kc, K0 = cfg.K_core, cfg.K
    ab0 = circ.ablate
    circ.ablate = "present"
    circ.mode = "mask"
    one = (torch.ones(circ.L + 1, circ.m, device=circ.dev),
           torch.ones(circ.L, circ.m, device=circ.dev),
           torch.ones(circ.L, circ.nh, device=circ.dev))
    circ._cur = one
    E = None

    def deposit(blk, io, vo, inew, site):
        # reference/block.py _evict_deposit, the unfused torch chain:
        # incumbents of `io` absent from `inew` deposit alpha x their value
        nonlocal E
        if not cfg.evict_dump:
            return
        from seam.attention import _Densify
        from seam.sparse import evicted_values_ref
        ev = evicted_values_ref(io, vo, inew) \
            * blk.evict_alpha[site].to(vo.dtype)
        d = _Densify.apply(io, ev, model.sign_table, K0 ** -0.5).float()
        E = d if E is None else E + d
    try:
        with torch.no_grad(), rms_over(K0):
            idx, val = model.embed(X)
            def keep(i_, v_, cand, sl):
                # ids that are no candidate are removed (mask 0), as in the
                # masked path with every candidate kept
                v2 = v_.clone()
                ii_ = i_[..., sl].long()
                v2[..., sl] = torch.where(cand[ii_], v_[..., sl],
                                          torch.zeros_like(v_[..., sl]))
                return v2
            for li, b in enumerate(model.blocks):
                cfg2, Kc2 = cfg, Kc
                val = keep(idx, val, circ.Ccand[li], slice(0, Kc))
                # the K-slot row the deposits see: the pruned feature is
                # removed from it (value 0), the virtual entry is not in it
                idx_o, val_o = idx, val
                if li in virt:
                    F, c = virt[li]
                    val_o = torch.where(idx == F, torch.zeros_like(val), val)
                    idx, val = widen_core(idx, val, Kc, F, c,
                                          dead_id(idx, Kc, cfg.m_core))
                    cfg2 = copy.copy(cfg)
                    cfg2.K, cfg2.K_core = cfg.K + 1, Kc + 1
                    Kc2 = Kc + 1
                idx2, val2, _ = H._circ_orig_ha(b, idx, val, model.phi_table,
                                                cfg2, 0)
                val2 = keep(idx2, val2, circ.Acand[li], slice(Kc2, None))
                # the post-attention row without the virtual slot (the core
                # slots pass through the attention)
                io1 = torch.cat([idx_o[..., :Kc], idx2[..., Kc2:]],
                                -1).contiguous()
                vo1 = torch.cat([val_o[..., :Kc], val2[..., Kc2:]],
                                -1).contiguous()
                deposit(b, idx_o, val_o, io1, 0)
                Kout = Kc + cfg.mlp_over
                B, T = idx.shape[:2]
                ic = torch.zeros(B, T, Kout, dtype=idx.dtype, device=idx.device)
                vc = torch.zeros(B, T, Kout, dtype=val.dtype, device=idx.device)
                ic, vc = circ.mlp(b, li, idx2, val2, ic, vc)
                if cfg.mlp_over:
                    key = vc.detach().float()
                    if "gate" not in cfg.pos_sel_sites:
                        key = key.abs()
                    keep = key.sort(dim=-1, descending=True,
                                    stable=True).indices[..., :Kc]
                    ic, vc = ic.gather(-1, keep), vc.gather(-1, keep)
                ic, o = ic.sort(-1)
                vc = vc.gather(-1, o)
                idx = torch.cat([ic.to(idx2.dtype), idx2[..., Kc2:]],
                                -1).contiguous()
                val = torch.cat([vc.to(val2.dtype), val2[..., Kc2:]], -1)
                deposit(b, io1, vo1, idx, 1)
            val = keep(idx, val, circ.Ccand[circ.L], slice(0, Kc))
            if circ.L in virt:
                F, c = virt[circ.L]
                idx, val = widen_core(idx, val, Kc, F, c,
                                      dead_id(idx, Kc, cfg.m_core))
            lg = unembed_logits(idx, val, model.final_gain, model.sign_table,
                                model.w_u, cfg.norm_eps, extra=E)
            if getattr(model, "copy_beta", None) is not None:
                if circ.L in virt:
                    # the copy readout reads the attention slots: the
                    # widened row's split point moves by one
                    cfg_k = cfg.K_core
                    cfg.K_core = Kc + 1
                    try:
                        lg = model._copy_readout(lg, idx, val)
                    finally:
                        cfg.K_core = cfg_k
                else:
                    lg = model._copy_readout(lg, idx, val)
    finally:
        circ.ablate = ab0
        circ.mode = "plain"
    return lg.float()


# ------------------------------------------------------------------ checks
def spread(lg, valid, X):
    """(mean over sequences of sum_t |lg_t - mean_t lg|_1 / T / vocab, the
    same for the per-current-token means)."""
    out, tok = [], []
    for b in range(lg.shape[0]):
        v = valid[b]
        x = lg[b][v]
        out.append(float((x - x.mean(0)).abs().mean()))
        t = X[b][v]
        u = t.unique()
        mt = torch.stack([x[t == k].mean(0) for k in u])
        tok.append(float((mt[torch.searchsorted(u, t)] - x.mean(0)).abs()
                         .mean()))
    return sum(out) / len(out), sum(tok) / len(tok)


def run_checks(model, circ, items, log=print):
    R = {}
    X, last, Rr, W, valid = CL.batch(items, mult=model.cfg.C_chunk,
                                     device=circ.dev)
    circ.valid = valid
    circ.Ccand.zero_(), circ.Acand.zero_()
    circ.mode = "collect"
    with torch.no_grad():
        model(X)
    circ.mode = "plain"
    lg0 = plain_logits(model, circ, X)
    one = (circ.Ccand.float(), circ.Acand.float(),
           torch.ones(circ.L, circ.nh, device=circ.dev))
    zero = tuple(torch.zeros_like(x) for x in one)
    vm = valid[..., None]

    def mx(a, b):
        return float(((a - b).abs() * vm).max())
    for mode in ("present", "const", "zero"):
        circ.ablate = mode
        R[f"ones_{mode}_maxabs"] = mx(masked_logits(model, circ, X, one), lg0)
    log(f"(1) masks 1 vs model, max |dlogit|: " + ", ".join(
        f"{m} {R[f'ones_{m}_maxabs']:.3g}" for m in ("present", "const",
                                                      "zero")))
    # (2) single pruned core features against the widened reference
    circ.ablate = "const"
    scale = float((lg0 * vm).abs().max())
    R["logit_scale_maxabs"] = scale
    cands = []
    for l in sorted({1, circ.L // 2, circ.L, 0}):
        ids = circ.Ccand[l].nonzero()[:, 0]
        mu = circ.muC[l][ids]
        if len(ids) == 0:
            continue
        # the candidate with the largest |mean| that is not a token's own
        # event (a feature the context decides), else the largest
        j = int(mu.abs().argmax())
        cands.append((l, int(ids[j]), float(mu[j])))
    # the reference with no virtual entry against the model and against
    # the masked path with every candidate kept: its rounding floor
    lg_r0 = reference_logits(model, circ, X, {})
    circ.ablate = "const"
    R["ref_novirt_vs_model_maxabs"] = mx(lg_r0, lg0)
    R["ref_novirt_vs_ones_const_maxabs"] = mx(
        lg_r0, masked_logits(model, circ, X, one))
    log(f"(2) reference with nothing pruned: vs model "
        f"{R['ref_novirt_vs_model_maxabs']:.3g}, vs const with every "
        f"candidate kept {R['ref_novirt_vs_ones_const_maxabs']:.3g} "
        f"(the floor for the lines below)")
    R["ref"] = []
    for l, F, c in cands:
        fC = one[0].clone()
        fC[l, F] = 0
        lg_c = masked_logits(model, circ, X, (fC, one[1], one[2]))
        lg_r = reference_logits(model, circ, X, {l: (F, c)})
        circ.ablate = "zero"
        lg_z = masked_logits(model, circ, X, (fC, one[1], one[2]))
        circ.ablate = "present"
        lg_p = masked_logits(model, circ, X, (fC, one[1], one[2]))
        circ.ablate = "const"
        e = {"layer": l, "id": F, "mu": c,
             "const_vs_ref_maxabs": mx(lg_c, lg_r),
             "const_vs_ref_last_maxabs": float(
                 (lg_c - lg_r)[torch.arange(len(last)), last].abs().max()),
             "const_vs_model_maxabs": mx(lg_c, lg0),
             "zero_vs_model_maxabs": mx(lg_z, lg0),
             "present_vs_model_maxabs": mx(lg_p, lg0),
             "share_pos_const_vs_ref_gt_1e-3": float(
                 ((((lg_c - lg_r).abs().amax(-1)) > 1e-3) & valid).sum()
                 / valid.sum())}
        R["ref"].append(e)
        log(f"(2) C[{l}] id {F} mu {c:.3g}: const vs reference max "
            f"{e['const_vs_ref_maxabs']:.3g} (last pos "
            f"{e['const_vs_ref_last_maxabs']:.3g}; positions > 1e-3: "
            f"{e['share_pos_const_vs_ref_gt_1e-3']:.3f}) | effect on the "
            f"logits: const {e['const_vs_model_maxabs']:.3g} zero "
            f"{e['zero_vs_model_maxabs']:.3g} present "
            f"{e['present_vs_model_maxabs']:.3g} (logit scale {scale:.3g})")
    # (2b) the truncation of V in the attention's selections and the
    # fold into the positional proposals, against every virtual entry
    # entering every selection: random masks (each candidate stream node
    # kept with p = 0.5, neurons kept)
    R["trunc"] = []
    for p_keep in (0.5, 0.9):
        gg = torch.Generator(device="cpu").manual_seed(11)
        fC = (torch.rand(one[0].shape, generator=gg) < p_keep).float() \
            .to(circ.dev) * one[0]
        fA = (torch.rand(one[1].shape, generator=gg) < p_keep).float() \
            .to(circ.dev) * one[1]
        lg_t = masked_logits(model, circ, X, (fC, fA, one[2]))
        os.environ["CIRC_VIRT_NOTRUNC"] = "1"
        try:
            lg_f = masked_logits(model, circ, X, (fC, fA, one[2]))
        finally:
            del os.environ["CIRC_VIRT_NOTRUNC"]
        e = {"p_keep": p_keep, "maxabs": mx(lg_t, lg_f),
             "last_maxabs": float((lg_t - lg_f)[torch.arange(len(last)),
                                                last].abs().max()),
             "share_pos_gt_1e-3": float(
                 ((((lg_t - lg_f).abs().amax(-1)) > 1e-3) & valid).sum()
                 / valid.sum()),
             "effect_vs_model_maxabs": mx(lg_t, lg0)}
        R["trunc"].append(e)
        log(f"(2b) random masks p={p_keep}: truncated V vs every V entry "
            f"selectable: max {e['maxabs']:.3g} (last pos "
            f"{e['last_maxabs']:.3g}; positions > 1e-3 "
            f"{e['share_pos_gt_1e-3']:.3f}); effect vs model "
            f"{e['effect_vs_model_maxabs']:.3g}")
    # (3) all masks 0
    s0 = spread(lg0, valid, X)
    R["spread_model"] = s0
    for mode in ("const", "zero", "present"):
        circ.ablate = mode
        lgz = masked_logits(model, circ, X, zero)
        s = spread(lgz, valid, X)
        R[f"spread_all0_{mode}"] = s
        log(f"(3) all masks 0, {mode}: logit spread over positions "
            f"{s[0]:.4g} (of which current-token means {s[1]:.4g}); "
            f"unmodified model {s0[0]:.4g} ({s0[1]:.4g})")
    circ.ablate = "const"
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--tiny-beta", type=float, default=0.0,
                    help="tiny model with a learned push beta at this init")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--means", default="")
    ap.add_argument("--task-file", default="")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--n-items", type=int, default=16)
    ap.add_argument("--out", default="")
    ap.add_argument("--fp32", action="store_true",
                    help="cast the checkpoint's bf16 weights to fp32 first: "
                    "a different (but nearby) model whose forward is free of "
                    "bf16 rounding, so check (2) reads at ~1e-4 instead of "
                    "against a rounding floor of ~1 logit")
    a = ap.parse_args()
    if a.tiny:
        model = tiny_model(**({"push_beta_init": a.tiny_beta,
                                "push_beta_learn": True}
                               if a.tiny_beta else {}))
        circ = CL.Circ(model, ablate="const")
        g = torch.Generator().manual_seed(5)
        XY = torch.randint(0, model.cfg.vocab_size, (24, model.cfg.T + 1),
                           generator=g)
        circ.calibrate(XY)
        res = {"tiny": run_checks(model, circ, tiny_items(model, 8))}
    else:
        from train.eval_ckpt import load
        from train import tokenizers as TK
        import circuit_run as CR
        model, ck = load(a.ckpt, trim=True)
        for p in model.parameters():
            p.requires_grad_(False)
        if a.fp32:
            model.float()
        circ = CL.Circ(model, ablate="const")
        circ.load_means(a.means)
        eot = TK.eot("tinypython_2k" if model.cfg.vocab_size == 2048
                     else "gpt2")
        res = {}
        for task in a.tasks.split(","):
            items = CR.task_file_items(a.task_file, task, eot)
            items = random.Random(0).sample(items, min(a.n_items, len(items)))
            print(f"[{task}] {len(items)} items", flush=True)
            res[task] = run_checks(model, circ, items,
                                   log=lambda s, t=task: print(f"[{t}] {s}",
                                                               flush=True))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
