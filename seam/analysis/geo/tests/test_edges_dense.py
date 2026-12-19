"""Tests and timings of edges_dense.py (last-hop edges and swaps of GPT-2 small and the weight-sparse baseline). On a
GPU, from seam/analysis/geo:

    python tests/test_edges_dense.py gpt2 <val.bin>
    python tests/test_edges_dense.py wsparse <val.bin> <wsparse dir>

Plain asserts; every number is printed. A script, not a pytest module (pytest collects nothing here). Checked:
  0. our forward == the model's own forward (GPT-2: HF logits; weight-sparse: WSGPT).
  1. cuts and swaps against references written independently here: GPT-2, the logits of a cut / swap of a tl, nl and
     hd edge == the base logits with the frozen-norm, frozen-pattern contribution subtracted / exchanged, every
     quantity recomputed by a hand-written forward; nl cut-all of a neuron == removing its frozen direct term from
     every logit. Weight-sparse: a cut == zeroing the stored entry, a swap == exchanging the two stored entries.
  2. many cut sets in one call (cuts and swaps of every etype mixed) == each alone, on first_token_p, score and
     token_loss.
  3. closed-form attribution scores vs the measured CE change of each single cut (correlation, sign agreement);
     pool scores == keys scores.
  4. timings at the driver's sizes; score() == models.score.

MEASURED (one H200). GPT-2: forward vs HF 1.2e-4 (logits ~140); every cut / swap of a tl, nl, hd edge
changes the logits exactly as the hand-written reference does (agreement to the logits' fp32 resolution, < 8e-6;
effects up to 0.63); nl cut-all of a neuron over 271 logits 7.6e-6; 11 mixed cut sets in one call vs alone: p 3.6e-7,
score 2.7e-7, token loss 4.5e-8. Closed-form vs measured CE change, 50 edges each: correlation tl 0.996, nl 0.81, hd
0.97, sign agreement 1.00; pool == keys to 1e-6. Weight-sparse: forward == WSGPT exactly; cut == zeroing the stored
entry to 1.2e-6, swap == exchanging the stored entries to 1.2e-6; mixed cut sets vs alone 1.3e-8; correlation lm_head
0.986, bigram 0.995, sign agreement 1.00. Times (GPT-2 / weight-sparse): attribute pool on 3 prompts 0.03 / 0.01 s,
keys on 26 groups x 3 prompts 0.02 / 0.06 s; first_token_p 256 cut sets x 28 prompts 0.01 / 0.03 s; token_loss 16 x 4
x 1,024 tokens 0.07 / 0.23 s; score 15 cut sets x 100 prompts x 71 candidates 0.40 / 2.2 s (models.score, one cut
set: 0.72 / 8.9 s), equal to models.score to 1e-5.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from countries import ENC, val_windows  # noqa: E402
from edges_common import ce_from_p  # noqa: E402
from edges_dense import DEV, Gpt2Edges, WsparseEdges, _center  # noqa: E402
from models import load_model  # noqa: E402
from questions import NAMES, capital_items  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)
SEL, NEW = capital_items("pick"), capital_items("unseen")
PAR, TOK = ENC.encode_ordinary(" Paris")[0], ENC.encode_ordinary(" Tokyo")[0]


def tm(fn, rep=1):
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(rep):
        r = fn()
    torch.cuda.synchronize()
    return (time.time() - t) / rep, r


def log(*a):
    print(*a, flush=True)


def items_of(cs, which=SEL):
    return [it for c in cs for it in which[c]]


def ce(E, items, cutsets):
    return ce_from_p(E.first_token_p(items, cutsets)).mean(1)


def last_logits(E, x, last, cutsets):
    """[S, B, V] full logits at the last positions under every cut set."""
    out = []
    E._eval(x, E._plan(cutsets), torch.arange(x.shape[0], device=DEV), last, None, lambda s0, L: out.append(L))
    return torch.cat(out)


def check_batched(E, items, cutsets, seqs):
    pb = E.first_token_p(items, cutsets)
    pa = np.stack([E.first_token_p(items, [cs])[0] for cs in cutsets])
    sb, _ = E.score(items[:4], cutsets)
    sa = np.stack([E.score(items[:4], [cs])[0][0] for cs in cutsets])
    masks = [[1] * len(s) for s in seqs]
    tb = E.token_loss(seqs, masks, cutsets)
    ta = np.array([E.token_loss(seqs, masks, [cs])[0] for cs in cutsets])
    e0 = cutsets.index([])
    d = (np.abs(pa - pb).max(), np.abs(sa - sb).max(), np.abs(ta - tb).max())
    log(f"2. {len(cutsets)} cut sets (cuts and swaps of every etype) in one call vs each alone: first_token_p max|dp| "
        f"{d[0]:.1e}, score max|dpn| {d[1]:.1e}, token_loss max|d| {d[2]:.1e}; largest effect: p "
        f"{np.abs(pb - pb[e0]).max():.3f}, token loss {np.abs(tb - tb[e0]).max():.2e}")
    assert max(d) < 1e-5


def check_attr(E, items, n_meas=50):
    t, out = tm(lambda: E.attribute(items))
    log(f"3. attribute (pool 2000) on {len(items)} prompts: {t:.2f} s; sizes " +
        ", ".join(f"{et} {len(out[et][0])}" for et in out))
    back = E.attribute(items, keys={et: out[et][0] for et in out})
    base = ce(E, items, [[]])[0]
    for et in out:
        K, S = out[et]
        rel = ((back[et][1] - S).abs().max() / S.abs().max().clamp(min=1e-12)).item() if len(S) else 0.0
        sel = list(range(min(len(K), n_meas // 2)))
        rest = np.arange(len(sel), len(K))
        if len(rest):
            sel += sorted(np.random.choice(rest, min(len(rest), n_meas - len(sel)), replace=False).tolist())
        d = ce(E, items, [[(et, tuple(K[i].tolist()))] for i in sel]) - base
        s = S[sel].numpy()
        big = np.abs(d) > 1e-4
        r = float(np.corrcoef(s, d)[0, 1])
        sg = float(np.mean(np.sign(s[big]) == np.sign(d[big]))) if big.any() else float("nan")
        log(f"   {et:8s} pool vs keys max rel diff {rel:.1e}; n {len(sel)} corr(score, measured dCE) {r:+.3f}, sign "
            f"agreement {sg:.2f} (the {int(big.sum())} with |dCE| > 1e-4); score [{s.min():+.1e}, {s.max():+.1e}], "
            f"dCE [{d.min():+.1e}, {d.max():+.1e}]")
        assert rel < 1e-3
    return out


def timings(E, m, items, val, pool):
    T = {}
    groups = [SEL[c] for c in NAMES[:26]]
    pools = [E.attribute(g) for g in groups[:4]]
    U = {et: torch.unique(torch.cat([p[et][0] for p in pools]), dim=0) for et in pools[0]}
    T["attribute (pool) on 3 prompts"], _ = tm(lambda: E.attribute(items[:3]))
    T[f"attribute (keys, |U| = {sum(len(v) for v in U.values())}) on 26 groups x 3 prompts, one call"], _ = \
        tm(lambda: E.attribute_groups(groups, keys=U))
    edges = [(et, tuple(k.tolist())) for et in pool for k in pool[et][0][:128]][:256]
    items28 = [it for c in NAMES[:10] for it in SEL[c]][:28]
    T["first_token_p: 256 single-edge cut sets x 28 prompts"], _ = tm(
        lambda: E.first_token_p(items28, [[e] for e in edges]))
    ctrl = [[50256] + w[:1023].tolist() for w in val_windows(val, 4, 1023)]
    T["token_loss: 16 cut sets x 4 x 1,024 tokens"], _ = tm(
        lambda: E.token_loss(ctrl, [[1] * len(s) for s in ctrl], [[e] for e in edges[:16]]))
    items100 = [it for c in NAMES[:13] for it in NEW[c]][:100]
    nested = [edges[:k] for k in (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)]
    T["score: 15 nested cut sets (up to 128 edges) x 100 prompts x 71 candidates"], (pn, ok) = tm(
        lambda: E.score(items100, nested))
    t_ref, (pr, okr) = tm(lambda: m.score(items100))
    T["models.score: one cut set (no cut) x 100 prompts x 71 candidates"] = t_ref
    for k, v in T.items():
        log(f"   TIME {k}: {v:.2f} s")
    d = float(np.abs(pn[0] - pr).max())
    log(f"   score (no cut) vs models.score: max|d pn| {d:.1e}, same choice {np.mean(ok[0] == okr):.3f}")
    assert d < 1e-3 and np.mean(ok[0] == okr) == 1.0


# ---------------------------------------------------------------------------------------------- GPT-2
def gpt2_ref(E, x):
    """A hand-written GPT-2 forward: every layer's a [B,T,3072], A [B,H,T,T], ln_1 scale [B,T]; ln_f output and scale."""
    B, T = x.shape
    eps = E.eps
    ln = lambda h, g, b: ((h - h.mean(-1, keepdim=True)) / (h.var(-1, unbiased=False, keepdim=True) + eps).sqrt() * g
                          + b, (h.var(-1, unbiased=False) + eps).sqrt())
    h = E.wte[x] + E.wpe[:T]
    R = dict(a=[], A=[], sig1=[])
    for b in E.blocks:
        z1, s1 = ln(h, b.ln_1.weight, b.ln_1.bias)
        q, k, v = ((z1 @ b.attn.c_attn.weight + b.attn.c_attn.bias).view(B, T, 3, 12, 64).permute(2, 0, 3, 1, 4))
        A = ((q @ k.transpose(-1, -2)) / 8.0).masked_fill(~torch.ones(T, T, dtype=torch.bool, device=DEV).tril(),
                                                           -float("inf")).softmax(-1)
        h = h + (A @ v).transpose(1, 2).reshape(B, T, 768) @ b.attn.c_proj.weight + b.attn.c_proj.bias
        z2, _ = ln(h, b.ln_2.weight, b.ln_2.bias)
        a = torch.nn.functional.gelu(z2 @ b.mlp.c_fc.weight + b.mlp.c_fc.bias, approximate="tanh")
        h = h + a @ b.mlp.c_proj.weight + b.mlp.c_proj.bias
        R["a"].append(a), R["A"].append(A), R["sig1"].append(s1)
    R["zf"], R["sigf"] = ln(h, E.gf, E.bf)
    return R


def run_gpt2(val):
    log("== GPT-2 small")
    m = load_model("gpt2", val)
    E = Gpt2Edges(m)
    items = items_of(["France", "Germany", "Japan"])
    x = E._batch([E._enc(it["prompt"]) for it in items])
    last = torch.tensor([len(E._enc(it["prompt"])) - 1 for it in items], device=DEV)
    B = len(items)
    ar = torch.arange(B, device=DEV)
    with torch.no_grad():
        mine = last_logits(E, x, last, [[]])[0]
        hf = m.model(input_ids=x).logits[ar, last]
        d0 = (mine - hf).abs().max().item()
        log(f"0. our forward vs HF logits: max|d| {d0:.1e} (logits ~{hf.abs().max().item():.0f})")
        assert d0 < 1e-3
        # 1. cut / swap vs the hand-written reference
        R = gpt2_ref(E, x)
        sigf = R["sigf"][ar, last]
        base = R["zf"][ar, last] @ E.wte.T
        cF = lambda v: (_center(E.gf * E.wte[v], -1) / sigf[:, None])                 # [B, 768] per row
        l = 10
        n = int(R["a"][l][ar, last].abs().mean(0).argmax())
        t = int(x[0, last[0]])
        ls, lh = 6, 9
        ns = int(R["a"][ls].abs().mean((0, 1)).argmax())

        def c_hd(h_, v):
            hs = slice(h_ * 64, (h_ + 1) * 64)
            zv = ((_center(E.Wp[ls][ns], 0) * E.g1[lh]) @ E.WV[lh][:, hs]) @ E.WO[lh][hs]
            Y = (R["A"][lh][:, h_][ar, last] * R["a"][ls][:, :, ns] / R["sig1"][lh]).sum(-1)
            return Y * (cF(v) @ zv)
        h = max(range(12), key=lambda h_: c_hd(h_, PAR).abs().max().item())
        contrib = {"tl": lambda v: (x[ar, last] == t).float() * (cF(v) @ E.wte[t]),
                   "nl": lambda v: R["a"][l][ar, last, n] * (cF(v) @ E.Wp[l][n]),
                   "hd": lambda v: c_hd(h, v)}
        key = {"tl": (t, PAR), "nl": (l, n, PAR), "hd": (1, ls, ns, lh, h, PAR)}
        for et in ("tl", "nl", "hd"):
            co, cn = contrib[et](PAR), contrib[et](TOK)
            ref_cut, ref_sw = base.clone(), base.clone()
            ref_cut[:, PAR] -= co
            ref_sw[:, PAR] += cn - co
            ref_sw[:, TOK] += co - cn
            got = last_logits(E, x, last, [[(et, key[et])], [("sw:" + et, key[et] + (TOK,))]])
            # the edit itself: our change of the logits vs the reference's (the two base forwards differ by ~1e-4)
            dc = ((got[0] - mine) - (ref_cut - base)).abs().max().item()
            ds = ((got[1] - mine) - (ref_sw - base)).abs().max().item()
            log(f"1. {E.describe(et, key[et])}: cut, change of the logits vs reference max|d| {dc:.1e}; swap with ' Tokyo' vs "
                f"reference {ds:.1e}; effect on the Paris / Tokyo logits {co.abs().max().item():.3f} / "
                f"{(co - cn).abs().max().item():.3f}")
            assert dc < 1e-5 and ds < 1e-5
        vids = torch.unique(torch.cat([E._cand_cols(items)[0], torch.randint(0, 50257, (200,), device=DEV)])).tolist()
        got = last_logits(E, x, last, [[("nl", (l, n, v)) for v in vids]])[0]
        ref = base.clone()
        ref[:, vids] -= R["a"][l][ar, last, n][:, None] * (E.Wp[l][n] @ _center(E.gf * E.wte[vids], -1).T)[None] \
            / sigf[:, None]
        d = ((got - mine) - (ref - base)).abs().max().item()
        log(f"1. nl cut-all of L{l} neuron {n} over {len(vids)} logits vs reference: max|d| {d:.1e}")
        assert d < 1e-5
    pool = check_attr_and_batch(E, items, val)
    log("4. timings")
    timings(E, m, items, val, pool)


def check_attr_and_batch(E, items, val):
    pool = E.attribute(items)
    cs = [[]]
    for et in pool:
        k0, k1 = tuple(pool[et][0][0].tolist()), tuple(pool[et][0][1].tolist())
        cs += [[(et, k0)], [("sw:" + et, k0 + (TOK,))], [(et, k1), ("sw:" + et, k0 + (PAR + 1,))]]
    cs.append([e for c in cs for e in c])
    seqs = [[50256] + w[:255].tolist() for w in val_windows(val, 2, 255)]
    check_batched(E, items, cs, seqs)
    return check_attr(E, items)


# ---------------------------------------------------------------------------------------------- weight-sparse
def run_wsparse(val, path):
    log("== weight-sparse")
    m = load_model("wsparse:" + path, val)
    E = WsparseEdges(m)
    items = items_of(["France", "Germany", "Japan"])
    x = E._batch([E._enc(it["prompt"]) for it in items])
    last = torch.tensor([len(E._enc(it["prompt"])) - 1 for it in items], device=DEV)
    ar = torch.arange(len(items), device=DEV)
    Wl, Tb = E.net.lm_head.weight, E.net.bigram_table
    with torch.no_grad():
        mine = last_logits(E, x, last, [[]])[0]
        ref = E.net(x)[ar, last]
        d0 = (mine - ref).abs().max().item()
        log(f"0. our forward vs WSGPT: max|d| {d0:.1e} (logits ~{ref.abs().max().item():.0f})")
        assert d0 < 1e-4
        j = int(Wl[PAR].abs().argmax())
        r = int(E.net.bigram_row[x[0, last[0]]])
        for et, P, f1, f2 in (("lm_head", Wl, PAR * E.d + j, TOK * E.d + j),
                              ("bigram", Tb, r * E.V + PAR, r * E.V + TOK)):
            key = (E.P_LM if et == "lm_head" else E.P_BG, f1)
            got = last_logits(E, x, last, [[(et, key)], [("sw:" + et, key + (TOK,))]])
            v = P.data.view(-1)
            a_, b_ = v[f1].clone(), v[f2].clone()
            v[f1] = 0
            rc = E.net(x)[ar, last]
            v[f1], v[f2] = b_, a_
            rs = E.net(x)[ar, last]
            v[f1], v[f2] = a_, b_
            dc, ds = (got[0] - rc).abs().max().item(), (got[1] - rs).abs().max().item()
            log(f"1. {E.describe(et, key)}: cut vs zeroing the stored entry max|d logit| {dc:.1e}; swap with ' Tokyo' "
                f"vs exchanging the stored entries {ds:.1e}; effect {(rs - ref)[:, [PAR, TOK]].abs().max().item():.3f}")
            assert dc < 1e-4 and ds < 1e-4
    pool = check_attr_and_batch(E, items, val)
    log("4. timings")
    timings(E, m, items, val, pool)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    if sys.argv[1] == "gpt2":
        run_gpt2(sys.argv[2])
    else:
        run_wsparse(sys.argv[2], sys.argv[3])
    log("ALL OK")
