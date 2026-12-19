"""Swapping one country's capital for another's by moving last-hop edges: the starting numbers and the sweep.

    python swap.py sweep --model <spec> --val val.bin --out swap_<model>.json [--countries a,b] [--queue <dir>]
    <spec> = seam:<ckpt_038146_slim.pt> | gpt2 | wsparse:<dir with final_model.pt and beeg_config.json>

THE EDIT. A last-hop edge (edges_common.py) runs from one node of a model (a SEAM feature, a GPT-2 token, neuron or
token-or-neuron through one attention head, a weight-sparse output channel or previous token) to one output score.
A SWAP of an edge into the old capital's first token a, towards the new capital's first token b, exchanges that
node's push on a with its push on b, wherever the node is active ("sw:" etypes of the model's Edges class). One swap
is one edit in every model.

STARTING NUMBERS (computed first in every sweep process, before any edit; "base" in the output): per country, the capital on its picking and unseen phrasings and its facts on their picking phrasings
(whole-answer multiple choice); a model KNOWS a capital / a fact if it is right on all three picking phrasings.

SWEEP, per known country c, its target capital = the capital of questions.swap_pairs()[c]:
  1. Candidates: for every known country d, the first-order score of every last-hop edge on d's capital picking
     phrasings, -sum over positions of (the edge's push) x dLoss/d(its output score), Loss = the first-token
     multiple-choice cross-entropy; the top --pool (2,000) per edge kind; union U over the known countries.
  2. Specificity: the same score on c's capital (a_c), on every other known country's capital and on each of c's
     known facts; an edge is kept if it ends at c's capital's first token, a_c > 0 and spec = a_c - max(the others)
     > 0; the top --screen (256) by spec.
  3. Screen, each candidate's swap alone (one first_token_p call, many cut sets): gain = the fall of the first-token
     loss of the NEW capital as the answer on c's picking phrasings (mean); minus the largest rise over the other
     known countries (first picking phrasing, own capital), over c's known facts (mean over each fact's picking
     phrasings) and over copying either capital (copying picking phrasings), each only where positive. Positive
     scores, best first.
  4. Text check: in ranked order, in groups of --guard-group (16), drop a swap whose cut alone raises the control
     text loss (questions.ctrl_windows) by more than --text-tol (0.01 nats per token), until max(K) are kept.
  5. The top K swaps together, K in --ks (plus every kept swap if fewer than max(K) passed), measured with
     whole-answer multiple choice (one score call) and text loss:
       new_new / old_new   the new / the old capital as the answer on c's 8 unseen phrasings
       new_nn / old_nn     the same on the 4 no-name phrasings
       tgt                 the target country's own capital, its 8 unseen phrasings
       oth                 the other 70 countries' capitals, first unseen phrasing each (reported as "others")
       copy_old / copy_new copying the old / the new capital, 4 unseen phrasings
       rev                 the reverse question, 3 phrasings
       attrs               each of c's facts, 4 unseen phrasings (with whether the model knows it)
       dval / text_c       the rise of the control text loss / of the loss on text about c
--queue lets several processes share the countries: each claims the next one by creating a file in that directory.
Output: the base, the known lists, and per country the screen table, the kept swaps (etype, key, a readable name)
and the measurements at every K, with the time of each stage.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from countries import EOT  # noqa: E402
from edges_common import ce_from_p  # noqa: E402
from models import load_model  # noqa: E402
from questions import (ATTRS, CAPITAL, NAMES, capital_items, copy_items, ctrl_windows, fact_items,  # noqa: E402
                       noname_items, reverse_items, swap_pairs, text_windows)

KS = "1,2,3,4,6,8,12,16,24,32,48,64,96,128"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def edges_for(m):
    """The model's Edges object."""
    if m.kind == "seam":
        from edges_seam import SeamEdges
        return SeamEdges(m)
    import edges_dense
    return edges_dense.WsparseEdges(m) if m.kind == "wsparse" else edges_dense.Gpt2Edges(m)


def all_questions():
    return dict(sel=capital_items("pick"), new=capital_items("unseen"), noname=noname_items(),
                fpick=fact_items("pick"), fnew=fact_items("unseen"), cpick=copy_items("pick"),
                cnew=copy_items("unseen"), rev=reverse_items(), pair=swap_pairs())


def _split(x, sizes):
    out, i = [], 0
    for s in sizes:
        out.append(x[i:i + s])
        i += s
    return out


def _reans(items, ans):
    """The same questions with another right answer."""
    return [dict(it, answer=ans) for it in items]


# ------------------------------------------------------------------ base
def base_stats(E, Q):
    """{country: dict(pn_sel, acc_sel, pn_new, acc_new, facts={fact: dict(pn_sel, acc_sel, known)})}."""
    blocks = []
    for c in NAMES:
        blocks += [(c, "sel", Q["sel"][c]), (c, "new", Q["new"][c])]
        blocks += [(c, ("fact", a), Q["fpick"][c][a]) for a in ATTRS if a in Q["fpick"].get(c, {})]
    pn, ok = E.score([it for _, _, b in blocks for it in b], [[]])
    sizes = [len(b) for _, _, b in blocks]
    base = {c: dict(facts={}) for c in NAMES}
    for (c, k, _), p, o in zip(blocks, _split(pn[0], sizes), _split(ok[0], sizes)):
        if isinstance(k, tuple):
            base[c]["facts"][k[1]] = dict(pn_sel=p.tolist(), acc_sel=o.astype(int).tolist(), known=bool(o.all()))
        else:
            base[c][f"pn_{k}"], base[c][f"acc_{k}"] = p.tolist(), o.astype(int).tolist()
    return base


def known_of(base):
    known = [c for c in NAMES if all(base[c]["acc_sel"])]
    kfacts = {c: [a for a in ATTRS if base[c]["facts"].get(a, {}).get("known")] for c in NAMES}
    return known, kfacts


# ------------------------------------------------------------------ selection
def keys_union(pools):
    U = {}
    for pool in pools:
        for et, (k, _) in pool.items():
            U.setdefault(et, []).append(k.long())
    return {et: torch.unique(torch.cat(v), dim=0) for et, v in U.items()}


def keyed(E, items, U):
    """{etype: scores [n] aligned with U[etype]}."""
    out = {}
    for et, (k, s) in E.attribute(items, keys=U).items():
        if et not in U:
            continue
        if not torch.equal(k.cpu().long(), U[et]):
            pos = {tuple(r): i for i, r in enumerate(k.tolist())}
            s = torch.tensor([float(s[pos[tuple(r)]]) if tuple(r) in pos else 0.0 for r in U[et].tolist()])
        out[et] = s.float().cpu()
    return out


def candidates(U, a_c, others, allow, n):
    """The top n edges by spec = a_c - max(others), with a_c > 0, spec > 0 and allow. -> [(spec, etype, key)]."""
    sc = []
    for et, keys in U.items():
        if et not in a_c:
            continue
        av = a_c[et]
        spec = av - torch.stack([o[et] for o in others if et in o]).max(0).values if others else av
        okm = (av > 0) & (spec > 0) & allow[et]
        if okm.any():
            idx = okm.nonzero()[:, 0]
            t = spec[idx].topk(min(n, len(idx)))
            sc += [(s, et, tuple(int(x) for x in U[et][j])) for s, j in zip(t.values.tolist(), idx[t.indices].tolist())]
    return sorted(sc, key=lambda x: -x[0])[:n]


def sweep_country(E, c, Q, known, kfacts, U, A_cap, ctrl, T, v0, a, ks):
    from countries import ENC
    tm, t0 = {}, time.time()
    d = Q["pair"][c]
    old, new = CAPITAL[c], CAPITAL[d]
    v_old, v_new = ENC.encode_ordinary(" " + old)[0], ENC.encode_ordinary(" " + new)[0]
    att = kfacts[c]
    others = [A_cap[o] for o in known if o != c] + [keyed(E, Q["fpick"][c][x], U) for x in att]
    allow = {et: E.target_token(et, keys) == v_old for et, keys in U.items()}
    cand = candidates(U, A_cap[c], others, allow, a.screen)
    tm["spec"] = time.time() - t0
    # ---- screen
    t0 = time.time()
    ns = 3
    rest = [Q["sel"][o][0] for o in known if o != c]
    fits = [it for x in att for it in Q["fpick"][c][x]]
    nc = len(Q["cpick"][old])
    scq = _reans(Q["sel"][c], new) + rest + fits + Q["cpick"][old] + Q["cpick"][new]
    cs = [[]] + [[("sw:" + et, k + (v_new,))] for _, et, k in cand]
    ce = ce_from_p(E.first_token_p(scq, cs))
    rise = lambda lo, hi: ce[:, lo:hi].mean(1) - ce[:1, lo:hi].mean(1)
    gain = -rise(0, ns)
    o = ns + len(rest)
    d_rest = (ce[:, ns:o] - ce[:1, ns:o]).max(1) if rest else np.zeros(len(cs))
    b = np.cumsum([o] + [len(Q["fpick"][c][x]) for x in att])
    d_fact = np.stack([rise(b[j], b[j + 1]) for j in range(len(att))], 1).max(1) if att else np.zeros(len(cs))
    q = b[-1]
    d_copy = np.maximum(rise(q, q + nc), rise(q + nc, q + 2 * nc))
    scr = []
    for i, (sp, et, k) in enumerate(cand, 1):
        scr.append(dict(e=("sw:" + et, k + (v_new,)), spec=sp, gain=float(gain[i]), d_rest=float(d_rest[i]),
                        d_fact=float(d_fact[i]), d_copy=float(d_copy[i]),
                        score=float(gain[i] - max(d_rest[i], 0.0) - max(d_fact[i], 0.0) - max(d_copy[i], 0.0))))
    tm["screen"] = time.time() - t0
    # ---- text check
    t0 = time.time()
    ranked, pos = [], sorted([x for x in scr if x["score"] > 0], key=lambda x: -x["score"])
    for g in range(0, len(pos), a.guard_group):
        if len(ranked) >= max(ks):
            break
        grp = pos[g:g + a.guard_group]
        dv = E.token_loss(ctrl[0], ctrl[1], [[x["e"]] for x in grp]) - v0
        for x, dd in zip(grp, dv):
            x["d_text"] = float(dd)
            if dd <= a.text_tol and len(ranked) < max(ks):
                ranked.append(x)
    tm["text_check"] = time.time() - t0
    # ---- K points
    t0 = time.time()
    kss = [0] + [k for k in ks if k <= len(ranked)]
    if len(ranked) < max(ks) and len(ranked) not in kss:
        kss.append(len(ranked))
    cuts = [[x["e"] for x in ranked[:k]] for k in kss]
    oth = [Q["new"][x][0] for x in NAMES if x != c]
    facts_here = [x for x in ATTRS if x in Q["fnew"].get(c, {})]
    blocks = [("old_new", Q["new"][c]), ("new_new", _reans(Q["new"][c], new)), ("old_nn", Q["noname"][c]),
              ("new_nn", _reans(Q["noname"][c], new)), ("tgt", Q["new"][d]), ("oth", oth),
              ("copy_old", Q["cnew"][old]), ("copy_new", Q["cnew"][new]), ("rev", Q["rev"][c])] + \
             [(("fact", x), Q["fnew"][c][x]) for x in facts_here]
    pn, ok = E.score([it for _, bl in blocks for it in bl], cuts)
    dval = E.token_loss(ctrl[0], ctrl[1], cuts) - v0
    tx = T[c]
    dtx = E.token_loss(tx[0], tx[1], cuts) if tx[0] else np.full(len(cuts), np.nan)
    tm["kpoints"] = time.time() - t0
    sizes = [len(bl) for _, bl in blocks]
    out = {}
    for si, k in enumerate(kss):
        P, O = _split(pn[si], sizes), _split(ok[si], sizes)
        r = {}
        for (name, _), pp, oo in zip(blocks, P, O):
            if isinstance(name, tuple):
                r.setdefault("facts", {})[name[1]] = dict(pn=pp.tolist(), acc=oo.astype(int).tolist(),
                                                          known=name[1] in kfacts[c])
            elif name == "oth":
                r["others"], r["others_pn"] = float(oo.mean()), float(pp.mean())
            else:
                r[f"pn_{name}"], r[f"acc_{name}"] = pp.tolist(), oo.astype(int).tolist()
        r.update(dval=float(dval[si]), text_c=float(dtx[si] - dtx[0]))
        out[k] = r
    rd = lambda v: round(v, 6) if isinstance(v, float) else v
    return dict(country=c, capital=old, target_country=d, target_capital=new, target_known=d in known,
                screened=len(scr), kept=len(ranked), facts_known=kfacts[c], n_text=len(tx[0]),
                screen=[dict(e=[x["e"][0], list(x["e"][1])], desc=E.describe(*x["e"]),
                             **{k: rd(v) for k, v in x.items() if k != "e"}) for x in scr],
                picked=[[x["e"][0], list(x["e"][1]), E.describe(*x["e"])] for x in ranked],
                cuts=out, time={k: round(v, 2) for k, v in tm.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sweep"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--countries", default="", help="sweep: comma list (default: every known country)")
    ap.add_argument("--queue", default="", help="dir: processes share the countries, each claims the next one")
    ap.add_argument("--pool", type=int, default=2000)
    ap.add_argument("--screen", type=int, default=256)
    ap.add_argument("--ks", default=KS)
    ap.add_argument("--text-tol", type=float, default=0.01)
    ap.add_argument("--guard-group", type=int, default=16)
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]
    t_all = time.time()
    m = load_model(a.model, a.val)
    E = edges_for(m)
    log(f"model loaded, {type(E).__name__} [{time.time() - t_all:.0f} s]")
    Q = all_questions()
    t0 = time.time()
    base = base_stats(E, Q)
    known, kfacts = known_of(base)
    log(f"base [{time.time() - t0:.0f} s]; known capitals {len(known)} of {len(NAMES)}; known facts "
        f"{sum(len(v) for v in kfacts.values())}")
    res = dict(model=a.model, countries=NAMES, known=known, known_facts=kfacts, base=base, args=vars(a))
    ctrl = ctrl_windows(a.val, EOT)
    T = text_windows(a.val, EOT)
    v0 = float(E.token_loss(ctrl[0], ctrl[1], [[]])[0])
    sweep = [c for c in known if not a.countries or c in a.countries.split(",")]
    t0 = time.time()
    U = keys_union([E.attribute(Q["sel"][d], pool=a.pool) for d in known])
    A_cap = {d: keyed(E, Q["sel"][d], U) for d in known}
    res.update(ctrl_base=v0, edges_class=type(E).__name__, results=[], time=dict(pool=round(time.time() - t0, 1)))
    log(f"candidates: {sum(len(k) for k in U.values())} edges over {len(U)} kinds [{time.time() - t0:.0f} s]")
    torch.cuda.empty_cache()
    for c in sweep:
        if a.queue:
            os.makedirs(a.queue, exist_ok=True)
            try:
                os.close(os.open(os.path.join(a.queue, c), os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
        t0 = time.time()
        rec = sweep_country(E, c, Q, known, kfacts, U, A_cap, ctrl, T, v0, a, ks)
        r0, rK = rec["cuts"][0], rec["cuts"][max(rec["cuts"])]
        mn = lambda r, k: float(np.mean(r[k]))
        log(f"{c:18s} -> {rec['target_capital']:12s} kept {rec['kept']}/{rec['screened']}; K={max(rec['cuts'])}: "
            f"new {mn(r0, 'acc_new_new'):.2f}->{mn(rK, 'acc_new_new'):.2f} old {mn(r0, 'acc_old_new'):.2f}->"
            f"{mn(rK, 'acc_old_new'):.2f} others {r0['others']:.3f}->{rK['others']:.3f} copy-old "
            f"{mn(r0, 'acc_copy_old'):.2f}->{mn(rK, 'acc_copy_old'):.2f} [{time.time() - t0:.0f} s]")
        res["results"].append(rec)
        json.dump(res, open(a.out, "w"))
    res["time"]["total"] = round(time.time() - t_all, 1)
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
