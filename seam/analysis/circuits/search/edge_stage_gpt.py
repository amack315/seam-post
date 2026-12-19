"""EDGE STAGE for the transformers' circuits (our weight-sparse model,
OpenAI's csp_yolo2): prune the weights between the kept nodes of a node
circuit that circuit_gpt.py found. The counterpart of edge_stage.py (SEAM),
so both kinds of model have their edges pruned by the same rule before
they are counted.

    PYTHONPATH=[<circuit_sparsity checkout>] python edge_stage_gpt.py \
        --model wsparse --ckpt DIR --tag wsparse --out OUT \
        --task-file fit.jsonl --task if_ternary_beeg --heldout heldout.jsonl \
        --orig-file tasks.jsonl --eot-prefix 1 [options as in run_task.sh]

OUT holds the node search's result <tag>_<task>.json (circuit_gpt.py, run
with --node-budget < 1 so the node circuit sits below the target and the
edge stage has loss allowance to spend) and its means file
(<tag>_means_gpt[_docs].pt). The node masks stay fixed (the search's best
circuit; a pruned node at its mean).

EDGES. The candidates are exactly what circuit_gpt.edges counts as a
circuit's "weight" edges: every NONZERO weight entry between two kept nodes,
  q / k / v   W_Q / W_K / W_V (c_attn rows): kept attn.act_in channel ->
              kept q / k / v channel of the same layer;
  v_out       W_O (attn c_proj): kept v channel j (head(j)'s attention-
              weighted v_j) -> kept attn.resid_delta channel;
  mlp_in      W_in (c_fc): kept mlp.act_in channel -> kept neuron;
  mlp_out     W_out (mlp c_proj): kept neuron -> kept mlp.resid_delta channel.
A REMOVED edge is that weight entry set to 0 (the model with the circuit's
weights only; the input still reaches its other kept outputs). Removing an
edge acts before the output's AbsTopK, as a changed weight would: the
selection then sees the changed value. Weights from a kept node to a
pruned one are not candidates (the pruned node sits at its mean whatever
they are), as in the count.

NOT MASKED: the residual identity links (a kept resid_delta channel o of
one sublayer -> kept act_in channel o of a later one, circuit_gpt's
"resid" count). They are no weights: the act_in node is the RMS-normed SUM
of every writer, so masking one link means splitting the residual per
writer before the norm (a path-level intervention, not a weight). They
stay as the node circuit has them and are reported unchanged ("resid").

THE SEARCH is edge_stage.py's, with the same prompts, split, pass mark and
options: PENALTY MODE (start M: H(tau) forward, d sigmoid backward, the
--group-p power mean of the kinds' losses plus k x (kept edges), ramped
over --anneal and gated on the power mean <= target, Adam, tau clamped to
[-1, 1]) or BUDGET MODE (starts S / A: --budget-rate r --opt sgd --sgd-lr
1 --rank {signed,abs}: identity backward, RMS-normalised and clipped score
updates, exactly the top-B edges kept, B x (1 - r) per step while the last
exact check passed, x (1 + r) otherwise); the SNAPSHOT (the smallest set
whose worst kind meets the target with the --snap-margin margin); the
CLEAN-UP (--polish-secs: adaptive blocks in rank order, every removal
checked exactly) with optional early stopping on the node search's 30%
split (--val-stop) and a start from an earlier result (--init-edges). A
weight-sparse transformer's edge is a plain weight entry, so there is no
gate-edge or selection special case.

OUTPUT <out>/<out-name>.json: candidate and kept edges per kind and layer,
the worst-kind training loss of the node circuit (all edges) and of the
edge circuit, and per set of prompts (the split's test items, the task's
original prompts, every held-out kind) the accuracy and mean loss of the
model, the node circuit and the edge circuit; the masks in <out-name>.pt.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))  # the tree root (seam/)
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import circuit_gpt as CG  # noqa: E402
import circuit_lib as CL  # noqa: E402

# SEAM_CIRC_GPT_PAD_REF=1: chunks in item order (see CG.logit_diff)
PAD_REF = os.environ.get("SEAM_CIRC_GPT_PAD_REF") == "1"


def len_chunks(items, bs):
    """Index chunks of bs over items, shortest prompts first (CG.logit_diff
    pads each chunk to its own longest prompt); item order under PAD_REF."""
    o = list(range(len(items)))
    if not PAD_REF:
        o.sort(key=lambda j: len(items[j][0]))
    return [o[c:c + bs] for c in range(0, len(o), bs)]


KINDS = ("q", "k", "v", "v_out", "mlp_in", "mlp_out")
# kind -> (linear map in GPTAdapter.lin, input location, output location,
#          row offset of the output inside the map in units of W)
MAPS = {"q": ("c_attn", "attn.act_in", "attn.q", 0),
        "k": ("c_attn", "attn.act_in", "attn.k", 1),
        "v": ("c_attn", "attn.act_in", "attn.v", 2),
        "v_out": ("attn_proj", "attn.v", "attn.resid_delta", 0),
        "mlp_in": ("c_fc", "mlp.act_in", "mlp.post_act", 0),
        "mlp_out": ("mlp_proj", "mlp.post_act", "mlp.resid_delta", 0)}


def log(*a):
    print(*a, flush=True)


class EdgeAdapter(CG.GPTAdapter):
    """GPTAdapter whose linear maps read self.Weff[(layer, map)] when set:
    the weight with the circuit's removed edges zeroed."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.Weff = {}

    def lin(self, li, name, mod, x):
        W = self.Weff.get((li, name))
        if W is None:
            return super().lin(li, name, mod, x)
        return F.linear(x, W, mod.bias)


def module_of(blk, name):
    return {"c_attn": blk.attn.c_attn, "attn_proj": blk.attn.c_proj,
            "c_fc": blk.mlp.c_fc, "mlp_proj": blk.mlp.c_proj}[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["wsparse", "csp"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-file", required=True,
                    help="the fitting prompts (the node search's)")
    ap.add_argument("--task", required=True, help="base task name")
    ap.add_argument("--heldout", default="")
    ap.add_argument("--orig-file", default="",
                    help="the task's original prompts (scored as 'task "
                    "prompts')")
    ap.add_argument("--eot-prefix", type=int, default=1)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--k", type=float, default=1e-3)
    ap.add_argument("--anneal", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--tau0", type=float, default=1.0)
    ap.add_argument("--group-p", type=float, default=4.0)
    ap.add_argument("--group-k", type=int, default=16)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--snap-every", type=int, default=10)
    ap.add_argument("--snap-margin", type=float, default=0.02)
    ap.add_argument("--out-name", default="",
                    help="default <tag>_<task>_edges")
    ap.add_argument("--opt", default="adam", choices=["adam", "sgd"],
                    help="sgd: plain gradient descent on the scores (lr "
                    "--sgd-lr; budget mode); adam: penalty mode")
    ap.add_argument("--sgd-lr", type=float, default=20.0)
    ap.add_argument("--budget-rate", type=float, default=0.0,
                    help="> 0: BUDGET MODE instead of the size penalty "
                    "(edge_stage.py's): keep exactly the top-B edges by "
                    "score; B shrinks by this fraction per step while the "
                    "last exact check (full fitting set, worst kind <= "
                    "target x (1 - snap margin), every --snap-every steps) "
                    "passed and grows by it otherwise; the score "
                    "accumulates the RMS-normalised, +-10-clipped "
                    "-dL/dmask (identity straight-through backward; use "
                    "--opt sgd --sgd-lr 1). No penalty, gate or clamp "
                    "(0: penalty mode)")
    ap.add_argument("--rank", default="signed", choices=["signed", "abs"],
                    help="edge order for the clean-up and the budget mode: "
                    "signed = first-order loss increase -dL/dm; abs = "
                    "|dL/dm| (small = uninvolved)")
    ap.add_argument("--polish-secs", type=float, default=0.0,
                    help="greedy CLEAN-UP after the snapshot (edge_stage.py's "
                    "edge_polish): remove kept edges in rank order in "
                    "adaptive blocks, each removal checked exactly on every "
                    "fitting prompt against the target; at most this many "
                    "seconds (0: off)")
    ap.add_argument("--val-stop", type=int, default=0,
                    help="1: EARLY STOPPING of the clean-up on the node "
                    "search's 30%% split (never used for training or "
                    "acceptance; edge_stage.py's): after each accepted "
                    "removal the split is scored, and the result is the "
                    "last circuit on the path whose split accuracy (mean "
                    "over kinds) is >= the start's minus --val-acc-drop")
    ap.add_argument("--val-acc-drop", type=float, default=0.02)
    ap.add_argument("--val-acc-ref", type=float, default=-1.0,
                    help=">= 0: --val-stop measures the drop from this "
                    "accuracy instead of the start's")
    ap.add_argument("--init-edges", default="",
                    help="an earlier run's <out-name>.pt on the SAME node "
                    "circuit: start from its masks (with --steps 0 "
                    "--polish-secs S: more clean-up for a finished result)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device
    t0 = time.time()
    model, _ = CG.load_model(a.model, a.ckpt, dev)
    ad = EdgeAdapter(model, a.model, "auto")
    eot = 2047 if ad.V == 2048 else 50256
    fit_task = a.task
    sp = os.path.join(a.out, f"{a.tag}_{fit_task}.json")
    R = json.load(open(sp))
    target = float(R["target"])
    best = [x for x in R["runs"] if "circuit" in x
            and x["n"] == R["best"]["n"]][0]
    mp = os.path.join(
        a.out, f"{a.tag}_means_gpt{'_docs' if R['cal'] == 'docs' else ''}.pt")
    mu = torch.load(mp)["mu"].to(dev)
    assert mu.numel() == ad.N
    slc = {name: (o, n) for name, _, _, o, n in ad.loc_slices()}
    keep = torch.zeros(ad.N, device=dev)
    for name, idxs in best["circuit"].items():
        if name in slc and idxs:
            keep[slc[name][0] + torch.tensor(idxs, device=dev)] = 1
    assert int(keep.sum()) == best["n"]
    node_hook = ad.mask_hook(keep, mu)

    # ---- the node search's fitting items, filter and split
    items = CG.task_items(a.task_file, fit_task, eot, ad.T,
                          bool(a.eot_prefix))
    sets = {}
    if a.orig_file:
        sets["task prompts"] = CG.task_items(a.orig_file, a.task, eot, ad.T,
                                             bool(a.eot_prefix))
    if a.heldout:
        for it in CG.task_items(a.heldout, a.task, eot, ad.T,
                                bool(a.eot_prefix)):
            sets.setdefault(it[5], []).append(it)
    Tp = max(len(it[0]) for v in [items] + list(sets.values()) for it in v)

    def ld(its, hook, bs=None):
        return CG.logit_diff(ad, its, Tp, hook, bs or a.bs)
    with torch.no_grad():
        d_all = ld(items, None)
    # drop the node search's NUMBER of prompts, the lowest margins: a
    # borderline margin can change sign between GPUs / runs, which with a
    # plain d > 0 rule would reshuffle the whole 70/30 split
    k_ = R.get("n_dropped_model_wrong")
    if k_ is None:
        ok_ = (d_all > 0).tolist()
    else:
        drop_ = set(torch.argsort(d_all.float())[:int(k_)].tolist())
        ok_ = [j not in drop_ for j in range(len(items))]
        if int((d_all <= 0).sum()) != int(k_):
            print(f"[{a.model}/{a.task}] model-wrong drop: "
                  f"{int((d_all <= 0).sum())} here vs {k_} in the node "
                  f"search; dropping the {k_} lowest margins")
    items = [x for x, o in zip(items, ok_) if o]
    tr, te = CG.split(items)
    assert len(tr) == R["n_train"], (len(tr), R["n_train"])
    g_tr = [it[5] for it in tr]
    names = sorted(set(g_tr))
    gid = torch.tensor([names.index(g) for g in g_tr], device=dev)
    G = len(names)
    by_g = {}
    for j, g in enumerate(g_tr):
        by_g.setdefault(g, []).append(j)

    def glosses(d, gi):
        lo = F.softplus(-d.float())
        s_ = torch.zeros(G, device=d.device).index_add(0, gi, lo)
        c_ = torch.zeros(G, device=d.device).index_add(0, gi,
                                                       torch.ones_like(lo))
        return s_ / c_.clamp_min(1)

    # ---- candidate edges: nonzero weights between kept nodes
    kinds = [k_ for k_ in a.kinds.split(",") if k_]
    K = lambda li, loc: keep[slc[f"{li}.{loc}"][0]:sum(slc[f"{li}.{loc}"])] \
        .nonzero()[:, 0]
    cand = {}      # (li, kind) -> (rows, cols, w) in the map's weight
    for li, blk in enumerate(model.transformer.h):
        for kd in kinds:
            mname, lin, lout, roff = MAPS[kd]
            Wt = module_of(blk, mname).weight
            ci, ro = K(li, lin), K(li, lout)
            if not len(ci) or not len(ro):
                continue
            ro = ro + roff * ad.W
            sub = Wt[ro][:, ci]
            r_, c_ = (sub != 0).nonzero(as_tuple=True)
            if len(r_):
                cand[(li, kd)] = (ro[r_], ci[c_], Wt[ro[r_], ci[c_]].clone())
    E0, _ = CG.edges(ad, keep.bool())
    n_cand = {kd: sum(len(v[0]) for (li, k_), v in cand.items() if k_ == kd)
              for kd in kinds}
    for kd in kinds:      # the candidates are what circuit_gpt counts
        assert n_cand[kd] == E0[kd], (kd, n_cand[kd], E0[kd])
    n_act = sum(n_cand.values())
    log(f"[{a.tag}/{a.task}] node circuit {best['n']} nodes, weight edges "
        f"{E0['weight']} (candidates {n_act}: {n_cand}), resid {E0['resid']}"
        f" | target {target:.3f} node target {R.get('node_target')}")
    tau = {key: torch.full((len(v[0]),), a.tau0, device=dev,
                           requires_grad=True) for key, v in cand.items()}
    keys = sorted(cand)
    params = [tau[k_] for k_ in keys]

    budget = a.budget_rate > 0

    def ste_id(t_):
        """H(tau) forward, identity backward: the gradient is dL/dmask."""
        return (t_ > 0).to(t_.dtype) + (t_ - t_.detach())

    def set_masks(hard=False, ident=False):
        """Weff per (layer, map) from the current scores; returns the
        number of kept edges (differentiable when not hard). The backward
        is d sigmoid (circuit_lib.ste) in penalty mode, the identity in
        budget mode or with ident (the clean-up's ranking)."""
        upd, cnt = {}, torch.zeros((), device=dev)
        for key in keys:
            li, kd = key
            r_, c_, w_ = cand[key]
            m_ = ((tau[key] > 0).float() if hard else
                  ste_id(tau[key]) if (budget or ident) else
                  CL.ste(tau[key]))
            cnt = cnt + m_.sum()
            upd.setdefault((li, MAPS[kd][0]), []).append((r_, c_, w_ * m_))
        ad.Weff = {}
        for (li, mname), lst in upd.items():
            Wt = module_of(model.transformer.h[li], mname).weight
            r_ = torch.cat([x[0] for x in lst])
            c_ = torch.cat([x[1] for x in lst])
            v_ = torch.cat([x[2] for x in lst])
            ad.Weff[(li, mname)] = Wt.index_put((r_, c_), v_)
        return cnt

    def clear():
        ad.Weff = {}

    def kept_counts():
        with torch.no_grad():
            per = {kd: [0] * ad.L for kd in kinds}
            for (li, kd) in keys:
                per[kd][li] = int((tau[(li, kd)] > 0).sum())
        return per

    def crit_all():
        """Worst kind's mean loss on every fitting item, hard masks."""
        with torch.no_grad():
            set_masks(hard=True)
            d = ld(tr, node_hook)
            clear()
        return float(glosses(d, gid).max())

    with torch.no_grad():
        clear()
        d_node = ld(tr, node_hook)
        set_masks(hard=True)
        d_all = ld(tr, node_hook)
        clear()
    c_node = float(glosses(d_node, gid).max())
    chk = float((d_all - d_node).abs().max())
    log(f"[{a.tag}/{a.task}] node circuit worst kind {c_node:.4f}; all "
        f"edges kept max|dd| {chk:.2e} ({time.time()-t0:.0f}s)")
    g_te = [it[5] for it in te]
    names_te = sorted(set(g_te))
    gid_te = torch.tensor([names_te.index(g) for g in g_te], device=dev)

    def val_crit():
        """(worst kind's loss, mean-over-kinds accuracy) on the 30% split
        at the hard masks"""
        with torch.no_grad():
            set_masks(hard=True)
            d = ld(te, node_hook)
            clear()
            Gt = len(names_te)
            acc_g = torch.zeros(Gt, device=dev).index_add(
                0, gid_te, (d > 0).float())
            cnt_g = torch.zeros(Gt, device=dev).index_add(
                0, gid_te, torch.ones_like(d.float()))
            lo_g = torch.zeros(Gt, device=dev).index_add(
                0, gid_te, F.softplus(-d.float()))
        ok = cnt_g > 0
        return (float((lo_g / cnt_g.clamp_min(1))[ok].max()),
                float((acc_g / cnt_g.clamp_min(1))[ok].mean()))

    def edge_polish(secs):
        """CLEAN-UP (edge_stage.py's edge_polish, adaptive schedule): rank
        the kept edges by the first-order loss increase of removing each,
        -dL/dm at the current hard masks (identity backward; the power-mean-
        weighted loss over every fitting prompt), or |dL/dm| with --rank
        abs; try removing the lowest-ranked block (start 5% of the kept
        edges, x2 after a success, /2 after a failure); a removal stands
        only if the worst kind over every fitting prompt stays <= target;
        a single edge that fails is protected for good; the ranking is
        recomputed only after a success. Stops when nothing can go or
        after `secs` seconds."""
        t0_ = time.time()
        removed, checks, rounds = 0, 0, 0
        protected, blk = set(), None
        nkept = lambda: sum(int((p_ > 0).sum()) for p_ in params)
        vbest, vtrace, va0 = None, [], None   # --val-stop
        if a.val_stop:
            v_, va0 = val_crit()
            if a.val_acc_ref >= 0:
                va0 = a.val_acc_ref
            log(f"[{a.tag}/{a.task} edges] clean-up start: {nkept()} edges,"
                f" split worst {v_:.3f} acc {va0:.3f}")
            vbest = (nkept(), [p_.detach().clone() for p_ in params])
            vtrace.append((nkept(), v_, va0))
        while time.time() - t0_ < secs:
            rounds += 1
            for p_ in params:
                p_.grad = None
            with torch.no_grad():
                set_masks(hard=True)
                Lg_ = glosses(ld(tr, node_hook), gid)
                pr_ = a.group_p
                P_ = Lg_.clamp_min(1e-12).pow(pr_).mean().pow(1 / pr_)
                wg_ = Lg_.clamp_min(1e-12).pow(pr_ - 1) / (G * P_.pow(pr_ - 1))
                cg_ = torch.zeros(G, device=dev).index_add(
                    0, gid, torch.ones(len(tr), device=dev))
                wi_ = wg_[gid] / cg_[gid]
            for ix in len_chunks(tr, a.bs):
                set_masks(hard=False, ident=True)
                dc = ld([tr[j] for j in ix], node_hook)
                (F.softplus(-dc) * wi_[ix]).sum().backward()
            clear()
            ent = []                 # (est. increase, param idx, entry idx)
            with torch.no_grad():
                for pi, p_ in enumerate(params):
                    kept_ = (p_ > 0).nonzero()[:, 0]
                    if not len(kept_):
                        continue
                    g_ = (p_.grad[kept_] if p_.grad is not None
                          else torch.zeros(len(kept_), device=dev))
                    g_ = torch.nan_to_num(g_, nan=0.0)
                    inc = g_.abs() if a.rank == "abs" else -g_
                    ent += [(float(v), pi, int(j)) for v, j in
                            zip(inc.tolist(), kept_.tolist())
                            if (pi, int(j)) not in protected]
            for p_ in params:
                p_.grad = None
            ent.sort()
            n_ = len(ent)
            if not n_:
                break
            if blk is None:
                blk = max(1, int(0.05 * n_))
            done, pos = False, 0
            while time.time() - t0_ < secs and pos < n_:
                b_ = min(blk, n_ - pos)
                sel = ent[pos:pos + b_]
                with torch.no_grad():
                    old = [(params[pi][j].item(), pi, j) for _, pi, j in sel]
                    for _, pi, j in sel:
                        params[pi][j] = -1.0
                c_ = crit_all()
                checks += 1
                if c_ <= target:
                    removed += b_
                    blk = min(n_, 2 * blk)
                    done = True
                    if a.val_stop:
                        v_, vac = val_crit()
                        vtrace.append((nkept(), v_, vac))
                        if vac >= va0 - a.val_acc_drop:
                            vbest = (nkept(), [p_.detach().clone()
                                               for p_ in params])
                    break
                with torch.no_grad():
                    for v, pi, j in old:
                        params[pi][j] = v
                if blk == 1:
                    protected.add((ent[pos][1], ent[pos][2]))
                    pos += 1
                else:
                    blk = max(1, blk // 2)
            if not done:
                break
        vinfo = None
        if a.val_stop:
            with torch.no_grad():
                for p_, v in zip(params, vbest[1]):
                    p_.copy_(v)
            log(f"[{a.tag}/{a.task} edges] early stop on the split: "
                f"{nkept()} edges (the path went to {vtrace[-1][0]})")
            vinfo = {"trace": vtrace, "kept": nkept(), "ref_acc": va0}
        c_ = crit_all()
        log(f"[{a.tag}/{a.task} edges] clean-up removed {removed} edges in "
            f"{rounds} rounds, {checks} checks, {time.time()-t0_:.0f}s; "
            f"worst kind {c_:.3f}")
        return {"removed": removed, "rounds": rounds, "checks": checks,
                "val_stop": vinfo, "secs": time.time() - t0_, "worst": c_}

    opt = (torch.optim.Adam(params, lr=a.lr) if a.opt == "adam" else
           torch.optim.SGD(params, lr=a.sgd_lr))
    snap = None
    if a.init_edges:
        # CONTINUE from an earlier result on the same node circuit: its
        # scores (only the sign matters to the hard masks)
        I_ = torch.load(a.init_edges, map_location=dev)
        assert list(I_["keys"]) == keys, "init edges of another circuit"
        with torch.no_grad():
            for k_ in keys:
                assert torch.equal(I_["cand"][k_][0].to(dev), cand[k_][0])
                tau[k_].copy_(I_["tau"][k_].to(dev))
        nk0 = sum(int((p_ > 0).sum()) for p_ in params)
        ci_ = crit_all()
        log(f"[{a.tag}/{a.task}] init from {a.init_edges}: {nk0} edges, "
            f"worst kind {ci_:.3f}")
        if ci_ <= target:
            snap = (nk0, [p.detach().clone() for p in params], -1)
    elif c_node <= target * (1 - a.snap_margin):
        snap = (n_act, [p.detach().clone() for p in params], -1)
    hist, traj = [], []
    B_cur = float(n_act)
    bud_ok, cs_last = True, None
    t1 = time.time()
    for s in range(a.steps):
        if budget and s % a.snap_every == 0:
            # EXACT CHECK (edge_stage.py): the full fitting set's worst kind
            # at the current hard masks decides shrink / grow until the
            # next check; the same number feeds the snapshot
            nk = sum(int((p_ > 0).sum()) for p_ in params)
            cs_last = crit_all()
            bud_ok = cs_last <= target * (1 - a.snap_margin)
            if bud_ok and (snap is None or nk < snap[0]):
                snap = (nk, [p.detach().clone() for p in params], s)
        rs = random.Random(20_000 + s)
        bj = [j for g_ in names for j in
              rs.sample(by_g[g_], min(a.group_k, len(by_g[g_])))]
        if not PAD_REF:
            bj.sort(key=lambda j: len(tr[j][0]))   # CG.logit_diff
        b = [tr[j] for j in bj]
        bg = torch.tensor([names.index(g_tr[j]) for j in bj], device=dev)
        with torch.no_grad():
            set_masks(hard=True)
            d0 = ld(b, node_hook)
            Lg = glosses(d0, bg)
            pr = a.group_p
            P = Lg.clamp_min(1e-12).pow(pr).mean().pow(1 / pr)
            wg = Lg.clamp_min(1e-12).pow(pr - 1) / (G * P.pow(pr - 1))
            cnt_g = torch.zeros(G, device=dev).index_add(
                0, bg, torch.ones(len(bj), device=dev))
            wi = wg[bg] / cnt_g[bg]
        kk = a.k * min(1.0, s / max(1, a.anneal * a.steps)) \
            if a.anneal > 0 else a.k
        if float(P) > target or budget:
            kk = 0.0           # GATE (budget mode: no penalty)
        opt.zero_grad()
        for c0 in range(0, len(b), a.bs):
            set_masks(hard=False)
            dc = ld(b[c0:c0 + a.bs], node_hook)
            (F.softplus(-dc) * wi[c0:c0 + a.bs]).sum().backward()
        if kk > 0:
            cnt = set_masks(hard=False)
            (kk * cnt).backward()
        clear()
        for p_ in params:
            if p_.grad is not None:
                p_.grad[~torch.isfinite(p_.grad)] = 0.0
        if budget:
            # SCALE-FREE SCORE UPDATE (edge_stage.py): gradients / their RMS
            # over all edges, clipped at +-10; --rank abs: the score
            # accumulates |dL/dm| (gradient replaced by -|g|)
            with torch.no_grad():
                gs = [p_.grad for p_ in params if p_.grad is not None]
                if a.rank == "abs":
                    for g_ in gs:
                        g_.copy_(-g_.abs())
                if gs:
                    rms = torch.cat([g_.reshape(-1) for g_ in gs]).pow(2) \
                        .mean().sqrt().clamp_min(1e-30)
                    for g_ in gs:
                        g_.div_(rms).clamp_(-10.0, 10.0)
        opt.step()
        with torch.no_grad():
            if budget:
                if bud_ok:
                    B_cur *= 1 - a.budget_rate
                else:
                    B_cur = min(float(n_act), B_cur * (1 + a.budget_rate))
                allv = torch.cat([p_.reshape(-1) for p_ in params])
                Bk = max(1, int(B_cur))
                srt = allv.sort(descending=True).values
                # exactly the top Bk scores > 0 (Bk >= all: every edge kept)
                thr = (0.5 * (srt[Bk - 1] + srt[Bk]) if Bk < allv.numel()
                       else srt[-1] - 1e-3)
                for p_ in params:
                    p_.sub_(thr)
            else:
                for p_ in params:
                    p_.clamp_(-1.0, 1.0)
        last = s == a.steps - 1
        if not budget and (s % a.snap_every == 0 or last):
            nk = sum(int((p_ > 0).sum()) for p_ in params)
            if snap is None or nk < snap[0]:
                cs = crit_all()
                if cs <= target * (1 - a.snap_margin):
                    snap = (nk, [p.detach().clone() for p in params], s)
        if budget and last:
            nk = sum(int((p_ > 0).sum()) for p_ in params)
            if snap is None or nk < snap[0]:
                cs = crit_all()
                if cs <= target * (1 - a.snap_margin):
                    snap = (nk, [p.detach().clone() for p in params], s)
        if s % a.snap_every == 0 or last:
            nk = sum(int((p_ > 0).sum()) for p_ in params)
            traj.append({"step": s, "P": float(P),
                         "worst_batch": float(Lg.max()), "pen": kk,
                         "kept": nk, "B": int(B_cur) if budget else None,
                         "worst_full": cs_last if budget else None,
                         "snap": None if snap is None else snap[0]})
        if s % 50 == 0 or last:
            nk = sum(int((p_ > 0).sum()) for p_ in params)
            hist.append((s, float(P), nk))
            log(f"[{a.tag}/{a.task} edges] step {s} power mean {float(P):.3f}"
                f" worst {float(Lg.max()):.3f} kept {nk} snap "
                f"{None if snap is None else snap[0]}"
                + (f" B {int(B_cur)} full {cs_last:.3f}" if budget else "")
                + f" ({time.time()-t1:.0f}s)")
    with torch.no_grad():
        for i, p_ in enumerate(params):
            p_.copy_(snap[1][i] if snap is not None
                     else torch.ones_like(p_))
    snap_n = None if snap is None else snap[0]
    pol = edge_polish(a.polish_secs) if a.polish_secs > 0 else None
    per = kept_counts()
    kept = {kd: sum(per[kd]) for kd in kinds}
    kept["weight"] = sum(kept[kd] for kd in kinds)
    c_fin = crit_all()

    def st(d):
        return {"n": len(d), "acc": round(float((d > 0).float().mean()), 4),
                "loss": round(float(F.softplus(-d).mean()), 4)}
    res = {"task": a.task, "model_kind": a.model, "tag": a.tag,
           "search": sp, "target": target,
           "node_target": R.get("node_target"), "nodes": best["n"],
           "node_size": best["size"], "edges_node_circuit": E0,
           "candidates": n_cand, "kept": kept, "kept_per_layer": per,
           "resid": E0["resid"],
           "edges_total": kept["weight"] + E0["resid"],
           "train_worst_kind_node": c_node, "train_worst_kind": c_fin,
           "snap_step": None if snap is None else snap[2], "hist": hist,
           "traj": traj, "snap_n": snap_n, "polish": pol,
           "secs": time.time() - t0, "args": vars(a)}
    out = {}
    with torch.no_grad():
        for g, its in [("test split", te)] + list(sets.items()):
            clear()
            dm = ld(its, None)
            dn = ld(its, node_hook)
            set_masks(hard=True)
            de = ld(its, node_hook)
            clear()
            out[g] = {"model": st(dm), "node_circuit": st(dn),
                      "edge_circuit": st(de)}
            log(f"{a.tag:8s} {a.task:22s} {g:22s} model "
                f"{out[g]['model']['acc']:.2f} | nodes "
                f"{out[g]['node_circuit']['acc']:.2f} | edges "
                f"{out[g]['edge_circuit']['acc']:.2f}")
    res["sets"] = out
    on = a.out_name or f"{a.tag}_{a.task}_edges"
    json.dump(res, open(os.path.join(a.out, on + ".json"), "w"), indent=1)
    torch.save({"keys": keys,
                "cand": {k_: tuple(x.cpu() for x in cand[k_]) for k_ in keys},
                "tau": {k_: tau[k_].detach().cpu() for k_ in keys}},
               os.path.join(a.out, on + ".pt"))
    log(f"[{a.tag}/{a.task} edges] kept {kept['weight']} of {n_act} weight "
        f"edges ({kept}); worst kind {c_fin:.3f} (target {target:.3f}, "
        f"node circuit {c_node:.3f}) {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
