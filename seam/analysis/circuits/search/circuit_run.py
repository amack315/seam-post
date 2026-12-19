"""NODE SEARCH for SEAM circuits: the smallest set of nodes (stream
features per layer, MLP neurons) that still does a binary next-token task
on every kind of prompt. circuit_lib.py defines the nodes and the masked
model; edge_stage.py then prunes the edges between the kept nodes.

    python circuit_run.py --ckpt CKPT --tag codefinal --task-file fit.jsonl \
        --tasks if_ternary_beeg --out DIR [options as in ../pipeline/run_task.sh]

Inputs. --task-file: jsonl of {task, ids, right, wrong, group} items (the
fitting prompts; group = the kind of prompt); an end-of-text token is
prepended unless the prompt starts with one. <out>/<tag>_means.pt: the
calibration means (calib_seam.py; computed here from --train if missing).

Per task:
  1. The full model's logit differences d = logit(right) - logit(wrong);
     prompts it gets wrong are dropped; the rest are split 70 / 30 (seeded)
     into fitting ("train") and split ("test") prompts.
  2. Candidates: the (layer, id) stream features present at some position
     of the task's prompts in the unmodified model; every neuron.
  3. Sanity checks at masks 1 (the masked model equals the model; the
     workspace treatments of circuit_lib) and at masks 0.
  4. Pass mark: the worst kind's mean loss <= target = max(--target, the
     full model's worst kind + 0.05). The node search works to the node
     target full + --node-budget x (target - full); the edge stage gets the
     rest of the allowance.
  5. Mask training (per k in --ks): a score tau per node, mask H(tau)
     forward and d sigmoid(tau) backward; each step samples --group-k
     fitting prompts of every kind, minimises the order---group-p power
     mean of the kinds' mean losses plus k x (kept nodes), the penalty
     ramped in over the first --anneal share of the steps and switched off
     at a step whose power mean is above the node target (the GATE); Adam,
     scores clamped to [-1, 1]. Every --snap-every steps the current kept
     set is scored on every fitting prompt, and the smallest set passing
     with a --snap-margin relative margin is the SNAPSHOT.
  6. From the snapshot: the top-n nodes by score (n = the snapshot's size
     when it passes, else a bisection), then the exact clean-up
     (circuit_opt.polish, --polish-secs), and once more for the task's best
     circuit when that pass hit its time cap (--final-polish-secs).
Every removal is decided by an exact forward with fixed 0 / 1 masks;
pruned stream features are removed ("zero") with every normalisation held
at the full model's value on the same prompt (frozen_norm.py).

Output: <out>/<tag>_<task>.json (full-model and circuit losses /
accuracies, sizes per node type and layer, edges among the kept nodes, the
kept nodes with labels) and <tag>_<task>_fixed.pt (the chosen circuit's
masks, the final and node targets) for edge_stage.py.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", ".."))  # the tree root (seam/)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import circuit_lib as CL  # noqa: E402
import circuit_opt as CO  # noqa: E402


def log(*a):
    print(*a, flush=True)


def run_masked(model, circ, items, fixed, bs=64):
    circ.fixC, circ.fixA, circ.fixN = fixed
    circ.mode = "mask"
    circ._cur = circ.masks()
    with torch.no_grad():
        d = CL.logit_diff(model, circ, items, bs)
    circ.mode = "plain"
    circ.fixC = circ.fixA = circ.fixN = None
    return d


def summarize(d):
    """Task loss / accuracy of logit differences d."""
    out = {"d_mean": float(d.mean())}
    out["loss"] = float(CL.task_loss(d))
    out["acc"] = float((d > 0).float().mean())
    return out


def node_list(circ):
    """Candidate nodes as (type, layer, id) index arrays + their taus."""
    out = []
    for name, cand, tau in (("C", circ.Ccand, circ.tauC),
                            ("A", circ.Acand, circ.tauA)):
        l, i = cand.nonzero(as_tuple=True)
        out.append((name, l, i, tau[l, i].detach()))
    L, nh = circ.tauN.shape
    l = torch.arange(L, device="cuda").repeat_interleave(nh)
    i = torch.arange(nh, device="cuda").repeat(L)
    out.append(("N", l, i, circ.tauN.detach().reshape(-1)))
    return out


def fixed_from(circ, nodes, keep_flags, invert=False):
    """Float masks from a flat keep vector over node_list order. Non-
    candidate stream ids: 0 (ablated); with invert, the kept set is the
    complement (circuit nodes ablated, the rest of the candidates and all
    non-candidates kept)."""
    L, nh, m = circ.L, circ.nh, circ.m
    fC = torch.zeros(L + 1, m, device="cuda")
    fA = torch.zeros(L, m, device="cuda")
    fN = torch.zeros(L, nh, device="cuda")
    if invert:
        fC.fill_(1), fA.fill_(1)
    o = 0
    for (name, l, i, _), f in zip(nodes, (fC, fA, fN)):
        k = keep_flags[o:o + len(l)].float()
        f[l, i] = (1 - k) if invert else k
        o += len(l)
    return fC, fA, fN


def edges(model, circ, fC, fA, fN):
    """Edges between kept nodes (nonzero table weights)."""
    cfg = model.cfg
    L, Kc = circ.L, circ.Kc
    mc, mh = cfg.m_core, cfg.m_head
    E = {"gate": 0, "a1": 0, "a2": 0, "attn": 0, "readout": 0}
    per_layer = []
    for li, b in enumerate(model.blocks):
        I = torch.cat([(fC[li] > 0).nonzero()[:, 0], (fA[li] > 0).nonzero()[:, 0]])
        O = (fC[li + 1] > 0).nonzero()[:, 0]
        Nk = fN[li] > 0
        Oset = torch.zeros(circ.m, dtype=torch.bool, device="cuda")
        Oset[O] = True
        e = {}
        if len(I):
            adj, ga = b.adj[I].long(), b.gadj[I]
            e["gate"] = int((Oset[adj] & (ga != 0)).sum())
            a1, g1 = b.a1s[I].long(), b.g1s[I]
            e["a1"] = int((Nk[a1] & (g1 != 0)).sum())
        else:
            e["gate"] = e["a1"] = 0
        if circ.push:
            # push table: kept neuron n -> kept output j (push_w != 0)
            pb = b.push_b[Nk.nonzero()[:, 0]].long()
            pw = b.push_w[Nk.nonzero()[:, 0]]
            e["a2"] = int((Oset[pb] & (pw != 0)).sum())
        elif len(O):
            a2, g2 = b.a2s[O].long(), b.g2s[O]
            e["a2"] = int((Nk[a2] & (g2 != 0)).sum())
        else:
            e["a2"] = 0
        # attention: kept (i, h) in A[l] <- kept core i in C[l] (its source
        # as a positional copy or a retrieved value) and <- kept (i, h) in
        # A[l-1] (carried). Query / key edges are not counted.
        Ak = (fA[li] > 0).nonzero()[:, 0]
        core = (Ak - mc) % mh
        na = int((fC[li][core] > 0).sum())
        if li > 0:
            na += int((fA[li - 1][Ak] > 0).sum())
        e["attn"] = na
        for k_ in E:
            E[k_] += e.get(k_, 0)
        per_layer.append(e)
    E["readout"] = 2 * int((fC[L] > 0).sum() + (fA[L - 1] > 0).sum())
    E["total"] = sum(E.values())
    return E, per_layer


def task_file_items(path, task, eot, groups=None):
    """[(ids, right, wrong)] of one task from a --task-file jsonl. groups: a
    list that gets each item's "group" field ("all" where absent)."""
    out = []
    for line in open(path):
        r = json.loads(line)
        if r["task"] != task:
            continue
        ids = r["ids"] if r["ids"][:1] == [eot] else [eot] + r["ids"]
        out.append((ids, r["right"], r["wrong"]))
        if groups is not None:
            groups.append(r.get("group", "all"))
    if not out:
        raise SystemExit(f"task {task!r} not in {path}")
    return out


def describe(model, ck, circ, fC, fA, fN, hubs, max_items=80):
    """Kept nodes with readable labels."""
    from train import tokenizers as TK
    enc = TK.get("tinypython_2k" if model.cfg.vocab_size == 2048
                 else "gpt2")
    cfg = model.cfg
    mc, mh = cfg.m_core, cfg.m_head
    tok_of = model.tok_of_core.cpu() if hasattr(model, "tok_of_core") else None
    meta = set(ck["model"].get("meta_ids", torch.tensor([])).tolist()) \
        if "meta_ids" in ck["model"] else set()

    def core_name(i):
        if tok_of is not None and i < len(tok_of) and int(tok_of[i]) >= 0:
            return f"tok{enc.decode([int(tok_of[i])])!r}"
        if i in meta:
            return f"cat{i}"
        return f"free{i}"
    out = []
    for li in range(circ.L + 1):
        for i in (fC[li] > 0).nonzero()[:, 0].tolist():
            out.append({"type": "C", "layer": li, "id": i, "name": core_name(i),
                        "mean": float(circ.muC[li, i])})
        if li < circ.L:
            for i in (fA[li] > 0).nonzero()[:, 0].tolist():
                c, h = (i - mc) % mh, (i - mc) // mh
                out.append({"type": "A", "layer": li, "id": i, "head": h,
                            "name": f"{core_name(c)}@h{h}",
                            "mean": float(circ.muA[li, i])})
            for n in (fN[li] > 0).nonzero()[:, 0].tolist():
                out.append({"type": "N", "layer": li, "id": n,
                            "hub": bool(hubs[li][n]),
                            "mean": float(circ.muN[li, n])})
    return out[:max_items * 10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--task-file", required=True,
                    help="jsonl of {task, ids, right, wrong, group} items "
                         "(the fitting prompts)")
    ap.add_argument("--tasks", default="all",
                    help="comma list of task names in --task-file, or all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="",
                    help="uint16 token file for the calibration means, used "
                         "only when <out>/<tag>_means.pt is missing")
    ap.add_argument("--n-cal", type=int, default=200)
    ap.add_argument("--ks", default="1e-3",
                    help="size penalty per kept node (comma list: one run "
                         "each, the best kept)")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--tau0", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=32,
                    help="prompts per forward chunk")
    ap.add_argument("--target", type=float, default=0.15)
    ap.add_argument("--node-budget", type=float, default=0.75,
                    help="share of the loss allowance (target minus the "
                    "model's own worst kind) the node search may use; the "
                    "rest is left to the edge stage. _fixed.pt keeps the "
                    "final target ('target') and the node one "
                    "('node_target')")
    ap.add_argument("--anneal", type=float, default=0.5,
                    help="ramp k linearly from 0 over this share of steps")
    ap.add_argument("--polish-secs", type=float, default=90.0,
                    help="time limit of each run's exact clean-up")
    ap.add_argument("--final-polish-secs", type=float, default=900.0,
                    help="time limit of the second clean-up, run on the "
                         "task's best circuit when its first pass hit "
                         "--polish-secs (0: none)")
    ap.add_argument("--group-p", type=float, default=4.0,
                    help="training loss and gate: the power mean "
                    "(mean_g L_g^p)^(1/p) of the kinds' losses")
    ap.add_argument("--group-k", type=int, default=16,
                    help="prompts per kind per step")
    ap.add_argument("--snap-every", type=int, default=10,
                    help="every n steps the current kept set is scored on "
                    "every fitting prompt (the snapshot)")
    ap.add_argument("--snap-margin", type=float, default=0.02,
                    help="a snapshot must meet the node target with this "
                    "relative margin")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    from train.eval_ckpt import load
    model, ck = load(a.ckpt, trim=True)
    for p in model.parameters():
        p.requires_grad_(False)
    circ = CL.Circ(model, ws_mode="a", ablate="zero")
    circ.freeze_norm = True
    from train import tokenizers as TK
    tok_name = "tinypython_2k" if model.cfg.vocab_size == 2048 else "gpt2"
    eot = TK.eot(tok_name)
    if a.tasks == "all":
        a.tasks = ",".join(sorted({json.loads(x)["task"]
                                   for x in open(a.task_file)}))
    log(f"[{a.tag}] loaded {time.time()-t0:.0f}s step {ck['step']}")
    mp = os.path.join(a.out, f"{a.tag}_means.pt")
    if os.path.exists(mp):
        circ.load_means(mp)
    else:
        if not a.train:
            raise SystemExit(f"{mp} missing: give --train (or run "
                             "calib_seam.py)")
        XY = CL.token_set(a.train, a.n_cal, T=model.cfg.T,
                          random_offsets=True, seed=777)
        t1 = time.time()
        circ.calibrate(XY)
        circ.save_means(mp)
        log(f"[{a.tag}] calibration {circ.npos} pos {time.time()-t1:.0f}s "
            f"site match {circ.match[0]}/{circ.match[1]}")
    k1 = max(1, int(circ.nh * 0.01))
    hubs = torch.zeros(circ.L, circ.nh, dtype=torch.bool, device="cuda")
    for li in range(circ.L):
        hubs[li, circ.nmass[li].topk(k1).indices] = True

    for task in a.tasks.split(","):
        grp = []
        items = task_file_items(a.task_file, task, eot, grp)
        # the prompts the full model gets wrong are dropped
        circ.mode = "plain"
        with torch.no_grad():
            d_all = CL.logit_diff(model, circ, items)
        ok = (d_all > 0).tolist()
        n_dropped = len(items) - sum(ok)
        items = [x for x, o in zip(items, ok) if o]
        grp = [g for g, o in zip(grp, ok) if o]
        rng = random.Random(2)
        idx = list(range(len(items)))
        rng.shuffle(idx)
        ntr = int(0.7 * len(items))
        tr = [items[i] for i in idx[:ntr]]
        te = [items[i] for i in idx[ntr:]]
        g_tr = [grp[i] for i in idx[:ntr]]
        gnames = sorted(set(g_tr))
        gid_tr = torch.tensor([gnames.index(g) for g in g_tr], device="cuda")
        n_g = torch.bincount(gid_tr, minlength=len(gnames)).double()
        # per train item weight 1 / (kinds x its kind's size): the kinds'
        # average loss as a weighted sum over items
        w_tr = (1.0 / (len(gnames) * n_g[gid_tr])).float()

        def group_losses(d, gid):
            lo = torch.nn.functional.softplus(-d.float())
            G = int(gid.max()) + 1
            s_ = torch.zeros(G, device=d.device).index_add(0, gid, lo)
            c_ = torch.zeros(G, device=d.device).index_add(
                0, gid, torch.ones_like(lo))
            return s_[c_ > 0] / c_[c_ > 0]

        def crit(d_tr):
            """The pass-mark statistic of train logit differences: the
            worst kind's mean loss."""
            return float(group_losses(d_tr, gid_tr).max())
        by_g = {}
        for j, g in enumerate(g_tr):
            by_g.setdefault(g, []).append(j)
        R = {"tag": a.tag, "step": ck["step"], "task": task,
             "ablate": circ.ablate, "n_dropped_model_wrong": n_dropped,
             "groups_train": {g: g_tr.count(g) for g in gnames},
             "n_train": len(tr), "n_test": len(te), "args": vars(a)}
        circ.mode = "plain"
        with torch.no_grad():
            dtr = CL.logit_diff(model, circ, tr)
            dte = CL.logit_diff(model, circ, te)
        R["full_train"], R["full_test"] = summarize(dtr), summarize(dte)
        log(f"[{a.tag}/{task}] full: train loss {R['full_train']['loss']:.3f} "
            f"acc {R['full_train']['acc']:.3f} | test loss "
            f"{R['full_test']['loss']:.3f} acc {R['full_test']['acc']:.3f}")
        # candidates
        circ.Ccand.zero_(), circ.Acand.zero_()
        circ.mode = "collect"
        with torch.no_grad():
            CL.logit_diff(model, circ, items)
        circ.mode = "plain"
        R["n_cand"] = {"C": int(circ.Ccand.sum()), "A": int(circ.Acand.sum()),
                       "N": circ.L * circ.nh}
        # sanity: masks all 1 -> unchanged; all 0 -> everything ablated
        one = (circ.Ccand.float(), circ.Acand.float(),
               torch.ones(circ.L, circ.nh, device="cuda"))
        circ.match = [0, 0]
        d1 = run_masked(model, circ, tr, one)
        R["sanity_ones_maxabs"] = float((d1 - dtr).abs().max())
        R["sanity_site_match"] = circ.match[0] / max(1, circ.match[1])
        R["sanity_ones_train"] = summarize(d1)
        if circ.has_ws:
            # the other workspace treatments at masks = 1: "c" must equal
            # "a" (clean q = masked q); "b" is the full model with the
            # workspace's dense computation removed
            ws0 = circ.ws_mode
            for w in ("a", "b", "c"):
                circ.ws_mode = w
                dw_tr = run_masked(model, circ, tr, one)
                dw_te = run_masked(model, circ, te, one)
                R[f"full_ws{w}_train"] = summarize(dw_tr)
                R[f"full_ws{w}_test"] = summarize(dw_te)
                R[f"full_ws{w}_vs_ones_maxabs"] = float((dw_tr - d1).abs().max())
            circ.ws_mode = ws0
            log(f"[{a.tag}/{task}] masks=1 by ws treatment (train loss / test "
                "acc): " + ", ".join(
                    f"{w} {R[f'full_ws{w}_train']['loss']:.3f} / "
                    f"{R[f'full_ws{w}_test']['acc']:.3f}" for w in "abc")
                + f" | c vs a max|dd| {R['full_wsc_vs_ones_maxabs']:.2e}")
        zero = tuple(torch.zeros_like(x) for x in one)
        R["all_ablated"] = summarize(run_masked(model, circ, tr, zero))
        log(f"[{a.tag}/{task}] cand {R['n_cand']} | masks=1 max|dd| "
            f"{R['sanity_ones_maxabs']:.2e} site match {R['sanity_site_match']:.4f}"
            f" | all ablated loss {R['all_ablated']['loss']:.3f}")
        path = os.path.join(a.out, f"{a.tag}_{task}.json")
        json.dump(R, open(path, "w"), indent=1)
        full_loss = crit(dtr)
        R["full_train_group_max"] = full_loss
        target_final = max(a.target, full_loss + 0.05)
        # the node search uses the share --node-budget of the allowance
        # above the model's own loss; the edge stage (edge_stage.py) prunes
        # up to the final target. Without that slack the node search's
        # clean-up stops right AT the target and no edge can go
        target = target_final
        if a.node_budget < 1:
            target = full_loss + a.node_budget * (target_final - full_loss)
        R["target"], R["node_target"] = target_final, target
        R["runs"] = []
        best = best_fixed = best_kf = best_nodes = None

        def rank(r):
            # the smallest circuit that still answers the held-out prompts
            # (>= 0.8) is the task's result; a smaller one that does not
            # only if none does
            return (r["circuit_test"]["acc"] < 0.8, r["n"])

        def polish_fns(nodes):
            """(loss_of, grad_of) of circuit_opt.polish over the flat keep
            vector of node_list order."""
            def loss_of(kp):
                return crit(run_masked(
                    model, circ, tr, fixed_from(circ, nodes, kp)))

            def grad_of(kp):
                fx = [x.requires_grad_(True)
                      for x in fixed_from(circ, nodes, kp)]
                circ.fixC, circ.fixA, circ.fixN = fx
                circ.mode = "mask"
                # the kinds' average loss, its gradient in chunks of --bs
                # items (one pass over every train item at once does not
                # fit in memory past ~100 items)
                gs = None
                for c0 in range(0, len(tr), a.bs):
                    ch = tr[c0:c0 + a.bs]
                    circ._cur = circ.masks()
                    d = CL.logit_diff(model, circ, ch, bs=len(ch))
                    wc = w_tr[c0:c0 + a.bs]
                    g = torch.autograd.grad(
                        (torch.nn.functional.softplus(-d) * wc).sum(), fx)
                    gs = g if gs is None else tuple(x + y for x, y
                                                    in zip(gs, g))
                circ.mode = "plain"
                circ.fixC = circ.fixA = circ.fixN = None
                return torch.cat([g[l, i] for (_, l, i, _), g
                                  in zip(nodes, gs)])
            return loss_of, grad_of

        def entry(nodes, kf, base, lab, t1):
            """(run record, fixed masks) of circuit `kf` (bool over
            node_list order); the record is appended to R."""
            def evk(items_, invert=False):
                return run_masked(model, circ, items_,
                                  fixed_from(circ, nodes, kf, invert))
            fixed = fixed_from(circ, nodes, kf)
            pol = base.get("polish")
            run = dict(base, n=int(kf.sum()),
                       circuit_train=summarize(evk(tr)),
                       circuit_test=summarize(evk(te)),
                       deleted_test=summarize(evk(te, invert=True)),
                       deleted_train=summarize(evk(tr, invert=True)),
                       secs=time.time() - t1)
            o = 0
            size = {}
            for name, l, i, _ in nodes:
                kk = kf[o:o + len(l)]
                size[name] = int(kk.sum())
                size[name + "_per_layer"] = torch.bincount(
                    l[kk], minlength=circ.L + 1).tolist()
                if name == "N":
                    size["N_hubs"] = int(hubs[l[kk], i[kk]].sum())
                o += len(l)
            run["size"] = size
            run["edges"], run["edges_per_layer"] = edges(model, circ, *fixed)
            run["nodes"] = describe(model, ck, circ, *fixed, hubs)
            R["runs"].append(run)
            log(f"[{a.tag}/{task} {lab}] n={run['n']} (tau>0 "
                f"{base['n_tau_pos']}"
                + (f", before polish {pol['n_before']}, {pol['end']}"
                   if pol else "")
                + f") C {size['C']} "
                f"A {size['A']} N {size['N']} (hubs {size['N_hubs']}) edges "
                f"{run['edges']['total']} | circuit test loss "
                f"{run['circuit_test']['loss']:.3f} acc "
                f"{run['circuit_test']['acc']:.3f} | deleted test loss "
                f"{run['deleted_test']['loss']:.3f} acc "
                f"{run['deleted_test']['acc']:.3f} ({run['secs']:.0f}s)")
            return run, fixed

        def save_best():
            R["best_k"] = best["k"]
            R["best"] = {"n": best["n"], "edges": best["edges"]["total"],
                         "hp": best["hp"],
                         "test_acc": best["circuit_test"]["acc"]}
            json.dump(R, open(path, "w"), indent=1)
            # the chosen circuit's float masks (fC, fA, fN), for the edge
            # stage (edge_stage.py)
            torch.save({"fixed": tuple(x.cpu() for x in best_fixed),
                        "k": best["k"], "n": best["n"],
                        "target": target_final, "node_target": target,
                        "task": task},
                       path[:-5] + "_fixed.pt")
        for k in (float(x) for x in a.ks.split(",")):
            t1 = time.time()
            W = circ.m
            circ.tauC = torch.full((circ.L + 1, W), a.tau0,
                                   device="cuda", requires_grad=True)
            circ.tauA = torch.full((circ.L, W), a.tau0, device="cuda",
                                   requires_grad=True)
            circ.tauN = torch.full((circ.L, circ.nh), a.tau0,
                                   device="cuda", requires_grad=True)
            opt = torch.optim.Adam([circ.tauC, circ.tauA, circ.tauN],
                                   lr=a.lr)
            lab = f"k={k:g} gated"
            circ.mode = "mask"
            hist = []
            snap = None
            last_crit = float("nan")
            for s in range(a.steps):
                # GROUP STEP: an even sample of the kinds (group_k each);
                # their mean losses L_g give the power mean P, and the
                # dP/dL_g-weighted item losses are backpropagated in chunks
                # of --bs
                rs = random.Random(s)
                bj = [j for g_ in gnames for j in
                      rs.sample(by_g[g_], min(a.group_k, len(by_g[g_])))]
                b = [tr[j] for j in bj]
                bg = torch.tensor([gnames.index(g_tr[j]) for j in bj],
                                  device="cuda")
                G = len(gnames)
                # ONE PASS (the fast path; SEAM_CIRC_REF=1 runs two
                # passes): the chunks' forwards run with the gradient and
                # stay alive, the kind weights come from their values (the
                # no-gradient pass computes the same forward: STE masks are
                # exactly 0 / 1 in it), then one backward. Same gradient up
                # to fp32 summation order; peak memory holds every chunk's
                # graph
                dgr = None
                if not CL._circ_ref():
                    opt.zero_grad()
                    dgr = []
                    for c0 in range(0, len(b), a.bs):
                        circ._cur = circ.masks()
                        dgr.append(CL.logit_diff(
                            model, circ, b[c0:c0 + a.bs], bs=a.bs))
                    dgr = torch.cat(dgr)
                with torch.no_grad():
                    circ._cur = circ.masks()
                    d0 = (dgr.detach() if dgr is not None else
                          CL.logit_diff(model, circ, b, bs=a.bs))
                    lo0 = torch.nn.functional.softplus(-d0.float())
                    cnt = torch.zeros(G, device="cuda").index_add(
                        0, bg, torch.ones_like(lo0))
                    Lg = torch.zeros(G, device="cuda").index_add(
                        0, bg, lo0) / cnt.clamp_min(1)
                    pr = a.group_p
                    P = Lg.clamp_min(1e-12).pow(pr).mean().pow(1 / pr)
                    # dP/dL_g = L_g^(p-1) / (G P^(p-1))
                    wg = Lg.clamp_min(1e-12).pow(pr - 1) / (
                        G * P.pow(pr - 1))
                    wi = wg[bg] / cnt[bg]
                tl = P
                kk = k * min(1.0, s / max(1, a.anneal * a.steps)) \
                    if a.anneal > 0 else k
                # GATE: the size penalty acts only while the power mean
                # meets the node target; above it the step repairs the
                # task loss alone. With the CLAMP (tau in [-1, 1]) a
                # pruned node keeps a usable estimator slope and can come
                # back: the run hovers at the target instead of
                # over-pruning for good, and the snapshot has small
                # passing sets to pick from
                if float(P) > target:
                    kk = 0.0
                if dgr is not None:
                    (torch.nn.functional.softplus(-dgr) * wi).sum().backward()
                    dgr = None
                else:
                    opt.zero_grad()
                for c0 in (range(0, len(b), a.bs) if CL._circ_ref()
                           else ()):
                    circ._cur = circ.masks()
                    dc = CL.logit_diff(model, circ, b[c0:c0 + a.bs],
                                       bs=a.bs)
                    (torch.nn.functional.softplus(-dc)
                     * wi[c0:c0 + a.bs]).sum().backward()
                circ._cur = circ.masks()
                nk = circ.count(circ._cur)
                # NaN-SAFE GRADIENT: a guard (counted in the log); the
                # gradient only orders the search, every pass / fail
                # decision is an exact forward
                n_nan = 0
                for t_ in (circ.tauC, circ.tauA, circ.tauN):
                    if t_.grad is not None:
                        bad = ~torch.isfinite(t_.grad)
                        n_nan += int(bad.sum())
                        t_.grad[bad] = 0.0
                if kk > 0:
                    (kk * nk).backward()
                opt.step()
                with torch.no_grad():
                    for t_ in (circ.tauC, circ.tauA, circ.tauN):
                        t_.clamp_(-1.0, 1.0)
                if a.snap_every and (s % a.snap_every == 0
                                     or s == a.steps - 1):
                    with torch.no_grad():
                        circ._cur = circ.masks()
                        nk_h = float(circ.count(circ._cur))
                        if snap is None or nk_h < snap[0]:
                            df = CL.logit_diff(model, circ, tr, bs=a.bs)
                            last_crit = crit(df)
                            # a margin: the set is evaluated again later
                            # through fixed masks (other batch padding),
                            # and a set at the target to the third digit
                            # can then miss it
                            if last_crit <= target * (1 - a.snap_margin):
                                snap = (nk_h, [t.detach().clone() for t
                                               in (circ.tauC, circ.tauA,
                                                   circ.tauN)], s)
                if s % 50 == 0 or s == a.steps - 1:
                    hist.append((s, float(tl), float(nk)))
                    log(f"[{a.tag}/{task} {lab}] step {s} power mean "
                        f"{float(P):.3f} worst {float(Lg.max()):.3f} "
                        f"nan-grads {n_nan} kept {float(nk):.0f} snap "
                        f"{None if snap is None else int(snap[0])} "
                        f"last full-train worst {last_crit:.3f} "
                        f"({time.time()-t1:.0f}s)")
            circ.mode = "plain"
            n_end = int(sum((t.detach() > 0).sum() for t in
                            (circ.tauC * circ.Ccand, circ.tauA * circ.Acand,
                             circ.tauN)))
            if snap is not None:
                circ.tauC, circ.tauA, circ.tauN = snap[1]
            nodes = node_list(circ)
            score = torch.cat([x[3] for x in nodes])
            order = score.argsort(descending=True)
            ntot = len(score)

            def ev(n, items_, invert=False):
                kf = torch.zeros(ntot, dtype=torch.bool, device="cuda")
                kf[order[:n]] = True
                return run_masked(model, circ, items_,
                                  fixed_from(circ, nodes, kf, invert))
            n_pos = int((score > 0).sum())
            if n_pos >= 1 and crit(ev(n_pos, tr)) <= target:
                # the kept set already meets the target: the clean-up
                # trims it in attribution order, which uses the slack
                # better than a bisection in tau order
                n = n_pos
            else:
                # bisection over n (top-n by tau) for train loss <= target
                lo, hi = 0, max(1, n_pos)
                while crit(ev(hi, tr)) > target and hi < ntot:
                    hi = min(ntot, hi * 2)
                while hi - lo > max(1, hi // 50):
                    mid = (lo + hi) // 2
                    if crit(ev(mid, tr)) <= target:
                        hi = mid
                    else:
                        lo = mid
                n = hi
            kf = torch.zeros(ntot, dtype=torch.bool, device="cuda")
            kf[order[:n]] = True
            nodes = [(nm, l, i, None) for nm, l, i, _ in nodes]
            kf, pol = CO.polish(kf, *polish_fns(nodes), target,
                                max_secs=a.polish_secs)
            run, fixed = entry(nodes, kf, {
                "k": k, "hp": None, "hist": hist, "n_tau_pos": n_pos,
                "polish": pol, "gate": 1,
                "snap_step": snap[2] if snap else None,
                "n_end": n_end}, lab, t1)
            if best is None or rank(run) < rank(best):
                best, best_fixed, best_kf, best_nodes = run, fixed, kf, nodes
            else:
                run.pop("nodes", None)        # keep the files small
            save_best()
            circ.tauC = circ.tauA = circ.tauN = None
            del opt
            torch.cuda.empty_cache()
        if a.final_polish_secs > 0 and best is not None and \
                (best.get("polish") or {}).get("end") == "time":
            # the task's best circuit, cleaned up until nothing more can go
            # (the per-run pass is time-limited; a limit that binds would
            # favour the models whose forward is cheap)
            t1 = time.time()
            kf, pol = CO.polish(best_kf, *polish_fns(best_nodes), target,
                                max_secs=a.final_polish_secs)
            run, fixed = entry(best_nodes, kf, {
                "k": best["k"], "hp": best["hp"], "hist": [],
                "n_tau_pos": best["n_tau_pos"], "polish": pol,
                "final_polish": True}, "final polish", t1)
            if rank(run) < rank(best):
                best, best_fixed, best_kf = run, fixed, kf
            else:
                run.pop("nodes", None)
            save_best()
            torch.cuda.empty_cache()
    log(f"[{a.tag}] done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
