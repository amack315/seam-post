"""EDGE STAGE for SEAM circuits: prune the edges between the kept nodes of
a node circuit that circuit_run.py found.

    python edge_stage.py --ckpt CKPT --tag codefinal --out DIR \
        --task-file fit.jsonl --task if_ternary_beeg --heldout heldout.jsonl \
        [options as in ../pipeline/run_task.sh]

DIR holds <tag>_means.pt, the node search's <tag>_<task>.json and its node
circuit <tag>_<task>_fixed.pt. The node masks stay fixed; only edges
BETWEEN KEPT NODES are candidates, as a weight-sparse transformer's circuit
counts the nonzero weights between its kept nodes:

  DRIVE edge (l, i, s): kept input feature i of layer l (C[l] or A[l]),
    slot s of its drive table, whose target neuron a1s[i, s] is kept and
    whose weight is nonzero. Removed: that feature no longer drives that
    neuron (Circ.driveM).
  GATE edge (l, i, s): kept input i, slot s of its gate row, whose target
    adj[i, s] is a kept output (C[l+1]) and whose weight is nonzero.
    Removed: that feature adds nothing to that output's gate score
    (Circ.gateM).
  PUSH edge: kept neuron n -> kept output j with a nonzero push weight
    (Circ.pushM).
  WORKSPACE edge (l, o, k): kept input k, kept output o (a C[l+1] id the
    MLP can write), with a nonzero workspace term on some fitting prompt
    (the implied dense weight M_l[o, k] = R_o A_l E_k is dense, so every
    such pair is a connection). Removed: input k contributes nothing to
    output o (ws_mode "e"; circuit_lib._ws_edges). The node search does
    not prune these: there the workspace is part of every kept MLP site.

The prompts, the 70 / 30 split and the pass mark are the node search's:
the same fitting prompts, the same dropped prompts (the node search's
NUMBER of lowest-margin prompts, so a borderline margin that changes sign
between runs does not reshuffle the split), and its final target.

One score tau per candidate edge, starting at --tau0 (every edge kept).
Two training rules:
  PENALTY MODE (the default; start M of the pipeline): the node search's
    rule on the edge masks: H(tau) forward, d sigmoid(tau) backward; per
    step --group-k fitting prompts of every kind, the --group-p power mean
    of the kinds' losses plus k x (kept edges), the penalty ramped in over
    the first half of the steps and gated on the power mean <= target;
    Adam, scores clamped to [-1, 1].
  BUDGET MODE (--budget-rate r --opt sgd --sgd-lr 1; starts S and A): the
    mask is H(tau) forward with an IDENTITY backward, so the score
    accumulates -dL/dm (--rank abs: |dL/dm|), each step's gradients divided
    by their RMS over all edges and clipped at +-10, plain SGD. After each
    step all scores are shifted so that exactly the top-B are > 0. B
    starts at the number of candidates and moves by a factor (1 - r) per
    step while the last exact check passed, (1 + r) otherwise (capped at
    all edges); the exact check, every --snap-every steps, is the full
    fitting set's worst kind at the current hard masks <= target x (1 -
    --snap-margin). A removed edge keeps getting a gradient, so it comes
    back when its redundant partners go. With --gate-train 0 the gate
    edges get no gradient and stay out of the budget: a gate edge feeds
    the score that SELECTS its output, a change the gradient cannot see,
    so only the exact clean-up removes them.
Every --snap-every steps the current edge set feeds the SNAPSHOT (the
smallest set whose worst kind meets the target with the --snap-margin
margin); the result is the snapshot (all edges if none).

CLEAN-UP (--polish-secs): greedy removal in rank order (signed -dL/dm or
|dL/dm| at the current masks over every fitting prompt), adaptive blocks
(5% of the kept edges, x2 after a success, /2 after a failure, a failing
single edge protected for good, re-rank only after a success), each
removal kept only if the full fitting set's worst kind stays <= target.
With --val-stop 1 it stops EARLY on the node search's 30% split (never
used for training or acceptance): the result is the last circuit on the
removal path whose split accuracy (mean over kinds) is >= the start's (or
--val-acc-ref) minus --val-acc-drop. --init-edges continues from an
earlier result's masks (the pipeline's extended removal: --steps 0).

SEAM_CIRC_SELSTE=1 (set by the pipeline): straight-through past the
neuron selection (circuit_lib.Circ.mlp), so an edge whose removal drops
its neuron out of the kept top-sm_ncap still gets a gradient.

Output <out>/<tag>_<task>_edges.json: active and kept edge counts per kind
and layer, the fitting set's worst kind, the held-out accuracies per kind
of prompt (the model's next to the circuit's), and the masks in
<tag>_<task>_edges.pt.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", ".."))  # the tree root (seam/)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import circuit_lib as CL  # noqa: E402
import circuit_run as CR  # noqa: E402


def log(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-file", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--heldout", default="")
    ap.add_argument("--kinds", default="drive,ws,gate,push",
                    help="drive, ws, gate, push (comma list); with gate / "
                    "push the 'drive' counts include those edges, split out "
                    "as kept_gate / kept_push / kept_drive_only in the json")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--k", type=float, default=1e-3)
    ap.add_argument("--budget-rate", type=float, default=0.0,
                    help="> 0: BUDGET MODE instead of the size penalty "
                         "(module docstring; use with --opt sgd --sgd-lr "
                         "1); 0: penalty mode")
    ap.add_argument("--rank", default="signed", choices=["signed", "abs"],
                    help="edge order for the clean-up and the budget mode: "
                         "signed = first-order loss increase -dL/dm "
                         "(negative = removal predicted to help); abs = "
                         "|dL/dm| (small = uninvolved; the sign is "
                         "untrustworthy where a removal moves a selection)")
    ap.add_argument("--gate-train", type=int, default=1,
                    help="0: gate-edge scores get NO gradient in training "
                         "(held at tau0, left out of the budget ranking); "
                         "only the greedy clean-up (--polish-secs), which "
                         "tests each removal exactly, removes gate edges")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--tau0", type=float, default=1.0)
    ap.add_argument("--group-p", type=float, default=4.0)
    ap.add_argument("--group-k", type=int, default=16)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--snap-every", type=int, default=10)
    ap.add_argument("--snap-margin", type=float, default=0.02)
    ap.add_argument("--opt", default="adam", choices=["adam", "sgd"],
                    help="sgd: plain gradient descent on the scores (lr "
                    "--sgd-lr; budget mode); adam: penalty mode")
    ap.add_argument("--sgd-lr", type=float, default=20.0)
    ap.add_argument("--val-stop", type=int, default=0,
                    help="1: EARLY STOPPING of the clean-up on the node "
                         "search's 30%% split of the task prompts (never "
                         "used for training or acceptance): after each "
                         "accepted removal the split is scored, and the "
                         "result is the last (smallest) circuit along the "
                         "path that qualifies (--val-acc-drop); without it "
                         "a long clean-up can fit the fitting prompts")
    ap.add_argument("--val-acc-drop", type=float, default=0.02,
                    help="--val-stop's rule: a circuit on the clean-up path "
                         "qualifies while the split's accuracy (mean over "
                         "kinds) is >= its value at the start minus this")
    ap.add_argument("--val-acc-ref", type=float, default=-1.0,
                    help=">= 0: --val-stop measures the accuracy drop from "
                         "this value instead of the start's (a second "
                         "clean-up round passes the FIRST round's start, so "
                         "the allowance does not compound)")
    ap.add_argument("--init-edges", default="",
                    help="an earlier run's <tag>_<task>_edges.pt on the SAME "
                         "node circuit and kinds: start from its masks (use "
                         "with --steps 0 --polish-secs S to give a finished "
                         "result more clean-up time)")
    ap.add_argument("--polish-secs", type=float, default=0.0,
                    help="greedy CLEAN-UP after the snapshot (module "
                    "docstring); at most this many seconds (0: none)")
    a = ap.parse_args()
    from train.eval_ckpt import load
    model, _ = load(a.ckpt, trim=True)
    for p in model.parameters():
        p.requires_grad_(False)
    kinds = set(a.kinds.split(","))
    circ = CL.Circ(model, ws_mode="a", ablate="zero")
    circ.load_means(os.path.join(a.out, f"{a.tag}_means.pt"))
    circ.freeze_norm = True
    eot = 2047
    task = a.task
    F_ = torch.load(os.path.join(a.out, f"{a.tag}_{task}_fixed.pt"))
    fixed = tuple(x.cuda() for x in F_["fixed"])
    target = float(F_["target"])
    # the node search's items, split and candidates (circuit_run.py)
    grp = []
    items = CR.task_file_items(a.task_file, task, eot, grp)
    circ.mode = "plain"
    with torch.no_grad():
        d_all = CL.logit_diff(model, circ, items)
    # drop the node search's NUMBER of prompts (the lowest margins) when
    # its json is in --out: a borderline margin can change sign between
    # GPUs / runs and, with a plain d > 0 rule, reshuffle the whole 70/30
    # split
    ok = (d_all > 0).tolist()
    nj_ = os.path.join(a.out, f"{a.tag}_{task}.json")
    if os.path.exists(nj_):
        k_ = json.load(open(nj_)).get("n_dropped_model_wrong")
        if k_ is not None and int(k_) != len(ok) - sum(ok):
            drop_ = set(torch.argsort(d_all.float())[:int(k_)].tolist())
            ok = [j not in drop_ for j in range(len(ok))]
            log(f"[{task}] model-wrong drop: the node search's {k_} "
                f"lowest margins (d <= 0 here: "
                f"{int((d_all <= 0).sum())})")
    items = [x for x, o in zip(items, ok) if o]
    grp = [g for g, o in zip(grp, ok) if o]
    rng = random.Random(2)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    ntr = int(0.7 * len(items))
    tr = [items[i] for i in idx[:ntr]]
    g_tr = [grp[i] for i in idx[:ntr]]
    names = sorted(set(g_tr))
    gid = torch.tensor([names.index(g) for g in g_tr], device="cuda")
    va = [items[i] for i in idx[ntr:]]
    g_va = [grp[i] for i in idx[ntr:]]
    va_keep = [j for j, g in enumerate(g_va) if g in names]
    va = [va[j] for j in va_keep]
    gid_va = torch.tensor([names.index(g_va[j]) for j in va_keep],
                          device="cuda")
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

    def crit(d):
        """The worst kind's mean loss on the fitting prompts."""
        return float(glosses(d, gid).max())

    circ.Ccand.zero_(), circ.Acand.zero_()
    circ.mode = "collect"
    with torch.no_grad():
        CL.logit_diff(model, circ, items)
    circ.mode = "plain"
    fC, fA, fN = fixed
    L = circ.L
    # ---- drive edges
    tauD, dact = {}, {}
    D1 = model.cfg.sm_delta
    if "drive" in kinds:
        for li, b in enumerate(model.blocks):
            kin = ((fC[li] > 0) | (fA[li] > 0)).nonzero()[:, 0]
            if not len(kin):
                continue
            tg = b.a1s[kin].long()
            act = (fN[li][tg] > 0) & (b.g1s[kin] != 0)
            r_, s_ = act.nonzero(as_tuple=True)
            if not len(r_):
                continue
            dact[li] = (kin[r_], s_)
            tauD[li] = torch.full((len(r_),), a.tau0, device="cuda",
                                  requires_grad=True)
    # ---- gate edges (--kinds gate): kept input i of layer l, slot s of its
    # gate row, whose target adj[i, s] is a kept output (C[l+1]) and whose
    # weight is nonzero (circuit_run.edges counts the same set)
    tauG, gact = {}, {}
    if "gate" in kinds:
        for li, b in enumerate(model.blocks):
            kin = ((fC[li] > 0) | (fA[li] > 0)).nonzero()[:, 0]
            if not len(kin):
                continue
            tg = b.adj[kin].long()
            act = (fC[li + 1][tg] > 0) & (b.gadj[kin] != 0)
            r_, s_ = act.nonzero(as_tuple=True)
            if not len(r_):
                continue
            gact[li] = (kin[r_], s_)
            tauG[li] = torch.full((len(r_),), a.tau0, device="cuda",
                                  requires_grad=True)
    DG = model.blocks[0].adj.shape[1]
    # ---- push edges (--kinds push): kept neuron n -> kept output j with a
    # nonzero push weight (circuit_run.edges' "a2"), as entries (j, d) of
    # the push table by target (circuit_lib._push_in's (n_in, w_in) layout)
    tauP, pact = {}, {}
    if "push" in kinds and circ.push:
        for li, b in enumerate(model.blocks):
            nin, win = circ._push_in(li, b)
            jo = torch.arange(nin.shape[0], device="cuda")
            okj = fC[li + 1][jo] > 0
            act = okj[:, None] & (fN[li][nin.long()] > 0) & (win != 0)
            r_, s_ = act.nonzero(as_tuple=True)
            if not len(r_):
                continue
            pact[li] = (r_, s_)
            tauP[li] = torch.full((len(r_),), a.tau0, device="cuda",
                                  requires_grad=True)

    def push_masks(hard=False):
        M = {}
        for li, (jj, dd) in pact.items():
            m_ = (tauP[li] > 0).float() if hard else ste_(tauP[li])
            nin, _ = circ._push_in(li, model.blocks[li])
            full = torch.ones(nin.shape, device="cuda")
            M[li] = full.index_put((jj, dd), m_)
        return M

    def gate_masks(hard=False):
        M = {}
        for li, (fi, sl) in gact.items():
            m_ = (tauG[li] > 0).float() if hard else ste_(tauG[li])
            full = torch.ones(circ.m, DG, device="cuda")
            M[li] = full.index_put((fi, sl), m_)
        return M

    # COMPACT DRIVE MASKS (the fast path; SEAM_CIRC_REF=1: a dense [m,
    # sm_delta] mask per layer, rebuilt for every chunk): per layer a
    # table over the rows that carry a candidate, plus a row of ones for
    # every other id (CL.RowMap); the same mask values, and the drive
    # kernel's mask gradient lands on these rows only instead of a dense
    # [m, sm_delta] buffer
    cmask = {}
    if not CL._circ_ref():
        for li in dact:
            rws = torch.unique(dact[li][0])
            n_ = len(rws)
            rmap = torch.full((circ.m,), n_, dtype=torch.long, device="cuda")
            rmap[rws] = torch.arange(n_, device="cuda")
            base = torch.ones(n_ + 1, D1, device="cuda")
            pos = rmap[dact[li][0]]
            cmask[li] = (rmap, base, pos)

    def drive_masks(hard=False):
        if cmask:
            M = {}
            for li, (rmap, base, pos) in cmask.items():
                m_ = ((tauD[li] > 0).float() if hard
                      else ste_(tauD[li]))
                t_ = base.index_put((pos, dact[li][1]), m_)
                M[li] = CL.RowMap(rmap, t_)
            return M
        M = {}
        for li, (fi, sl) in dact.items():
            m_ = (tauD[li] > 0).float() if hard else ste_(tauD[li])
            full = torch.ones(circ.m, D1, device="cuda")
            M[li] = full.index_put((fi, sl), m_)
        return M
    # ---- workspace edges
    tauW = {}
    if "ws" in kinds and circ.has_ws:
        circ.set_ws_edges(fixed)
        circ.ws_mode = "e"
        circ.collect_e = True
        CR.run_masked(model, circ, tr, fixed)
        circ.collect_e = False
        for li, E in circ.wsE.items():
            if E["act"].any():
                tauW[li] = torch.full(E["m"].shape, a.tau0, device="cuda",
                                      requires_grad=True)

    def ste_(tau):
        if a.budget_rate > 0:
            return (tau > 0).to(tau.dtype) + (tau - tau.detach())
        return CL.ste(tau)

    def set_masks(hard=False):
        circ.driveM = drive_masks(hard)
        circ.gateM = gate_masks(hard)
        circ.pushM = push_masks(hard)
        cnt = torch.zeros((), device="cuda")
        for li, (jj, dd) in pact.items():
            cnt = cnt + circ.pushM[li][jj, dd].sum()
        for li, (fi, sl) in dact.items():
            dM = circ.driveM[li]
            cnt = cnt + (dM.table[cmask[li][2], sl] if li in cmask
                         else dM[fi, sl]).sum()
        for li, (fi, sl) in gact.items():
            cnt = cnt + circ.gateM[li][fi, sl].sum()
        if circ.wsE is not None:
            for li, E in circ.wsE.items():
                if li in tauW:
                    m_ = ((tauW[li] > 0).float() if hard
                          else ste_(tauW[li]))
                    E["m"] = m_
                    cnt = cnt + (m_ * E["act"]).sum()
        return cnt

    def counts():
        with torch.no_grad():
            nd = sum(int((tauD[li] > 0).sum()) for li in tauD)
            nd += sum(int((tauG[li] > 0).sum()) for li in tauG)
            nd += sum(int((tauP[li] > 0).sum()) for li in tauP)
            nw = sum(int(((tauW[li] > 0) & circ.wsE[li]["act"]).sum())
                     for li in tauW)
        return nd, nw
    def edge_polish(secs):
        """CLEAN-UP of the kept edges (module docstring): rank kept edges
        by the first-order loss increase of removing each (-dL/dm at the
        current masks, the power-mean-weighted loss over every fitting
        prompt; |dL/dm| with --rank abs), try removing the lowest-ranked
        block (adaptive size), a removal stands only if the worst kind's
        loss over every fitting prompt stays <= target. Stops when nothing
        can go or after `secs` seconds."""
        t0_ = time.time()
        removed, checks, rounds = 0, 0, 0
        protected, blk_s = set(), [None]
        vbest, vtrace = None, []    # --val-stop: last split-passing state
        if a.val_stop:
            v_, va0 = val_crit()
            if a.val_acc_ref >= 0:
                va0 = a.val_acc_ref
            nd_, nw_ = counts()
            log(f"[{task} edges] clean-up start: {nd_ + nw_} edges, split "
                f"worst {v_:.3f} acc {va0:.3f}")
            # the start is the fallback (a start that already fails the
            # split is not made worse)
            vbest = (nd_ + nw_, [p.detach().clone() for p in params])
            vtrace.append((nd_ + nw_, v_, va0))
        while time.time() - t0_ < secs:
            rounds += 1
            for p_ in params:
                p_.grad = None
            circ.fixC, circ.fixA, circ.fixN = fixed
            circ.mode = "mask"
            circ._cur = circ.masks()
            with torch.no_grad():
                set_masks(hard=True)
                dfull = CL.logit_diff(model, circ, tr, bs=a.bs)
                Lg_ = glosses(dfull, gid)
                pr_ = a.group_p
                P_ = Lg_.clamp_min(1e-12).pow(pr_).mean().pow(1 / pr_)
                wg_ = Lg_.clamp_min(1e-12).pow(pr_ - 1) / (G * P_.pow(pr_ - 1))
                cg_ = torch.zeros(G, device="cuda").index_add(
                    0, gid, torch.ones(len(tr), device="cuda"))
                wi_ = wg_[gid] / cg_[gid]
            for c_ in range(0, len(tr), a.bs):
                set_masks(hard=False)
                dc = CL.logit_diff(model, circ, tr[c_:c_ + a.bs], bs=a.bs)
                (F.softplus(-dc) * wi_[c_:c_ + a.bs]).sum().backward()
            circ.mode = "plain"
            circ.fixC = circ.fixA = circ.fixN = None
            ent = []                 # (est. increase, param idx, entry idx)
            with torch.no_grad():
                for pi, p_ in enumerate(params):
                    kept_ = (p_ > 0).nonzero()[:, 0] if p_.dim() == 1 else \
                        (p_ > 0).flatten().nonzero()[:, 0]
                    if not len(kept_):
                        continue
                    sg = torch.sigmoid(p_.detach().flatten()[kept_])
                    g_ = (p_.grad.flatten()[kept_] if p_.grad is not None
                          else torch.zeros_like(sg))
                    # dL/dm: the mask's backward is sigmoid'(tau) under
                    # the default straight-through, the identity in budget
                    # mode (dividing there distorted the order by each
                    # edge's score)
                    inc = (-g_ if a.budget_rate > 0 else
                           -(g_ / (sg * (1 - sg)).clamp_min(1e-12)))
                    if a.rank == "abs":
                        inc = inc.abs()
                    ent += [(float(v), pi, int(j)) for v, j in
                            zip(inc.tolist(), kept_.tolist())]
            if pi_ws := [i for i, p_ in enumerate(params)
                         if any(p_ is t_ for t_ in tauW.values())]:
                # workspace pairs that are inactive (no term on any fitting
                # prompt) are not edges: skip them
                act_ = {}
                for li, t_ in tauW.items():
                    act_[id(t_)] = circ.wsE[li]["act"].flatten()
                ent = [e for e in ent if not (e[1] in pi_ws and not bool(
                    act_[id(params[e[1]])][e[2]]))]
            ent.sort()
            ent = [e for e in ent if (e[1], e[2]) not in protected]
            n_ = len(ent)
            if not n_:
                break
            done = False

            def try_rm(sel):
                nonlocal checks
                with torch.no_grad():
                    old = [(params[pi].flatten()[j].item(), pi, j)
                           for _, pi, j in sel]
                    for _, pi, j in sel:
                        params[pi].view(-1)[j] = -1.0
                c_ = full_crit()
                checks += 1
                if c_ <= target:
                    return True
                with torch.no_grad():
                    for v, pi, j in old:
                        params[pi].view(-1)[j] = v
                return False
            # ADAPTIVE BLOCKS: the block size carries over, x2 after a
            # success, /2 after a failure; a single edge that fails is
            # protected for good; the ranking is recomputed only after a
            # success (the loop below runs failures on the same ranking)
            if blk_s[0] is None:
                blk_s[0] = max(1, int(0.05 * n_))
            pos = 0
            while time.time() - t0_ < secs and pos < n_:
                blk = min(blk_s[0], n_ - pos)
                if try_rm(ent[pos:pos + blk]):
                    removed += blk
                    blk_s[0] = min(n_, 2 * blk_s[0])
                    done = True
                    if a.val_stop:
                        v_, vac = val_crit()
                        nd_, nw_ = counts()
                        vtrace.append((nd_ + nw_, v_, vac))
                        if vac >= va0 - a.val_acc_drop:
                            vbest = (nd_ + nw_, [p.detach().clone()
                                                 for p in params])
                    break
                if blk_s[0] == 1:
                    protected.add((ent[pos][1], ent[pos][2]))
                    pos += 1
                else:
                    blk_s[0] = max(1, blk_s[0] // 2)
            if not done:
                break
        vinfo = None
        if a.val_stop:
            if vbest is not None:
                with torch.no_grad():
                    for p_, v in zip(params, vbest[1]):
                        p_.copy_(v)
            nd_, nw_ = counts()
            log(f"[{task} edges] early stop on the split: {nd_ + nw_} edges "
                f"(the path went to {vtrace[-1][0]})")
            vinfo = {"trace": vtrace, "kept": nd_ + nw_}
        c_ = full_crit()
        log(f"[{task} edges] clean-up removed {removed} edges in {rounds} "
            f"rounds, {checks} checks, {time.time()-t0_:.0f}s; worst group "
            f"{c_:.3f}")
        return {"removed": removed, "rounds": rounds, "checks": checks,
                "val_stop": vinfo,
                "secs": time.time() - t0_, "worst": c_}

    n_act_d = sum(len(v[0]) for v in dact.values())
    n_act_g = sum(len(v[0]) for v in gact.values())
    n_act_d += n_act_g   # "drive" counts below include the gate edges
    n_act_p = sum(len(v[0]) for v in pact.values())
    n_act_d += n_act_p   # ... and the push edges (--kinds push)
    n_act_w = (sum(int(E["act"].sum()) for E in circ.wsE.values())
               if circ.wsE else 0)
    log(f"[{task}] active drive edges {n_act_d}, workspace edges {n_act_w},"
        f" target {target:.3f}")

    def full_crit():
        set_masks(hard=True)
        circ.fixC, circ.fixA, circ.fixN = fixed
        circ.mode = "mask"
        circ._cur = circ.masks()
        with torch.no_grad():
            d = CL.logit_diff(model, circ, tr, bs=a.bs)
        circ.mode = "plain"
        circ.fixC = circ.fixA = circ.fixN = None
        return crit(d)

    def val_crit():
        """worst kind's loss on the 30% split at the hard masks"""
        set_masks(hard=True)
        circ.fixC, circ.fixA, circ.fixN = fixed
        circ.mode = "mask"
        circ._cur = circ.masks()
        with torch.no_grad():
            d = CL.logit_diff(model, circ, va, bs=a.bs)
        circ.mode = "plain"
        circ.fixC = circ.fixA = circ.fixN = None
        acc_g = torch.zeros(G, device="cuda").index_add(
            0, gid_va, (d > 0).float())
        cnt_g = torch.zeros(G, device="cuda").index_add(
            0, gid_va, torch.ones_like(d.float()))
        acc = float((acc_g / cnt_g.clamp_min(1))[cnt_g > 0].mean())
        return float(glosses(d, gid_va).max()), acc
    c0 = full_crit()
    log(f"[{task}] all edges kept: worst group {c0:.3f}")
    params = (list(tauD.values()) + list(tauG.values())
              + list(tauW.values()) + list(tauP.values()))
    opt = (torch.optim.Adam(params, lr=a.lr) if a.opt == "adam" else
           torch.optim.SGD(params, lr=a.sgd_lr))
    traj = []
    snap = None
    if a.init_edges:
        # CONTINUE from an earlier result: its scores (only the sign
        # matters to the hard masks) for every candidate list, which must
        # match this run's (same node circuit and kinds)
        I_ = torch.load(a.init_edges, map_location="cuda")
        with torch.no_grad():
            for key, T_ in (("tauD", tauD), ("tauG", tauG), ("tauW", tauW),
                            ("tauP", tauP)):
                for li, t_ in (I_.get(key) or {}).items():
                    assert li in T_ and T_[li].shape == t_.shape, (key, li)
                    T_[li].copy_(t_.to(T_[li].dtype))
        nd0, nw0 = counts()
        ci_ = full_crit()
        log(f"[{task}] init from {a.init_edges}: {nd0 + nw0} edges, worst "
            f"group {ci_:.3f}")
        if ci_ <= target:
            snap = (nd0 + nw0, [p.detach().clone() for p in params], -1)
    elif c0 <= target * (1 - a.snap_margin):
        snap = (n_act_d + n_act_w, [p.detach().clone() for p in params], -1)
    B_cur = float(n_act_d + n_act_w - (0 if a.gate_train else n_act_g))
    n_tot_ = B_cur
    t1 = time.time()
    for s in range(a.steps):
        rs = random.Random(20_000 + s)
        bj = [j for g_ in names for j in
              rs.sample(by_g[g_], min(a.group_k, len(by_g[g_])))]
        b = [tr[j] for j in bj]
        bg = torch.tensor([names.index(g_tr[j]) for j in bj], device="cuda")
        circ.fixC, circ.fixA, circ.fixN = fixed
        circ.mode = "mask"
        circ._cur = circ.masks()
        # ONE PASS on the fast path (circuit_run.py's group step;
        # SEAM_CIRC_REF=1: the no-gradient pass, then the gradient pass):
        # the chunks' forwards with the gradient give the group weights
        # (the hard and STE masks give the same forward), one backward
        dgr = None
        if not CL._circ_ref():
            opt.zero_grad()
            dgr = []
            for c_ in range(0, len(b), a.bs):
                set_masks(hard=False)
                dgr.append(CL.logit_diff(model, circ, b[c_:c_ + a.bs],
                                         bs=a.bs))
            dgr = torch.cat(dgr)
        with torch.no_grad():
            if dgr is None:
                set_masks(hard=True)
            d0 = (dgr.detach() if dgr is not None else
                  CL.logit_diff(model, circ, b, bs=a.bs))
            Lg = glosses(d0, bg)
            pr = a.group_p
            P = Lg.clamp_min(1e-12).pow(pr).mean().pow(1 / pr)
            wg = Lg.clamp_min(1e-12).pow(pr - 1) / (G * P.pow(pr - 1))
            cnt_g = torch.zeros(G, device="cuda").index_add(
                0, bg, torch.ones(len(bj), device="cuda"))
            wi = wg[bg] / cnt_g[bg]
        if a.budget_rate > 0:
            kk = 0.0
        else:
            # penalty mode: ramped over the first half, GATED on the power
            # mean
            kk = a.k * min(1.0, s / max(1, 0.5 * a.steps))
            if float(P) > target:
                kk = 0.0
        if dgr is not None:
            (F.softplus(-dgr) * wi).sum().backward()
            dgr = None
        else:
            opt.zero_grad()
        for c_ in (range(0, len(b), a.bs) if CL._circ_ref() else ()):
            set_masks(hard=False)
            dc = CL.logit_diff(model, circ, b[c_:c_ + a.bs], bs=a.bs)
            (F.softplus(-dc) * wi[c_:c_ + a.bs]).sum().backward()
        if kk > 0:
            cnt = set_masks(hard=False)
            (kk * cnt).backward()
        for p_ in params:             # NaN-safe gradient (circuit_run.py)
            if p_.grad is not None:
                p_.grad[~torch.isfinite(p_.grad)] = 0.0
        if not a.gate_train:
            for p_ in tauG.values():
                p_.grad = None
        if a.budget_rate > 0:
            # SCALE-FREE SCORE UPDATE: the step's gradients divided by their
            # RMS over all edges and clipped at +-10 (raw accumulation lets
            # one huge gradient fling its score so far that the threshold
            # shift rounds every other score to the same value)
            with torch.no_grad():
                gs = [p_.grad for p_ in params if p_.grad is not None]
                if a.rank == "abs":
                    for g_ in gs:      # score accumulates |dL/dm|
                        g_.copy_(-g_.abs())
                if gs:
                    rms = torch.cat([g_.reshape(-1) for g_ in gs]).pow(2) \
                        .mean().sqrt().clamp_min(1e-30)
                    for g_ in gs:
                        g_.div_(rms).clamp_(-10.0, 10.0)
        opt.step()
        with torch.no_grad():
            if a.budget_rate > 0:
                # 1) restore exactly the current top-Bk set (the optimizer
                # step moved scores across 0); 2) every snap_every steps the
                # exact check ON THAT SET (the full fitting set's worst kind
                # at the hard masks) decides shrink / grow until the next
                # check; 3) the budget for the next step
                allv = torch.cat(
                    [tauD[li] for li in tauD]
                    + ([tauG[li] for li in tauG] if a.gate_train else [])
                    + [tauP[li] for li in tauP]
                    + [tauW[li][circ.wsE[li]["act"].bool()] for li in tauW])
                Bk = max(1, int(B_cur))
                srt = allv.sort(descending=True).values
                # exactly the top Bk entries > 0 (Bk >= all: every entry
                # kept; without this shift a large single SGD step drops
                # an edge whatever the budget)
                thr = (0.5 * (srt[Bk - 1] + srt[Bk]) if Bk < allv.numel()
                       else srt[-1] - 1e-3)
                gids = ({id(t_) for t_ in tauG.values()}
                        if not a.gate_train else set())
                for p_ in params:
                    if id(p_) not in gids:
                        p_.sub_(thr)
                if s % a.snap_every == 0:
                    circ.mode = "plain"
                    circ.fixC = circ.fixA = circ.fixN = None
                    bud_ok = full_crit() <= target * (1 - a.snap_margin)
                    circ.fixC, circ.fixA, circ.fixN = fixed
                    circ.mode = "mask"
                if bud_ok:
                    B_cur *= 1 - a.budget_rate
                else:
                    B_cur = min(n_tot_, B_cur * (1 + a.budget_rate))
            else:
                for p_ in params:
                    p_.clamp_(-1.0, 1.0)
        circ.mode = "plain"
        circ.fixC = circ.fixA = circ.fixN = None
        if s % a.snap_every == 0 or s == a.steps - 1:
            nd, nw = counts()
            if snap is None or nd + nw < snap[0]:
                cs = full_crit()
                if cs <= target * (1 - a.snap_margin):
                    snap = (nd + nw, [p.detach().clone() for p in params], s)
        if s % a.snap_every == 0 or s == a.steps - 1:
            nd, nw = counts()
            traj.append({"step": s, "P": float(P), "pen": kk > 0,
                         "k": kk, "worst": float(Lg.max()),
                         "gate": sum(int((tauG[li] > 0).sum())
                                     for li in tauG),
                         "drive_gate": nd, "ws": nw,
                         "snap": None if snap is None else snap[0]})
        if s % 50 == 0 or s == a.steps - 1:
            nd, nw = counts()
            log(f"[{task} edges] step {s} power mean {float(P):.3f} drive "
                f"{nd} ws {nw} snap {None if snap is None else snap[0]} "
                f"({time.time()-t1:.0f}s)")
    if snap is not None:
        with torch.no_grad():
            for p_, v in zip(params, snap[1]):
                p_.copy_(v)
    else:
        with torch.no_grad():
            for p_ in params:
                p_.fill_(1.0)
    snap_n = None if snap is None else snap[0]
    pol = edge_polish(a.polish_secs) if a.polish_secs > 0 else None
    nd, nw = counts()
    cfin = full_crit()
    res = {"traj": traj, "snap_n": snap_n, "polish": pol,"task": task, "target": target, "node_n": int(F_["n"]),
           "active_drive": n_act_d, "active_ws": n_act_w,
           "kept_drive": nd, "kept_ws": nw, "train_worst_group": cfin,
           "snap_step": None if snap is None else snap[2],
           "args": vars(a),
           "active_gate": n_act_g,
           "active_push": n_act_p,
           "kept_push": sum(int((tauP[li] > 0).sum()) for li in tauP),
           "kept_gate": sum(int((tauG[li] > 0).sum()) for li in tauG),
           "kept_drive_only": sum(int((tauD[li] > 0).sum()) for li in tauD),
           "push_masked": bool(pact),
           "kept_drive_per_layer": {li: int((tauD[li] > 0).sum())
                                    for li in tauD},
           "kept_gate_per_layer": {li: int((tauG[li] > 0).sum())
                                   for li in tauG},
           "kept_ws_per_layer": {li: int(((tauW[li] > 0)
                                          & circ.wsE[li]["act"]).sum())
                                 for li in tauW}}
    if a.heldout:
        base = task
        sets = {}
        for line in open(a.heldout):
            r = json.loads(line)
            if r["task"] != base:
                continue
            ids = r["ids"] if r["ids"][:1] == [eot] else [eot] + r["ids"]
            sets.setdefault(r.get("group", "all"), []).append(
                (ids[-256:], r["right"], r["wrong"]))
        out = {}
        for g, its in sets.items():
            circ.mode = "plain"
            with torch.no_grad():
                dm = CL.logit_diff(model, circ, its)
            set_masks(hard=True)
            circ.fixC, circ.fixA, circ.fixN = fixed
            circ.mode = "mask"
            circ._cur = circ.masks()
            with torch.no_grad():
                dcir = CL.logit_diff(model, circ, its)
            circ.mode = "plain"
            circ.fixC = circ.fixA = circ.fixN = None
            out[g] = {"n": len(its),
                      "model_acc": float((dm > 0).float().mean()),
                      "circuit_acc": float((dcir > 0).float().mean()),
                      "circuit_loss": float(F.softplus(-dcir).mean())}
        res["heldout"] = out
    json.dump(res, open(os.path.join(a.out, f"{a.tag}_{task}_edges.json"),
                        "w"), indent=1)
    torch.save({"tauG": {li: t.detach().cpu() for li, t in tauG.items()},
                "gact": {li: (x.cpu(), y.cpu()) for li, (x, y)
                         in gact.items()},
                "tauD": {li: t.detach().cpu() for li, t in tauD.items()},
                "dact": {li: (x.cpu(), y.cpu()) for li, (x, y)
                         in dact.items()},
                "tauW": {li: t.detach().cpu() for li, t in tauW.items()},
                "tauP": {li: t.detach().cpu() for li, t in tauP.items()},
                "pact": {li: (x.cpu(), y.cpu()) for li, (x, y)
                         in pact.items()}},
               os.path.join(a.out, f"{a.tag}_{task}_edges.pt"))
    log(f"[{task} edges] kept drive {nd} of {n_act_d}, workspace {nw} of "
        f"{n_act_w}; train worst group {cfin:.3f} (target {target:.3f})")


if __name__ == "__main__":
    main()
