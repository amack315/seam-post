"""collate.py [--repo R | --local DIR] [--json table.json]: the final table from the pipeline's outputs, on Hugging
Face (run_task.sh with HF_REPO uploads <model>/<task>/) or in a local folder (run_task.sh's $OUT). Per model and task, the circuit is the smallest one passing the pass mark (worst
kind of fitting prompt's loss <= the target) among the edge-search starts and the extended removal passes; nodes,
edges and held-out accuracy all come from that one circuit.

EDGES are reported twice (../README.md, "Edge"):
  without identity links: transformers = kept weight edges; SEAM = gate + drive + push + workspace + attention source
      links + readout;
  with identity links: + links that carry a value forward unchanged with no weight (transformers: the residual
      stream; SEAM: a core feature kept at layers l and l+1, and an attention feature carried from l-1).
Held-out accuracy = mean over the kinds of held-out prompt; the full model's next to it.

FAITHFULNESS (the transformers' <model>/<task>/faithfulness.json, faithfulness.py): per close-up task, the number of
hand-written probes on which the node circuit answers differently from its full model.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

STARTS = ["M", "S", "A", "X", "X2"]
MODELS = ["seam", "wsparse", "csp"]


def seam_edges(X, E):
    """Total SEAM edges of edge-search result X, on the node search's edge counts E (per kind)."""
    E = dict(E)
    if X.get("kept_gate") is not None and X.get("active_gate"):
        E["gate"] = X["kept_gate"]
    E["a1"] = X.get("kept_drive_only", X["kept_drive"])
    if X.get("push_masked"):
        E["a2"] = X["kept_push"]
    return E["gate"] + E["a1"] + E["a2"] + E["attn"] + E["readout"] + X["kept_ws"]


def seam_task(d, task):
    import torch
    R = json.load(open(os.path.join(d, f"codefinal_{task}.json")))["runs"][-1]
    fC, fA, _ = torch.load(os.path.join(d, f"codefinal_{task}_fixed.pt"), map_location="cpu",
                           weights_only=False)["fixed"]
    core = sum(int(((fC[l] > 0) & (fC[l + 1] > 0)).sum()) for l in range(len(fC) - 1))
    carry = sum(int((fA[l - 1][(fA[l] > 0).nonzero()[:, 0]] > 0).sum()) for l in range(1, len(fA)))
    best = None
    for s in STARTS:
        j = os.path.join(d, f"edge_{s}", f"codefinal_{task}_edges.json")
        if not os.path.exists(j):
            continue
        X = json.load(open(j))
        if X["train_worst_group"] > X["target"] + 1e-6:
            continue
        tot = seam_edges(X, R["edges"])
        if best is None or tot < best[0]:
            best = (tot, s, X)
    tot, s, X = best
    h = X["heldout"]
    return {"nodes": R["n"], "edges": tot - carry, "ident": core + carry, "start": s,
            "held": sum(v["circuit_acc"] for v in h.values()) / len(h),
            "model": sum(v["model_acc"] for v in h.values()) / len(h)}


def heldout_acc(sets, key):
    accs = [v[key]["acc"] for g, v in sets.items() if g not in ("task prompts", "test split")]
    return sum(accs) / len(accs)


def gpt_task(d, model, task):
    best = None
    for s in STARTS:
        j = os.path.join(d, f"{model}_{task}_edges_{s}.json")
        if not os.path.exists(j):
            continue
        r = json.load(open(j))
        if r["train_worst_kind"] > r["target"] + 1e-9:
            continue
        if best is None or r["kept"]["weight"] < best[1]["kept"]["weight"]:
            best = (s, r)
    s, r = best
    return {"nodes": r["nodes"], "edges": r["kept"]["weight"], "ident": r["resid"], "start": s,
            "held": heldout_acc(r["sets"], "edge_circuit"), "model": heldout_acc(r["sets"], "model")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="aemack/seam-circuits")
    ap.add_argument("--local", default="", help="a local folder with <model>/<task>/ (run_task.sh's $OUT, or a "
                    "downloaded copy of the repo)")
    ap.add_argument("--json", default="", help="also write the table as JSON here")
    a = ap.parse_args()
    root = a.local
    if not root:
        from huggingface_hub import snapshot_download
        root = snapshot_download(a.repo, repo_type="dataset",
                                 allow_patterns=["*.json", "seam/*/codefinal_*_fixed.pt"])
    tasks = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "seam", "*")))
    rows, data = [], []
    for t in tasks:
        m = [seam_task(os.path.join(root, "seam", t), t),
             gpt_task(os.path.join(root, "wsparse", t), "wsparse", t),
             gpt_task(os.path.join(root, "csp", t), "csp", t)]
        rows.append((t, m))
        name = t.replace("_beeg3", "").replace("_beeg2", "").replace("_beeg", "")
        data.append({"task": name, "m": [{k: (round(x[k], 2) if k in ("held", "model") else x[k])
                                          for k in ("nodes", "edges", "ident", "held", "model")} for x in m]})
    print("| task | SEAM: nodes / edges / with identity (held-out, model) | weight-sparse | csp_yolo2 |")
    print("|---|---|---|---|")
    for t, m in rows:
        print(f"| {t} | " + " | ".join(
            f"{x['nodes']} / {x['edges']} / {x['edges'] + x['ident']} ({x['held']:.2f}, {x['model']:.2f}) "
            f"[{x['start']}]" for x in m) + " |")
    g = lambda v: math.exp(sum(map(math.log, v)) / len(v))
    print("| geometric mean | " + " | ".join(
        f"{g([m[i]['nodes'] for _, m in rows]):.0f} / {g([m[i]['edges'] for _, m in rows]):.0f} / "
        f"{g([m[i]['edges'] + m[i]['ident'] for _, m in rows]):.0f}" for i in range(3)) + " |")
    fewest = lambda f: sum(1 for _, m in rows if f(m[0]) < min(f(m[1]), f(m[2])))
    print(f"\nSEAM fewest nodes on {fewest(lambda x: x['nodes'])}/{len(rows)}, fewest edges on "
          f"{fewest(lambda x: x['edges'])}, fewest edges with identity links on "
          f"{fewest(lambda x: x['edges'] + x['ident'])}")
    F = {(m, t): json.load(open(p)) for m in MODELS[1:] for t in tasks
         for p in [os.path.join(root, m, t, "faithfulness.json")] if os.path.exists(p)}
    if F:
        print("\n| task | probes | " + " | ".join(f"{m}: node circuit disagrees with its model" for m in MODELS[1:])
              + " |\n|---|---|" + "---|" * len(MODELS[1:]))
        for t in tasks:
            fs = [F.get((m, t)) for m in MODELS[1:]]
            if any(fs):
                n = next(f["n_probes"] for f in fs if f)
                print(f"| {t} | {n} | " + " | ".join(f"{f['disagree']} ({f['n_nodes']} nodes)" if f else "-"
                                                     for f in fs) + " |")
    if a.json:
        json.dump(data, open(a.json, "w"))


if __name__ == "__main__":
    main()
