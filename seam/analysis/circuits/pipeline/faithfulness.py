"""faithfulness.py: does a transformer's node circuit give the same answers as its full model on hand-written prompts
whose code structures none of the task's kinds of prompt contain? (README, "Limits"; the probes of five tasks are
on Hugging Face, aemack/seam-circuits closeup/<task>/probes.json: name, set, text, right, wrong.)

    python faithfulness.py --model wsparse --ckpt CK/wsparse/final --task var_swap_beeg \
        --dir OUT/wsparse/var_swap_beeg --probes probes.json

Reads the job's node-search result (<dir>/<tag>_<task>.json: the circuit the edge search starts from, i.e. the run
of size best.n) and its channel means (<dir>/<tag>_means_gpt[_docs].pt), runs every probe through the full model
and through the circuit (every other node held at its mean, as in the search), and writes <dir>/faithfulness.json:
per probe the margins (right minus wrong logit) of model and circuit, and the number of probes on which the two
answer differently (signs differ). The circuit is compared with the model's own answer, not the right one: a faithful
circuit also makes the model's mistakes.
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "search"))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))   # seam/

import circuit_gpt as CG  # noqa: E402


def node_circuit(R, ad):
    """keep [N] float of the node circuit the edge search starts from."""
    run = [x for x in R["runs"] if "circuit" in x and x["n"] == R["best"]["n"]][0]
    slc = {name: (o, n) for name, _, _, o, n in ad.loc_slices()}
    keep = torch.zeros(ad.N, device=ad.dev)
    for name, idx in run["circuit"].items():
        if idx:
            keep[slc[name][0] + torch.tensor(idx, device=ad.dev)] = 1
    assert int(keep.sum()) == run["n"]
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["wsparse", "csp"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default=None, help="file name prefix of the search's outputs (default: --model)")
    ap.add_argument("--task", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    tag = a.tag or a.model
    from train import tokenizers
    model, _ = CG.load_model(a.model, a.ckpt, a.device)
    ad = CG.GPTAdapter(model, a.model)
    R = json.load(open(os.path.join(a.dir, f"{tag}_{a.task}.json")))
    eot_prefix = bool(R["args"]["eot_prefix"])
    means = os.path.join(a.dir, f"{tag}_means_gpt{'_docs' if R['cal'] == 'docs' else ''}.pt")
    mu = torch.load(means)["mu"].to(ad.dev)
    keep = node_circuit(R, ad)
    enc, eot = tokenizers.get("tinypython_2k"), 2047
    P = json.load(open(a.probes))
    items = []
    for p in P:
        ids = enc.encode(p["text"], allowed_special="all")
        r, w = enc.encode(p["right"]), enc.encode(p["wrong"])
        assert len(r) == 1 and len(w) == 1, p["name"]
        items.append(((([eot] if eot_prefix else []) + ids)[-ad.T:], r[0], w[0]))
    Tp = max(len(it[0]) for it in items)
    with torch.no_grad():
        dm = CG.logit_diff(ad, items, Tp, None, 32).tolist()
        dc = CG.logit_diff(ad, items, Tp, ad.mask_hook(keep, mu), 32).tolist()
    out = {"model": a.model, "task": a.task, "n_nodes": int(keep.sum()), "n_probes": len(P),
           "disagree": sum((x > 0) != (y > 0) for x, y in zip(dm, dc)),
           "model_acc": sum(x > 0 for x in dm) / len(P), "circuit_acc": sum(y > 0 for y in dc) / len(P),
           "probes": [{"name": p["name"], "set": p["set"], "model_margin": x, "circuit_margin": y}
                      for p, x, y in zip(P, dm, dc)]}
    json.dump(out, open(os.path.join(a.dir, "faithfulness.json"), "w"), indent=1)
    print(f"{a.model} {a.task}: circuit ({out['n_nodes']} nodes) disagrees with the model on {out['disagree']} of "
          f"{len(P)} probes (model acc {out['model_acc']:.2f}, circuit acc {out['circuit_acc']:.2f})")


if __name__ == "__main__":
    main()
