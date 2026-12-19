"""Checks of frozen normalisation in the circuit machinery (frozen_norm.py;
analysis only).

    python check_frozen_norm.py \
        --ckpt CKPT --means codefinal_means.pt --task-file fit.jsonl \
        --task if_ternary_beeg [--fixed circuit_fixed.pt] [--n 64]

1. Every mask 1, ablate "zero", frozen: the logit difference must equal the
   plain model's (the replayed factors are the ones the pass computes
   anyway; differences = the eager / fused gap only).
2. With --fixed (a circuit_run.py _fixed.pt): the circuit's mean logit
   difference and accuracy under "const", "zero" and "zero" + frozen, next
   to the model's. Also the timing of one masked forward per rule.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", ".."))  # the tree root (seam/)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

import circuit_lib as CL  # noqa: E402
from circuit_run import run_masked, task_file_items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--means", required=True)
    ap.add_argument("--task-file", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--fixed", default="")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    from train.eval_ckpt import load
    model, _ = load(a.ckpt, trim=True)
    for p in model.parameters():
        p.requires_grad_(False)
    items = task_file_items(a.task_file, a.task, 2047)[:a.n]
    res = {}
    for rule, fz in (("const", False), ("zero", False), ("zero", True)):
        circ = CL.Circ(model, ws_mode="a", ablate=rule)
        circ.load_means(a.means)
        circ.freeze_norm = fz
        circ.mode = "plain"
        with torch.no_grad():
            d0 = CL.logit_diff(model, circ, items)
        circ.mode = "collect"
        with torch.no_grad():
            CL.logit_diff(model, circ, items)
        circ.mode = "plain"
        ones = (torch.ones_like(circ.muC), torch.ones_like(circ.muA),
                torch.ones_like(circ.muN))
        d1 = run_masked(model, circ, items, ones)
        name = rule + ("+frozen" if fz else "")
        r = {"model_mean_d": float(d0.mean()),
             "ones_vs_model_maxabs": float((d1 - d0).abs().max())}
        if a.fixed:
            fx = tuple(x.cuda() for x in torch.load(a.fixed)["fixed"])
            torch.cuda.synchronize()
            t0 = time.time()
            dc = run_masked(model, circ, items, fx)
            torch.cuda.synchronize()
            r.update(circuit_mean_d=float(dc.mean()),
                     circuit_acc=float((dc > 0).float().mean()),
                     circuit_loss=float(torch.nn.functional.softplus(-dc).mean()),
                     secs=round(time.time() - t0, 2))
        res[name] = r
        print(name, {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in r.items()}, flush=True)
        del circ
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
