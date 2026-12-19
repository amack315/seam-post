"""Calibration means of a SEAM checkpoint, as circuit_run.py computes them
when <out>/<tag>_means.pt is missing (200 x T-token windows of --train at
random offsets, seed 777): the per-neuron means a pruned neuron is set to,
the stream features' means, and the neuron masses that name the hubs. The
pipeline's SEAM means (codefinal_means.pt) were made with --train = the
simple-python-synth train.bin that setup_box.sh builds.

    python calib_seam.py --ckpt CKPT --train train.bin --out means.pt
    python calib_seam.py --compare a.pt b.pt   # relative difference per tensor
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", ".."))  # the tree root (seam/)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--train", help="uint16 token file (setup_box.sh's "
                    "simple-python-synth train.bin)")
    ap.add_argument("--n-cal", type=int, default=200)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        A, B = (torch.load(p, map_location="cpu") for p in a.compare)
        for k in A:
            x, y = A[k], B.get(k)
            if isinstance(x, (list, tuple)):
                pairs = list(zip(x, y))
            else:
                pairs = [(x, y)]
            for i, (u, v) in enumerate(pairs):
                if torch.is_tensor(u) and torch.is_tensor(v) and u.shape == v.shape and u.is_floating_point():
                    d = (u.float() - v.float()).norm() / u.float().norm().clamp_min(1e-12)
                    print(f"{k}[{i}] {tuple(u.shape)} rel diff {d:.4f}")
                elif torch.is_tensor(u):
                    print(f"{k}[{i}] shapes {tuple(u.shape)} vs {None if v is None else tuple(v.shape)}")
        return
    import circuit_lib as CL
    from train.eval_ckpt import load
    model, ck = load(a.ckpt, trim=True)
    for p in model.parameters():
        p.requires_grad_(False)
    circ = CL.Circ(model, ws_mode="a", ablate="zero")
    XY = CL.token_set(a.train, a.n_cal, T=model.cfg.T, random_offsets=True, seed=777)
    circ.calibrate(XY)
    circ.save_means(a.out)
    print(f"calibration {circ.npos} pos, site match {circ.match[0]}/{circ.match[1]} -> {a.out}")


if __name__ == "__main__":
    main()
