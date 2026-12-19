"""Choices between the edge-search starts, for run_task.sh. A start "passes" when its final circuit's worst kind of
fitting prompt meets the target.

pick_best.py seam DIR START...   print "<start> <options>" of the smallest passing SEAM start (DIR/edge_<start>/
                                 *_edges.json; size = edges the search masks), with the options the extended removal
                                 must repeat so it ranks edges the same way. Nothing if none passes.
pick_best.py gpt PREFIX START... print "<start> <rank>" of the smallest passing transformer start (PREFIX_<start>.json;
                                 size = kept weight edges).
pick_best.py ref RESULT.json [CAP]  print the accuracy the first extended removal pass started from, if that pass
                                 ran to its time cap CAP (seconds, default 1800; a second pass is then due, with the
                                 allowance measured from the same start).
"""
import glob
import json
import os
import sys

CAP = 1800


def seam(d, starts):
    best = None
    for s in starts:
        j = glob.glob(os.path.join(d, f"edge_{s}", "*_edges.json"))
        if not j:
            continue
        r = json.load(open(j[0]))
        if r["train_worst_group"] > r["target"] + 1e-6:
            continue
        n = r["kept_drive"] + r["kept_ws"]
        if best is None or n < best[0]:
            best = (n, s)
    if best:
        budget = "--opt sgd --sgd-lr 1 --budget-rate 0.01 --gate-train 0"
        print(best[1], {"M": "", "S": budget, "A": budget + " --rank abs"}[best[1]])


def gpt(prefix, starts):
    best = None
    for s in starts:
        p = f"{prefix}_{s}.json"
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        if r["train_worst_kind"] <= r["target"] + 1e-9 and (best is None or r["kept"]["weight"] < best[0]):
            best = (r["kept"]["weight"], s, r["args"].get("rank", "signed"))
    if best:
        print(best[1], best[2])


def ref(path, cap=CAP):
    if not os.path.exists(path):
        return
    p = json.load(open(path)).get("polish") or {}
    v = p.get("val_stop") or {}
    if p.get("secs", 0) < cap - min(30, cap / 10):
        return
    if "ref_acc" in v:
        print(v["ref_acc"])
    elif v.get("trace"):
        print(v["trace"][0][2])


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "seam":
        seam(sys.argv[2], sys.argv[3:])
    elif mode == "gpt":
        gpt(sys.argv[2], sys.argv[3:])
    elif mode == "ref":
        ref(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else CAP)
