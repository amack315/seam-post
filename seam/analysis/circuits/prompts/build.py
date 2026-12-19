"""Build and check the varied prompts of the task modules in variants/ (README.md has
the rules). The result is published as the Hugging Face dataset aemack/seam-circuit-tasks.

    python build.py \
        --task-file originals.jsonl --out-dir OUT [--tasks a,b] [--check-only]

originals.jsonl: the 32 released prompts per task (originals/tasks.jsonl of the dataset).

For each module variants/<task>.py (or the --tasks named): runs make(), adds
the 32 originals to the fitting side (groups orig_<answer>), encodes,
cuts every prompt to its last 255 tokens, CHECKS (below), and writes
OUT/fitting.jsonl (task "<task>", idx renumbered, with group / label /
value) and OUT/heldout.jsonl (task "<task>", idx = label), plus
OUT/full_<task>.md (every prompt decoded, grouped) and OUT/summary.md.

CHECKS (an ERROR stops the task from being written; a WARNING is printed):
  ERROR  a field missing; side not fit / heldout; right / wrong not the
         task's answer pair (a variant with a "role" field, for tasks
         whose answer is itself varied, needs only right != wrong, and
         balance is counted by role); a label used twice; the same text on both
         sides or twice on one side; a value used on both sides;
         a value whose variants all have the same answer (a circuit
         biased toward that answer would pass every prompt with that
         value: a flaw an earlier var_swap set had); a side whose answers
         are less than 30% one way; a fitting group under 8 prompts; a
         held-out group under 8 prompts.
  WARNING a prompt longer than 255 tokens (its start is cut); held-out
         sizes outside the fitting sizes' range; a held-out group kind
         that has no fitting group of the same name.
"""
from __future__ import annotations

import argparse
import collections
import glob
import importlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))   # the seam/ tree

FIELDS = ("side", "group", "text", "right", "wrong", "label", "value")


def check(task, rows, vs, enc):
    err, warn = [], []
    pair = {rows[0]["right"], rows[0]["wrong"]}
    labels, texts = set(), {}
    for v in vs:
        miss = [f for f in FIELDS if f not in v]
        if miss:
            err.append(f"{v.get('label')}: missing {miss}")
            continue
        if v["side"] not in ("fit", "heldout"):
            err.append(f"{v['label']}: side {v['side']!r}")
        if "role" in v:
            # a task whose answer is itself varied (var_swap: the names):
            # right / wrong are any two different single tokens, and the
            # balance is counted by role instead of by token
            if v["right"] == v["wrong"]:
                err.append(f"{v['label']}: right == wrong")
        elif {v["right"], v["wrong"]} != pair:
            err.append(f"{v['label']}: answers not the task's pair")
        if v["label"] in labels:
            err.append(f"label used twice: {v['label']}")
        labels.add(v["label"])
        key = v["text"]
        if key in texts:
            err.append(f"same text twice: {v['label']} / {texts[key]}")
        texts[key] = v["label"]
    if err:
        return err, warn
    orig = {r["text"] for r in rows}
    for v in vs:
        if v["text"] in orig:
            err.append(f"{v['label']}: identical to an original prompt")
    vals = collections.defaultdict(set)
    for v in vs:
        vals[v["side"]].add(str(v["value"]))
    both = vals["fit"] & vals["heldout"]
    if both:
        err.append(f"values on both sides: {sorted(both)[:10]}")
    def ans(v):
        return v.get("role", v["right"])
    ans_of = collections.defaultdict(set)
    for v in vs:
        ans_of[(v["side"], str(v["value"]))].add(ans(v))
    one = [k for k, a in ans_of.items() if len(a) < 2]
    if one:
        err.append(f"values whose variants all have one answer: "
                   f"{sorted(one)[:10]}")
    for side in ("fit", "heldout"):
        sv = [v for v in vs if v["side"] == side]
        if side == "fit" and not any("role" in v for v in sv):
            sv = sv + [dict(right=r["right"]) for r in rows]
        if not sv:
            err.append(f"no {side} variants")
            continue
        c = collections.Counter(ans(v) for v in sv)
        if len(c) < 2 or min(c.values()) < 0.3 * len(sv):
            err.append(f"{side}: answers {dict(c)} (under 30% one way)")
        g = collections.Counter(v["group"] for v in vs if v["side"] == side)
        small = {k: n for k, n in g.items() if n < 8}
        if small:
            err.append(f"{side} groups under 8 prompts: {small}")
    gf = {v["group"] for v in vs if v["side"] == "fit"}
    gh = {v["group"] for v in vs if v["side"] == "heldout"}
    if gh - gf:
        warn.append(f"held-out groups with no fitting group: {sorted(gh - gf)}")
    sz = collections.defaultdict(list)
    for v in vs:
        if v.get("size") is not None:
            sz[v["side"]].append(float(v["size"]))
    if sz["fit"] and sz["heldout"] and (
            min(sz["heldout"]) < min(sz["fit"])
            or max(sz["heldout"]) > max(sz["fit"])):
        warn.append(f"held-out sizes {min(sz['heldout'])}..{max(sz['heldout'])}"
                    f" outside fitting {min(sz['fit'])}..{max(sz['fit'])}")
    long_ = sum(len(enc.encode(v["text"], allowed_special="all")) > 255
                for v in vs)
    if long_:
        warn.append(f"{long_} prompts over 255 tokens (start cut)")
    return err, warn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    from train import tokenizers
    enc = tokenizers.get("tinypython_2k")

    def tok1(s):
        t = enc.encode(s)
        return t[0] if len(t) == 1 else None
    mods = sorted(os.path.basename(p)[:-3] for p in
                  glob.glob(os.path.join(HERE, "variants", "*.py"))
                  if not p.endswith("__init__.py"))
    if a.tasks:
        mods = [m for m in mods if m in a.tasks.split(",")]
    allrows = [json.loads(x) for x in open(a.task_file)]
    os.makedirs(a.out_dir, exist_ok=True)
    fit_f = open(os.path.join(a.out_dir, "fitting.jsonl"), "w")
    held_f = open(os.path.join(a.out_dir, "heldout.jsonl"), "w")
    summ = ["# Varied prompts, summary\n"]
    bad = 0
    for m in mods:
        mod = importlib.import_module(f"variants.{m}")
        rows = [dict(r, text=enc.decode(r["ids"])) for r in allrows
                if r["task"] == mod.TASK]
        vs = mod.make(rows, enc, tok1)
        err, warn = check(mod.TASK, rows, vs, enc)
        print(f"== {mod.TASK}: {len(vs)} variants, {len(err)} errors, "
              f"{len(warn)} warnings")
        for e in err[:20]:
            print("  ERROR", e)
        for w in warn:
            print("  WARNING", w)
        if err:
            bad += 1
            continue
        if a.check_only:
            continue
        recs = [dict(side="fit", group="orig_" + r["right_str"].strip(),
                     text=r["text"], right=r["right"], wrong=r["wrong"],
                     label=f"orig_{r['idx']}", value="orig") for r in rows]
        recs += vs
        md = [f"# {mod.TASK}: every prompt, decoded in full\n",
              "Fitting prompts first (the originals, then the fitting "
              "variants), then held-out variants. Each prompt ends where "
              "the model predicts the next token.\n"]
        k = 0
        for side in ("fit", "heldout"):
            grp = collections.defaultdict(list)
            for v in recs:
                if v["side"] == side:
                    grp[v["group"]].append(v)
            summ.append(f"\n## {mod.TASK} / {side}\n\n| group | prompts | "
                        "answers |\n|---|---|---|")
            for g in sorted(grp):
                c = collections.Counter(enc.decode([v["right"]])
                                        for v in grp[g])
                summ.append(f"| {g} | {len(grp[g])} | {dict(c)} |")
                md.append(f"\n## {side} / {g} ({len(grp[g])} prompts; "
                          f"answers {dict(c)})\n")
                for v in grp[g]:
                    ids = enc.encode(v["text"], allowed_special="all")[-255:]
                    md.append(f"\n### {v['label']}: right "
                              f"{enc.decode([v['right']])!r}, wrong "
                              f"{enc.decode([v['wrong']])!r}\n\n```python\n"
                              f"{enc.decode(ids)}\n```\n")
                    rec = {"group": v["group"], "ids": ids,
                           "right": v["right"], "wrong": v["wrong"],
                           "value": str(v["value"]),
                           "text": enc.decode(ids),
                           "right_str": enc.decode([v["right"]]),
                           "wrong_str": enc.decode([v["wrong"]])}
                    if side == "fit":
                        fit_f.write(json.dumps(dict(
                            rec, task=mod.TASK, idx=k,
                            label=v["label"])) + "\n")
                        k += 1
                    else:
                        held_f.write(json.dumps(dict(
                            rec, task=mod.TASK, idx=v["label"])) + "\n")
        open(os.path.join(a.out_dir, f"full_{mod.TASK}.md"), "w").write(
            "\n".join(md))
    open(os.path.join(a.out_dir, "summary.md"), "w").write("\n".join(summ))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
