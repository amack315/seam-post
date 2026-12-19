"""The country sets, the curves, the two figures and the tables of the swap experiment (no GPU).

    python figures.py --in <dir with swap_<model>*.json> --out <dir>
    -> <out>/sets.json, <out>/swap_gpt2.png, <out>/swap_wsparse.png, <out>/results.md

INPUT: swap.py sweep outputs, several files per model allowed (processes that shared the countries: swap_seam_0.json,
swap_seam_1.json, ...); each country is taken from the first file that has it.

COUNTRY SETS, from each model's starting numbers alone (the base in the sweep files), before any edit:
  SEAM vs GPT-2 small       every country both models know.
  SEAM vs weight-sparse     matched pairs by starting strength. Strength = the mean over the 3 picking phrasings of
                            log(p / (1 - p)), p the right capital's whole-answer share among the 71 (clipped to
                            [1e-6, 1 - 1e-6]). All (SEAM country, weight-sparse country) pairs, both known, are taken
                            greedily from the smallest difference in strength, each country used once, and kept if
                            the difference is at most CALIPER (0.5).
CURVES, per comparison, model and K (swaps per country), means over the comparison's countries; a country with fewer
than K kept swaps contributes its last point:
  new       the new capital's accuracy on the 8 unseen phrasings (the x axis)
  others    the change in accuracy on the other 70 capitals (first unseen phrasing each), points
  facts     the change in accuracy on the country's facts known to both models of the comparison (SEAM vs GPT-2)
            or to the model itself (SEAM vs weight-sparse), 4 unseen phrasings each; mean over facts
  copy old  the change in accuracy on copying the old capital (4 unseen phrasings), points
  (table only) old capital, no-name (new capital through the demonym), target country (change, only where the
            model knows it), copy new, reverse (changes), text about the country (loss rise, nats per token)
95% intervals: 2,000 bootstrap resamples over countries (facts: over facts), percentiles 2.5 and 97.5.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import zlib

import numpy as np

NAME = {"seam": "SEAM", "gpt2": "GPT-2 small", "wsparse": "weight-sparse"}
COLOR = {"seam": "#257de0", "gpt2": "#00b894", "wsparse": "#f47230"}       # validated categorical palette
MARK = {"seam": "o", "gpt2": "^", "wsparse": "s"}
INK, MUTED, GRID = "#1f2328", "#6e7781", "#e8e8e8"
CALIPER = 0.5
COMPARISONS = {"gpt2": ("seam", "gpt2"), "wsparse": ("seam", "wsparse")}
TITLES = {"gpt2": "SEAM vs GPT-2 small ({n} countries both know)", "wsparse": "SEAM vs weight-sparse ({n} matched pairs)"}
KS = [0, 1, 2, 4, 8, 16, 32, 64, 128]


def load(inp, m):
    fs = sorted(glob.glob(os.path.join(inp, f"swap_{m}*.json")))
    if not fs:
        raise SystemExit(f"no swap_{m}*.json in {inp}")
    out, R = None, {}
    for f in fs:
        d = json.load(open(f))
        out = out or d
        for r in d.get("results", []):
            R.setdefault(r["country"], r)
    out["results"] = R
    missing = [c for c in out["known"] if c not in R]
    if missing:
        print(f"WARNING {NAME[m]}: known but not swept, left out of the country sets: {missing}")
    return out


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def make_sets(D):
    S = {m: {c: float(np.mean(logit(np.array(D[m]["base"][c]["pn_sel"])))) for c in D[m]["known"]
             if c in D[m]["results"]} for m in D}
    shared = [c for c in D["seam"]["countries"] if c in S["seam"] and c in S["gpt2"]]
    cand = sorted((abs(S["seam"][a] - S["wsparse"][b]), a, b) for a in S["seam"] for b in S["wsparse"])
    ua, ub, pairs = set(), set(), []
    for d, x, y in cand:
        if d <= CALIPER and x not in ua and y not in ub:
            pairs.append((x, y, round(S["seam"][x], 3), round(S["wsparse"][y], 3)))
            ua.add(x), ub.add(y)
    return dict(caliper=CALIPER, known={m: D[m]["known"] for m in D},
                strength={m: {c: round(v, 3) for c, v in S[m].items()} for m in S},
                gpt2={"seam": shared, "gpt2": shared},
                wsparse={"seam": [p[0] for p in pairs], "wsparse": [p[1] for p in pairs], "pairs": pairs})


def boot(x, key, n=2000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float(x.mean()) if len(x) else float("nan")
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    d = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def _at(r, k):
    cu = {int(x): v for x, v in r["cuts"].items()}
    return cu[k] if k in cu else cu[max(cu)]


def rows(d, cs, facts, key):
    R = d["results"]
    out = []
    for k in KS:
        v = {q: [] for q in ("new", "old", "nn", "tgt", "oth", "fact", "cold", "cnew", "rev", "txt")}
        for c in cs:
            r = R[c]
            x, b = _at(r, k), r["cuts"]["0"]
            v["new"].append(np.mean(x["acc_new_new"]))
            v["old"].append(np.mean(x["acc_old_new"]))
            v["nn"].append(np.mean(x["acc_new_nn"]))
            if r["target_known"]:
                v["tgt"].append(np.mean(x["acc_tgt"]) - np.mean(b["acc_tgt"]))
            v["oth"].append(x["others"] - b["others"])
            v["fact"] += [np.mean(x["facts"][a]["acc"]) - np.mean(b["facts"][a]["acc"]) for a in facts.get(c, [])]
            v["cold"].append(np.mean(x["acc_copy_old"]) - np.mean(b["acc_copy_old"]))
            v["cnew"].append(np.mean(x["acc_copy_new"]) - np.mean(b["acc_copy_new"]))
            v["rev"].append(np.mean(x["acc_rev"]) - np.mean(b["acc_rev"]))
            if not np.isnan(x["text_c"]):
                v["txt"].append(x["text_c"])
        row = dict(k=k)
        for q, xs in v.items():
            row[q] = float(np.mean(xs)) if xs else float("nan")
            row[q + "_ci"] = boot(xs, f"{key}/{k}/{q}")
        out.append(row)
    return out


def _ax(ax, xlabel, ylabel):
    ax.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9cdd1")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel(xlabel, color=INK, fontsize=10)
    ax.set_ylabel(ylabel, color=INK, fontsize=10)      # rotated 90 degrees: a "\u2192" in it points up


def panel(ax, C, models, yk, ylabel):
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    for j, m in enumerate(models):
        rr = C[m]
        x = np.array([100 * r["new"] for r in rr])
        y = np.array([100 * r[yk] for r in rr])
        xe = np.array([[100 * (r["new"] - r["new_ci"][0]), 100 * (r["new_ci"][1] - r["new"])] for r in rr]).T
        ye = np.array([[100 * (r[yk] - r[yk + "_ci"][0]), 100 * (r[yk + "_ci"][1] - r[yk])] for r in rr]).T
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="none", ecolor=COLOR[m], alpha=0.25, lw=1, zorder=2)
        ax.plot(x, y, color=COLOR[m], lw=2, zorder=3)
        ax.plot(x, y, MARK[m], color=COLOR[m], ms=5.5, mec="white", mew=1.1, zorder=4, label=NAME[m])
        for xi, yi, r in zip(x, y, rr):
            if r["k"] in (1, 8, 32, 128):
                ax.annotate(str(r["k"]), (xi, yi), xytext=(4, 5 if j == 0 else -11), textcoords="offset points",
                            fontsize=7.5, color=MUTED)
    _ax(ax, "accuracy on the NEW capital, % (unseen phrasings)    \u2192 better", ylabel + "\n\u2192 better (0 = no damage)")
    ax.set_xlim(-3, 103)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    better(ax)


def better(ax):
    """Mark the ideal corner (the axis labels say which way is better)."""
    ax.annotate("ideal", xy=(0.985, 0.985), xycoords="axes fraction", ha="right", va="top", fontsize=8.5,
                color=MUTED, fontstyle="italic")


def figure(C, models, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, axs = plt.subplots(1, 3, figsize=(18, 4.8), dpi=160)
    panel(axs[0], C, models, "oth", "change on the other 70 capitals, points")
    panel(axs[1], C, models, "fact", "change on the country's other facts, points")
    panel(axs[2], C, models, "cold", "change on copying the OLD capital from context, points")
    axs[0].set_title(title + ": the other capitals", fontsize=10, color=INK, loc="left")
    axs[1].set_title("The same country's other facts", fontsize=10, color=INK, loc="left")
    axs[2].set_title("Can it still say the old capital?", fontsize=10, color=INK, loc="left")
    f.text(0.01, 0.005, "Numbers: last-hop edges swapped per country (old capital's score <-> new capital's score). "
           "Bars: 95% intervals over countries (facts: over facts). Better is right (more answers moved to the new "
           "capital) and up (0 = no damage); the ideal is the top-right corner.", fontsize=7.5, color=MUTED)
    f.tight_layout(rect=(0, 0.02, 1, 1))
    f.savefig(path)
    plt.close(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = {m: load(a.inp, m) for m in NAME}
    sets = make_sets(D)
    json.dump(sets, open(os.path.join(a.out, "sets.json"), "w"), indent=1)
    md = ["# Swapping one country's capital for another's by moving last-hop edges: the numbers", "",
          "Means over countries; accuracies in %, changes in points. New / old: the new and the old capital on the 8 "
          "unseen phrasings. No-name: the new capital through the demonym (4 phrasings). Target: the change on the "
          "country whose capital is the new one (where the model knows it). Others: the other 70 capitals. Facts: "
          "the country's facts known to the model(s), unseen phrasings. Copy old / new: copying the old / new capital "
          "from context. Reverse: \"<capital> is the capital of\". Text: loss rise on text about the country, nats "
          "per token.", ""]
    for comp, models in COMPARISONS.items():
        cs = {m: sets[comp][m] for m in models}
        if comp == "gpt2":
            both = {c: [x for x in D["seam"]["known_facts"].get(c, []) if x in D["gpt2"]["known_facts"].get(c, [])]
                    for c in cs["seam"]}
            facts = {m: both for m in models}
        else:
            facts = {m: D[m]["known_facts"] for m in models}
        C = {m: rows(D[m], cs[m], facts[m], f"swap/{comp}/{m}") for m in models}
        n = len(cs[models[0]])
        title = TITLES[comp].format(n=n)
        figure(C, models, title, os.path.join(a.out, f"swap_{comp}.png"))
        md += [f"## {title}", ""] + [f"{NAME[m]}: {', '.join(cs[m])}.  " for m in models] + [
            "", "| model | K | new | old | no-name new | target | others | facts | copy old | copy new | reverse | "
            "text |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in models:
            for r in C[m]:
                md.append(f"| {NAME[m]} | {r['k']} | {100 * r['new']:.0f} | {100 * r['old']:.0f} | {100 * r['nn']:.0f}"
                          f" | {100 * r['tgt']:+.1f} | {100 * r['oth']:+.1f} | {100 * r['fact']:+.1f} | "
                          f"{100 * r['cold']:+.1f} | {100 * r['cnew']:+.1f} | {100 * r['rev']:+.1f} | {r['txt']:+.4f} |")
        md.append("")
    open(os.path.join(a.out, "results.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
