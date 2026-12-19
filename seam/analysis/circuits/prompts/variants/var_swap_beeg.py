"""var_swap: complete the swap `A, B = B,` with ` A` (see
README_var_swap_beeg.md).

The 32 originals end in two lines, the same snippet in both halves of a
pair:
    idx < 16:   # swap x and y   /   x, y = y,     -> ` x`
    idx >= 16:  # swap y and x   /   y, x = x,     -> ` y`
The pair differs ONLY in the order of the two names, in the comment and
in the line together. The rule: the answer is the first name of the
line, the one the right-hand side has not yet written.

Shortcuts the originals allow and the groups that break them:
  * "the first name of the comment" (always the answer in the
    originals): comment order reversed (`*_rev`) or comment dropped
    (`*_none`);
  * "the name just before the swap line is the wrong one" (the comment's
    second name): true in the originals, false in `*_rev` (there it is
    the answer), absent in `*_none`;
  * "the answer is x / y / alphabetically first / the usual first name of
    a pair": the names renamed (`names_*`) to 44 pairs of single-token
    names, each pair used in BOTH halves, so each name is the answer in
    half of its prompts and the wrong token in the other half.

Two parts:
  xy_*     answers stay ` x` / ` y` (the task's pair). Always produced.
  names_*  x and y renamed: the answer is a new name. Every variant
           carries `role` ("x" / "y": which original name the answer
           stands for); build.py checks such variants for right !=
           wrong and counts the balance by role. On by default
           (SEAM_AUG3_VARSWAP_RENAME=0: the xy_* groups only).

Renaming: x and y are replaced as whole words EVERYWHERE in the snippet
(three snippets use them before the swap: `def unite(x, y)`,
`x, y = x + x_vel, ...`, `def union_sets(self, x, y)`, where they are the
swapped variables). A name pair is skipped for a snippet when either new
name already occurs there as a whole word (a clash, or an earlier line
that could be copied: e.g. `a, b = b, a` in four snippets).

Splits (ABBA after sorting, so both sides hold the shortest and the
longest): xy_* by snippet (source pair i / i+16), sorted by token length
(size = the original's token count); names_* by name pair, sorted by
combined length (size = characters). Both kinds of size live on both
sides, so the checker's pooled range check is still meaningful.
"""
from __future__ import annotations

import os
import re

TASK = "var_swap_beeg"
RENAME = os.environ.get("SEAM_AUG3_VARSWAP_RENAME", "1") == "1"

# (name in the x role, name in the y role); all single tokens with a
# leading space, no keyword / builtin, 88 distinct names. Several pairs
# have the roles against alphabetical or idiomatic order (d/c, h/g, w/k,
# q/p, v/u, r/l, lo/hi, col/row, second/first, end/start, ...).
PAIRS = [("a", "b"), ("d", "c"), ("e", "f"), ("h", "g"), ("i", "j"),
         ("w", "k"), ("m", "n"), ("q", "p"), ("s", "t"), ("v", "u"),
         ("r", "l"), ("o", "z"),
         ("lo", "hi"), ("dx", "dy"), ("key", "val"), ("col", "row"),
         ("left", "right"), ("second", "first"), ("prev", "curr"),
         ("cur", "new"), ("end", "start"), ("low", "top"),
         ("width", "height"), ("parent", "child"), ("node", "edge"),
         ("source", "target"), ("word", "line"), ("char", "name"),
         ("value", "item"), ("pos", "index"), ("result", "res"),
         ("out", "data"), ("path", "file"), ("size", "step"),
         ("last", "current"), ("score", "point"), ("base", "cost"),
         ("grid", "board"), ("tree", "graph"), ("count", "total"),
         ("num", "two"), ("best", "temp"), ("root", "dest"),
         ("dp", "cell")]
LONG = 8            # combined characters: a pair this long or longer is "long"
COMMENTS = ("same", "rev", "none")
TAIL = re.compile(r"\n([ \t]*)# swap (x|y) and (x|y)\n([ \t]*)(x|y), (x|y) = (x|y),$")


def abba(xs):
    """Sorted list -> (fit, held-out), pattern A B B A A B B A ..."""
    fit = [x for k, x in enumerate(xs) if k % 4 in (0, 3)]
    out = [x for k, x in enumerate(xs) if k % 4 in (1, 2)]
    return fit, out


def tail(ind_c, ind_l, a, b, kind):
    """Last lines: optional comment, then `a, b = b,` (answer a)."""
    com = {"same": f"\n{ind_c}# swap {a} and {b}",
           "rev": f"\n{ind_c}# swap {b} and {a}",
           "none": ""}[kind]
    return f"{com}\n{ind_l}{a}, {b} = {b},"


def make(rows, enc, tok1):
    src = {}
    for r in rows:
        m = TAIL.search(r["text"])
        a, b = m.group(5), m.group(6)
        assert a == r["right_str"].strip() and b == r["wrong_str"].strip()
        assert m.group(2) == a and m.group(3) == b and m.group(7) == b
        src[r["idx"]] = dict(r, head=r["text"][:m.start()], ind_c=m.group(1),
                             ind_l=m.group(4), a=a, b=b)
    pairs_of_src = sorted(range(16), key=lambda s: (len(src[s]["ids"]), s))
    s_fit, s_out = abba(pairs_of_src)
    res = []
    # answers stay x / y: the comment reversed or dropped
    for side, ss in (("fit", s_fit), ("heldout", s_out)):
        for s in ss:
            for i in (s, s + 16):
                r = src[i]
                for kind in ("rev", "none"):
                    res.append(dict(
                        side=side, group=f"xy_comment_{kind}",
                        text=r["head"] + tail(r["ind_c"], r["ind_l"],
                                              r["a"], r["b"], kind),
                        right=r["right"], wrong=r["wrong"],
                        label=f"xy_{kind}_{i}", value=f"snippet{s}",
                        size=len(src[s]["ids"]), role=r["a"]))
    if not RENAME:
        return res
    pairs = [(p, q) for p, q in PAIRS if tok1(" " + p) and tok1(" " + q)]
    assert len(pairs) == len(PAIRS), "a name is not one token"
    pairs.sort(key=lambda pq: (len(pq[0]) + len(pq[1]), pq))
    p_fit, p_out = abba(pairs)
    for side, pp in (("fit", p_fit), ("heldout", p_out)):
        for k, (p, q) in enumerate(pp):
            ln = "long" if len(p) + len(q) >= LONG else "short"
            for s in range(16):
                txt = src[s]["text"]
                if re.search(rf"\b({p}|{q})\b", txt):
                    continue            # clash with a name in the snippet
                kind = COMMENTS[(s + k) % 3]
                for i in (s, s + 16):
                    r = src[i]
                    ren = {"x": p, "y": q}
                    head = re.sub(r"\b[xy]\b", lambda mm: ren[mm.group(0)],
                                  r["head"])
                    a, b = ren[r["a"]], ren[r["b"]]
                    res.append(dict(
                        side=side, group=f"names_{ln}_{kind}",
                        text=head + tail(r["ind_c"], r["ind_l"], a, b, kind),
                        right=tok1(" " + a), wrong=tok1(" " + b),
                        label=f"names_{p}_{q}_{kind}_{i}", value=f"{p}/{q}",
                        size=len(p) + len(q), role=r["a"]))
    return res
