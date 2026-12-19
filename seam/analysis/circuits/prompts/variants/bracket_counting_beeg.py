"""bracket_counting: ` ]]\\n` closes a list literal two brackets deep,
`]\\n` one bracket deep (`values =[[5, 3` -> `]]\\n`; `values =[5, 3` ->
`]\\n`).

Shortcuts the original 32 prompts allow, and the groups that break them
(see README_bracket_counting_beeg.md):
  * "the token after ` =` is a second `[`" / "a `[`,`[` pair 2-14 tokens
    back": lists of 1 to 20 elements (len_short / len_long) push the
    opening brackets up to ~60 tokens back; closed_inner keeps the `[[`
    opener but closes the inner list, so the depth is 1 or 2 with the
    same opener; late_open opens the inner list late, with no `[[`;
    nested3 opens three and closes two or three;
  * "count of `[` tokens on the line": closed_inner / late_open / nested3
    have equal or more `[` in the depth-1 prompt than in the depth-2 one;
  * "a nested list was written recently": prev_nested puts a closed
    `[[..]]` line just above, before both depths;
  * "the opener tokens `[`,`[`": spaced writes ` = [[` (one token ` [[`)
    and ` = [` and varies the variable name;
  * "integer elements": content uses names, floats, negatives, strings,
    calls.
Every value (an element list or a name) is used at both depths. Values
are sorted by their token length and split alternately (fitting gets the
shortest and the longest), so both sides cover the same lengths.
"""
from __future__ import annotations

import random
import re

TASK = "bracket_counting_beeg"
LIMIT = 250


def _fit(prefix, tail, enc):
    """Drop whole lines from the front of prefix until the prompt is
    under LIMIT tokens (the task's prompts are long already)."""
    while len(enc.encode(prefix + tail, allowed_special="all")) > LIMIT:
        nl = prefix.find("\n")
        if nl < 0:
            break
        prefix = prefix[nl + 1:]
    return prefix + tail


def _ints(seed, n):
    g = random.Random(seed)
    return [str(g.randint(0, 15)) for _ in range(n)]


def _split(vals, key):
    s = sorted(vals, key=key)
    return s[0::2], s[1::2]


def _j(xs):
    return ", ".join(xs)


# element lists of 1..20 integers (len groups; 17 values)
LENS = [1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]
INT_LISTS = [_ints(100 + k, n) for k, n in enumerate(LENS)]
# (inner, rest) pairs for closed_inner / late_open / nested3: rest >= 2
PAIR_LENS = [(1, 2), (2, 2), (1, 3), (3, 2), (2, 3), (2, 4), (4, 3),
             (3, 5), (2, 6), (5, 4), (3, 7), (6, 5), (2, 9), (4, 8),
             (7, 7), (3, 11), (5, 12)]
PAIRS = [(_ints(300 + k, a), _ints(400 + k, b))
         for k, (a, b) in enumerate(PAIR_LENS)]
NAMES = ["v", "xs", "row", "data", "items", "matrix", "weights", "board_2d",
         "grid_cells", "test_values", "input_matrix", "expected_output",
         "neighbor_lists", "adjacency_values", "initial_board_state",
         "training_batch_examples", "list_of_coordinate_pairs"]
CONTENT = [["x"], ["a", "b"], ["-1", "2"], ["1.5", "2.0", "0.25"],
           ["'a'", "'b'"], ["True", "False", "True"], ["n", "m", "k", "j"],
           ["0.1", "-0.2", "0.3", "-0.4"], ["None", "0", "None"],
           ["'cat'", "'dog'", "'bird'"], ["x1", "y1", "x2", "y2", "z"],
           ["len(a)", "len(b)"], ["-3", "-7", "-11", "-2", "-9", "-5"],
           ["'up'", "'down'", "'left'", "'right'", "'stay'"],
           ["a[0]", "a[1]", "b[0]", "b[1]"],
           ["1e-3", "2e-3", "5e-3", "1e-2", "2e-2", "5e-2", "0.1"],
           ["row", "col", "val", "row + 1", "col - 1", "val * 2", "0"]]
DECOYS = [["0", "1"], ["1", "0"], ["2", "3"], ["1", "1"], ["0", "0"],
          ["5", "6"], ["7", "8"], ["3", "4"], ["9", "2"], ["4", "4"],
          ["6", "1"], ["8", "3"], ["2", "2"], ["3", "9"], ["5", "0"],
          ["7", "7"], ["1", "9"]]
DECOY_NAMES = ["grid", "board", "pairs", "edges", "mat", "cells", "table",
               "blocks", "points", "moves", "rows", "steps", "coords",
               "shape", "tiles", "links", "spans"]


def make(rows, enc, tok1):
    by = {r["idx"]: r for r in rows}
    d2 = by[0]["right"]          # ']]\n'
    d1 = by[0]["wrong"]          # ']\n'
    ntok = lambda s: len(enc.encode(s))
    ctx = []                     # (idx, prefix up to the variable name, indent)
    for i in range(16):
        t = by[i]["text"]
        m = list(re.finditer(r"values =\[\[", t))[-1]
        ctx.append((i, t[:m.start()]))
    res = []

    def add(side, group, label, value, size, pre, tail, right):
        res.append(dict(side=side, group=group, label=label, value=value,
                        size=size, text=_fit(pre, tail, enc), right=right,
                        wrong=d1 if right == d2 else d2))

    def picks(k, g, n):
        return [ctx[(k * 5 + g * 3 + t * 7) % 16] for t in range(n)]

    # len_short / len_long: plain lists of 1..20 integers, both depths
    f, h = _split(range(len(INT_LISTS)), lambda k: (LENS[k], k))
    for side, ks in (("fit", f), ("heldout", h)):
        for k in ks:
            L = INT_LISTS[k]
            body = _j(L)
            grp = "len_short" if len(L) <= 6 else "len_long"
            val = "ints:" + body
            for i, pre in picks(k, 0, 3):
                add(side, grp, f"{grp}2_{k}_{i}", val, len(L), pre,
                    f"values =[[{body}", d2)
                add(side, grp, f"{grp}1_{k}_{i}", val, len(L), pre,
                    f"values =[{body}", d1)

    # closed_inner: [[A], B (depth 1) vs [[A], [B (depth 2)
    # late_open:    [A, [b0], b1.. (depth 1) vs [A, [b0, b1.. (depth 2)
    # nested3:      [[[A], [b0]], b1.. (depth 1) vs [[[A], [b0]], [b1.. (2)
    f, h = _split(range(len(PAIRS)),
                  lambda k: (sum(PAIR_LENS[k]), k))
    for side, ks in (("fit", f), ("heldout", h)):
        for k in ks:
            A, B = PAIRS[k]
            a, b0, b = _j(A), B[0], _j(B[1:])
            n = len(A) + len(B)
            forms = {
                "closed_inner": (f"[[{a}], [{_j(B)}", f"[[{a}], {_j(B)}"),
                "late_open": (f"[{a}, [{_j(B)}", f"[{a}, [{b0}], {b}"),
                "nested3": (f"[[[{a}], [{b0}]], [{b}",
                            f"[[[{a}], [{b0}]], {b}"),
            }
            for g, (grp, (t2, t1)) in enumerate(forms.items()):
                val = f"{grp}:{a}|{_j(B)}"
                for i, pre in picks(k, g + 1, 2):
                    add(side, grp, f"{grp}2_{k}_{i}", val, n, pre,
                        f"values ={t2}", d2)
                    add(side, grp, f"{grp}1_{k}_{i}", val, n, pre,
                        f"values ={t1}", d1)

    # spaced: another variable name, ` = [[` (one token) or `=[[`
    f, h = _split(range(len(NAMES)), lambda k: (ntok(NAMES[k]), k))
    for side, ks in (("fit", f), ("heldout", h)):
        for k in ks:
            nm = NAMES[k]
            for t, (i, pre) in enumerate(picks(k, 4, 2)):
                body = _j(_ints(500 + k * 16 + i, 2 + (k + t) % 5))
                op = " = " if t % 2 == 0 else " ="
                add(side, "spaced", f"spaced2_{nm}_{i}", "name:" + nm,
                    ntok(nm), pre, f"{nm}{op}[[{body}", d2)
                add(side, "spaced", f"spaced1_{nm}_{i}", "name:" + nm,
                    ntok(nm), pre, f"{nm}{op}[{body}", d1)

    # prev_nested: a closed nested list on the line above, both depths
    f, h = _split(range(len(DECOYS)), lambda k: k)
    for side, ks in (("fit", f), ("heldout", h)):
        for k in ks:
            dn, (x, y) = DECOY_NAMES[k], DECOYS[k]
            for t, (i, pre) in enumerate(picks(k, 5, 2)):
                op = " = [[" if t % 2 == 0 else " =[["
                line = f"{dn}{op}{x}, {y}], [{y}, {x}]]\n"
                ind = re.match(r"[ \t]*", pre.rsplit("\n", 1)[-1]).group(0)
                p2 = pre + line + ind
                body = _j(_ints(700 + k * 16 + i, 1 + (k + t) % 6))
                val = f"decoy:{dn}"
                add(side, "prev_nested", f"prev2_{dn}_{i}", val, None, p2,
                    f"values =[[{body}", d2)
                add(side, "prev_nested", f"prev1_{dn}_{i}", val, None, p2,
                    f"values =[{body}", d1)

    # content: elements that are not small integers
    f, h = _split(range(len(CONTENT)),
                  lambda k: (ntok(_j(CONTENT[k])), k))
    for side, ks in (("fit", f), ("heldout", h)):
        for k in ks:
            body = _j(CONTENT[k])
            for i, pre in picks(k, 6, 2):
                add(side, "content", f"content2_{k}_{i}", "content:" + body,
                    len(CONTENT[k]), pre, f"values =[[{body}", d2)
                add(side, "content", f"content1_{k}_{i}", "content:" + body,
                    len(CONTENT[k]), pre, f"values =[{body}", d1)
    return res
