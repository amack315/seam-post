"""if_ternary: after `else`, `:` when it closes an `if` STATEMENT (the
`else` starts a block), ` (` when it is the `else` of a conditional
EXPRESSION (`x = a if c else`; ` (` is the task's stand-in for "an
expression follows", as in the originals).

Shortcuts the original 32 prompts allow, and the groups that break them
(see README_if_ternary_beeg.md):
  * "` if` within a few tokens before `else`": conditions of 1 to 16
    tokens (cond_short / cond_long) move the `if` of the expression back;
    body_decoy puts a conditional expression in the statement's body (an
    ` if` 3-10 tokens back, answer `:`) and the expression inside an `if`
    statement's body (answer ` (`);
  * "`else` right after a newline and indentation": multiline writes the
    expression over several lines in parentheses, `else` at the start of
    a line (answer ` (`), against a statement whose body is also a
    parenthesised multi-line value;
  * "`if ...:` header two lines up": elif_chain puts an `elif` between
    (answer `:`) and chains two conditional expressions (answer ` (`);
  * "the line starts with `NAME =`": return_form and call_arg use
    `return` and a call instead of an assignment, in both forms;
  * "the condition's words": every group uses new conditions.
Every condition (the value) is used in both forms. Conditions are sorted
by token length and split alternately (fitting gets the shortest and the
longest), so both sides cover the same lengths.
"""
from __future__ import annotations

import re

TASK = "if_ternary_beeg"
LIMIT = 250

CONDS = [
    "x", "ok", "not done", "n > 0", "flag is None", "key in seen",
    "i % 2 == 0", "len(items) > 3", "count >= max_count",
    "node.left is not None", "x > 0 and y > 0", "(row, col) in visited",
    "name.startswith(\"test_\")", "self.enabled and not self.paused",
    "isinstance(value, (int, float))",
    "len(queue) > 0 and queue[0] != target",
    "total_weight + item.weight <= capacity and item not in chosen",
]
DS = ["a", "b > 1", "k == 0", "use_cache", "m < n", "z", "is_last",
      "j != i", "debug"]
WS = ["None", "0", "-1", "[]", "False", "1", "''", "{}", "2"]
FIXVAL = {1: "1", 13: "'1'"}   # originals 1 and 13 leave a paren open


def _fit(prefix, tail, enc):
    while len(enc.encode(prefix + tail, allowed_special="all")) > LIMIT:
        nl = prefix.find("\n")
        if nl < 0:
            break
        prefix = prefix[nl + 1:]
    return prefix + tail


def make(rows, enc, tok1):
    by = {r["idx"]: r for r in rows}
    colon, paren = by[0]["right"], by[16]["right"]
    ntok = lambda s: len(enc.encode(s))
    ctx = []
    for i in range(16):
        t = by[i]["text"]
        m = re.search(r"\n([ \t]*)if (.+):\n([ \t]+)(.+)\n\1else$", t)
        lhs, val = m.group(4).split(" = ", 1)
        ctx.append(dict(i=i, pre=t[:m.start() + 1], ind=m.group(1),
                        bind=m.group(3), lhs=lhs, val=FIXVAL.get(i, val)))
    s = sorted(range(len(CONDS)), key=lambda k: (ntok(CONDS[k]), k))
    res = []

    def add(side, group, label, k, pre, tail, right):
        res.append(dict(side=side, group=group, label=label,
                        value=CONDS[k], size=ntok(CONDS[k]),
                        text=_fit(pre, tail, enc), right=right,
                        wrong=paren if right == colon else colon))

    def picks(k, g, n):
        return [ctx[(k * 5 + g * 3 + t * 7) % 16] for t in range(n)]

    for side, ks in (("fit", s[0::2]), ("heldout", s[1::2])):
        for k in ks:
            C = CONDS[k]
            grp = "cond_short" if ntok(C) <= 6 else "cond_long"
            forms = [(grp, 0, 3, lambda c, I, B, L, V, D, W: (
                        f"{I}if {C}:\n{B}{L} = {V}\n{I}else",
                        f"{I}{L} = {V} if {C} else")),
                     ("body_decoy", 1, 2, lambda c, I, B, L, V, D, W: (
                        f"{I}if {C}:\n{B}{L} = {V} if {D} else {W}\n{I}else",
                        f"{I}if {C}:\n{B}{L} = {V} if {D} else")),
                     ("multiline", 2, 2, lambda c, I, B, L, V, D, W: (
                        f"{I}if {C}:\n{B}{L} = (\n{B}    {V}\n{B})\n{I}else",
                        f"{I}{L} = (\n{B}{V}\n{B}if {C}\n{B}else")),
                     ("elif_chain", 3, 2, lambda c, I, B, L, V, D, W: (
                        f"{I}if {C}:\n{B}{L} = {V}\n{I}elif {D}:\n"
                        f"{B}{L} = {W}\n{I}else",
                        f"{I}{L} = {V} if {C} else {W} if {D} else")),
                     ("return_form", 4, 2, lambda c, I, B, L, V, D, W: (
                        f"{I}if {C}:\n{B}return {V}\n{I}else",
                        f"{I}return {V} if {C} else")),
                     ("call_arg", 5, 2, lambda c, I, B, L, V, D, W: (
                        f"{I}if {C}:\n{B}print({V})\n{I}else",
                        f"{I}print({V} if {C} else"))]
            for g, goff, n, fn in forms:
                for t, c in enumerate(picks(k, goff, n)):
                    D = DS[(k + t) % len(DS)]
                    W = WS[(k + 2 * t) % len(WS)]
                    st, te = fn(c, c["ind"], c["bind"], c["lhs"], c["val"],
                                D, W)
                    add(side, g, f"{g}_s_{k}_{c['i']}", k, c["pre"], st,
                        colon)
                    add(side, g, f"{g}_t_{k}_{c['i']}", k, c["pre"], te,
                        paren)
    return res
