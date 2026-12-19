"""var_if: `\\n` after an assignment `NAME = LIT`, `:` after a condition
`if NAME == LIT`.

Every original ends `NAME = NUMBER` / `if NAME == NUMBER` (top level, the
name new, the number 1-4 digits). Shortcuts the 32 originals allow, and
the groups that break them (README_var_if_beeg.md):
  * "these names", "`if` 3-6 tokens back": NAME renamed to names of 1 to
    7 tokens (name_short / name_long), both forms;
  * "a number right before the answer", "the literal is short": LIT
    replaced by strings, booleans and numbers of 1-6 digits (literal),
    both forms;
  * "` ==` on the line -> `:`" (the operator right before the literal):
    `FLAG = NAME OP LIT` -> `\\n` (a comparison stored in a flag, OP
    including `==`) against `if FLAG and NAME OP LIT` -> `:`, OP cycling
    over == != < > <= >= (compare_assign);
  * "` =` on the line -> `\\n`": an augmented assignment `NAME += LIT`
    (no ` =` token) against `if NAME < LIT` (augmented);
  * "`if` on the line or the line above -> `:`": both forms inside an if
    body (if_block: `if COND:` / indented `NAME = LIT` or
    `if NAME == LIT`) or after a one-line if (if_inline:
    `if COND: NAME = LIT` -> `\\n` against `if COND and NAME == LIT`).
Values sorted by token length (names, literals) and split alternately.
"""
from __future__ import annotations

import re

TASK = "var_if_beeg"
NAMES = ["n", "limit", "max_size", "retry_count", "default_timeout_ms",
         "number_of_worker_threads", "k", "x",
         "max_connections_per_host"]
LONG = 4  # tokens
# literals by kind; split alternately within each kind (sorted by token
# length), so both sides have numbers, strings and booleans
LITS = [["7", "42", "1024", "100000"], ["'a'", "'hello'"],
        ["True", "False"]]
FLAGS = ["ok", "found", "is_match", "same_size"]
OPS = ["==", "!=", "<", ">", "<=", ">="]
# (augmented assignment, comparison) pairs: the value is the pair
AUG = {"fit": [("+=", "<"), ("*=", "!=")],
       "heldout": [("-=", ">"), ("//=", ">=")]}
CONDS = ["ready", "x > 0", "not done", "self.debug"]


def _trim(text, enc):
    """Drop whole lines from the start until the prompt fits 255 tokens."""
    while len(enc.encode(text, allowed_special="all")) > 255:
        text = text.split("\n", 1)[1]
    return text


def _split(vals, key):
    s = sorted(vals, key=key)
    return s[0::2], s[1::2]


def make(rows, enc, tok1):
    ntok = lambda s: len(enc.encode(" " + s))
    nfit, nout = _split(NAMES, ntok)
    lfit, lout = [], []
    for kind in LITS:
        f, o = _split(kind, ntok)
        lfit += f
        lout += o
    ffit, fout = _split(FLAGS, ntok)
    cfit, cout = _split(CONDS, ntok)
    by = {r["idx"]: r for r in rows}
    res = []
    for i in range(16):
        a, b = by[i], by[i + 16]          # a: assign ('\n'), b: if (':')
        ma = re.search(r"\n([ \t]*)(\w+) = (\S+)$", a["text"])
        mb = re.search(r"\n([ \t]*)if (\w+) == (\S+)$", b["text"])
        assert ma and mb and ma.groups() == mb.groups(), i
        ind, nm, lit = ma.groups()
        head = a["text"][:ma.start()] + "\n"
        nl, co = (a["right"], a["wrong"]), (b["right"], b["wrong"])

        def add(side, group, value, body, ans, label, size=None):
            d = dict(side=side, group=group, value=value,
                     text=_trim(head + ind + body, enc), right=ans[0],
                     wrong=ans[1], label=label)
            if size is not None:
                d["size"] = size
            res.append(d)
        for side, names, lits, flags, conds in (
                ("fit", nfit, lfit, ffit, cfit),
                ("heldout", nout, lout, fout, cout)):
            for n in names:
                t = ntok(n)
                g = "name_long" if t >= LONG else "name_short"
                add(side, g, n, f"{n} = {lit}", nl, f"name_{n}_asg_{i}", t)
                add(side, g, n, f"if {n} == {lit}", co, f"name_{n}_if_{i}",
                    t)
            for L in lits:
                if L == lit:
                    continue
                t = ntok(L)
                add(side, "literal", L, f"{nm} = {L}", nl,
                    f"lit_{L}_asg_{i}", t)
                add(side, "literal", L, f"if {nm} == {L}", co,
                    f"lit_{L}_if_{i}", t)
            for j, f in enumerate(flags):
                op = OPS[(i + j) % len(OPS)]
                add(side, "compare_assign", f, f"{f} = {nm} {op} {lit}", nl,
                    f"cmpasg_{f}_asg_{i}")
                add(side, "compare_assign", f, f"if {f} and {nm} {op} {lit}",
                    co, f"cmpasg_{f}_if_{i}")
            for aug, cmp_ in AUG[side]:
                v = f"{aug}|{cmp_}"
                add(side, "augmented", v, f"{nm} {aug} {lit}", nl,
                    f"aug_{aug}_asg_{i}")
                add(side, "augmented", v, f"if {nm} {cmp_} {lit}", co,
                    f"aug_{aug}_if_{i}")
            for c in conds:
                add(side, "if_block", c, f"if {c}:\n{ind}    {nm} = {lit}",
                    nl, f"block_{c}_asg_{i}")
                add(side, "if_block", c,
                    f"if {c}:\n{ind}    if {nm} == {lit}", co,
                    f"block_{c}_if_{i}")
                add(side, "if_inline", c, f"if {c}: {nm} = {lit}", nl,
                    f"inline_{c}_asg_{i}")
                add(side, "if_inline", c, f"if {c} and {nm} == {lit}", co,
                    f"inline_{c}_if_{i}")
    return res
