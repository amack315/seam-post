"""if_equals: ` ==` after `if EXPR`, ` =` after a line that starts with
EXPR (an assignment).

Every original ends `<indent>if EXPR` / `<indent>EXPR`, EXPR a name, an
attribute or a subscript taken from the snippet. Shortcuts the 32
originals allow, and the groups that break them (README_if_equals_beeg.md):
  * "these particular subjects" and "`if` 1-8 tokens back": EXPR replaced
    by new subjects of 1 to 9 tokens (subject_short / subject_long), in
    both forms;
  * "`if` anywhere on the line (or the line above) -> ` ==`" and "the
    subject starts right after a newline -> ` =`": a condition COND put
    before the subject (cond_inline: `if COND: EXPR` -> ` =`, a one-line
    if body, against `if COND and EXPR` -> ` ==`; cond_block:
    `if COND:` then EXPR on the next line, indented -> ` =`, against
    `if COND or EXPR` -> ` ==`). Every form has an `if` a few tokens
    back; only in the comparisons is the subject part of the condition.
Originals 4 and 7 (pairs 4/20, 7/23) are not used as bases: their
subject is a call (`len(l2)`, `self.get_item_from_coordinates(...)`),
which cannot be assigned to.
Values sorted by token length and split alternately.
"""
from __future__ import annotations

import re

TASK = "if_equals_beeg"
SKIP = {4, 7}
SUBJECTS = ["n", "flag", "total", "node.value", "grid[r][c]", "self.state",
            "result_code", "board[row][col]", "self.cache[key]",
            "matrix[i][j][k]", "current_player_index",
            "self.positions[index].status", "response.headers['status']"]
LONG = 5  # tokens
CONDS = ["ready", "x > 0", "not done", "i < n", "self.enabled",
         "len(items) > 1", "node is not None", "count >= limit"]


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
    sfit, sout = _split(SUBJECTS, ntok)
    cfit, cout = _split(CONDS, ntok)
    by = {r["idx"]: r for r in rows}
    res = []
    for i in range(16):
        if i in SKIP:
            continue
        a, b = by[i], by[i + 16]          # a: if (' =='), b: assign (' =')
        ma = re.search(r"\n([ \t]*)if (.+)$", a["text"])
        mb = re.search(r"\n([ \t]*)(.+)$", b["text"])
        assert ma and mb and ma.group(2) == mb.group(2), i
        ind, old = ma.group(1), ma.group(2)
        head = a["text"][:ma.start()] + "\n"
        eq, asg = (a["right"], a["wrong"]), (b["right"], b["wrong"])

        def add(side, group, value, body, ans, label, size=None):
            d = dict(side=side, group=group, value=value,
                     text=_trim(head + ind + body, enc), right=ans[0],
                     wrong=ans[1], label=label)
            if size is not None:
                d["size"] = size
            res.append(d)
        for side, subs, conds in (("fit", sfit, cfit),
                                  ("heldout", sout, cout)):
            for s in subs:
                if s == old:
                    continue
                t = ntok(s)
                g = "subject_long" if t >= LONG else "subject_short"
                add(side, g, s, f"if {s}", eq, f"subj_{s}_if_{i}", t)
                add(side, g, s, s, asg, f"subj_{s}_asg_{i}", t)
            for c in conds:
                add(side, "cond_inline", c, f"if {c}: {old}", asg,
                    f"inline_{c}_asg_{i}")
                add(side, "cond_inline", c, f"if {c} and {old}", eq,
                    f"inline_{c}_and_{i}")
                add(side, "cond_block", c, f"if {c}:\n{ind}    {old}", asg,
                    f"block_{c}_asg_{i}")
                add(side, "cond_block", c, f"if {c} or {old}", eq,
                    f"block_{c}_or_{i}")
    return res
