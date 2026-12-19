"""while_return_true: `\\n` after `return True`, `:` after `while True`.

Every original ends `<indent>return True` / `<indent>while True`, the
keyword one token before the answer; the context (mostly a function that
has just written `return False` lines) is the same in both forms.
Shortcuts the 32 originals allow, and the groups that break them
(README_while_return_true_beeg.md):
  * "the token before the answer is ` while` / ` return`", "the last
    token is ` True`": `True` replaced by other expressions of 1 to 14
    tokens (expr_short / expr_long): names, `not x`, comparisons, calls,
    including names whose first token is ` return` or ` while`
    (return_code, while_flag), in both forms;
  * "a ` while` / ` return` anywhere in the recent context": a decoy
    line or block inserted right before the last line (decoy): a
    finished while loop, an `if ...: return ...` block, comments ending
    in either keyword; every decoy goes before both forms.
Expressions sorted by token length and split alternately.
"""
from __future__ import annotations

import re

TASK = "while_return_true_beeg"
EXPRS = ["1", "ok", "done", "queue", "running", "not done", "stack",
         "self.running", "x > 0", "i < n", "not found", "while_flag",
         "count < limit", "node is not None", "return_code == 0",
         "len(stack) > 0", "self.has_next()",
         "left <= right and not stop_requested",
         "attempts_left > 0 and not self.stopped"]
LONG = 4  # tokens
DECOYS = {
    "fit": {
        "while_block": "while i < n:\nIND    i += 1\n",
        "if_return": "if found:\nIND    return result\n",
        "comment_return": "# nothing failed, so return\n",
        "comment_while": "# retry for as long as needed, while\n",
    },
    "heldout": {
        "while_block2": "while not ready:\nIND    ready = poll()\n",
        "if_return2": "if not items:\nIND    return None\n",
        "comment_return2": "# all checks passed: return\n",
        "comment_while2": "# loop forever, while\n",
    },
}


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
    efit, eout = _split(EXPRS, ntok)
    by = {r["idx"]: r for r in rows}
    res = []
    for i in range(16):
        a, b = by[i], by[i + 16]          # a: return ('\n'), b: while (':')
        ma = re.search(r"\n([ \t]*)return True$", a["text"])
        mb = re.search(r"\n([ \t]*)while True$", b["text"])
        assert ma and mb and ma.group(1) == mb.group(1), i
        ind = ma.group(1)
        head = a["text"][:ma.start()] + "\n"
        forms = (("return", a), ("while", b))
        for side, exprs in (("fit", efit), ("heldout", eout)):
            for e in exprs:
                t = ntok(e)
                g = "expr_long" if t >= LONG else "expr_short"
                for kw, r in forms:
                    res.append(dict(side=side, group=g, value=e, size=t,
                                    text=_trim(f"{head}{ind}{kw} {e}", enc),
                                    right=r["right"], wrong=r["wrong"],
                                    label=f"expr_{e}_{kw}_{i}"))
            for dk, d in DECOYS[side].items():
                line = ind + d.replace("IND", ind)
                for kw, r in forms:
                    res.append(dict(side=side, group="decoy", value=dk,
                                    text=_trim(f"{head}{line}{ind}{kw} True",
                                               enc),
                                    right=r["right"], wrong=r["wrong"],
                                    label=f"decoy_{dk}_{kw}_{i}"))
    return res
