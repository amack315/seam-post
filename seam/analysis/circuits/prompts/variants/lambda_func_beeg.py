"""lambda_func: after `lambda <parameters>` the next token is `:`; after
`def <name>` it is `(` (`f = lambda x` -> `:`, `def f` -> `(`).

Shortcuts the original 32 prompts allow, and the groups that break them
(see README_lambda_func_beeg.md):
  * "the tokens ` l`,`am`,`b`,`da` 2-8 tokens back" / "`def` 1-6 tokens
    back": parameter and function names of 1 to ~40 characters
    (lambda_param_* / def_name_*), extra parameters before or after
    (lambda_params), so the keyword sits up to ~20 tokens back;
  * "` =` a few tokens back means lambda": lambda_inline writes the
    lambda as a call argument (`callbacks.append(lambda x`, where
    `(lambda` is ONE token `lambda`), with no `=` on the line;
    def_eq_decoy puts `NAME = None` or `@lru_cache(maxsize=None)` on the
    line above a `def`;
  * "the nearest keyword of the two": lambda_in_def returns the lambda
    from a function whose `def` header is on the line above;
    def_after_lambda writes a lambda one line above the `def`;
  * "specific names": every group uses new names.
Every name (the value) is used both as a lambda parameter and as a
function name. Names are sorted by token length and split alternately
(fitting gets the shortest and the longest), so both sides cover the
same lengths.
"""
from __future__ import annotations

import re

TASK = "lambda_func_beeg"
LIMIT = 250

NAMES = ["v", "fn", "key", "item", "node", "score", "weight", "row_idx",
         "callback", "transform", "user_record", "compute_cost",
         "parse_line_tokens", "normalize_feature_row",
         "update_running_average", "get_shortest_path_length",
         "filter_invalid_entries_from_the_batch"]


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
    ntok = lambda s: len(enc.encode(" " + s))
    ctx = []
    for i in range(16):
        t = by[i]["text"]
        m = re.search(r"\n([ \t]*)(\w+) = lambda ([\w, ]+?) *$", t)
        ctx.append(dict(i=i, pre=t[:m.start() + 1], ind=m.group(1),
                        lhs=m.group(2),
                        p0=m.group(3).split(",")[0].strip()))
    s = sorted(range(len(NAMES)), key=lambda k: (ntok(NAMES[k]), k))
    res = []

    def add(side, group, label, k, pre, tail, right):
        res.append(dict(side=side, group=group, label=label,
                        value=NAMES[k], size=ntok(NAMES[k]),
                        text=_fit(pre, tail, enc), right=right,
                        wrong=paren if right == colon else colon))

    def picks(k, g, n):
        return [ctx[(k * 5 + g * 3 + t * 7) % 16] for t in range(n)]

    for side, ks in (("fit", s[0::2]), ("heldout", s[1::2])):
        for k in ks:
            W = NAMES[k]
            ln = "short" if ntok(W) <= 2 else "long"
            for c in picks(k, 0, 4):
                I, L = c["ind"], c["lhs"]
                add(side, f"lambda_param_{ln}", f"lp_{k}_{c['i']}", k,
                    c["pre"], f"{I}{L} = lambda {W}", colon)
            for t, c in enumerate(picks(k, 1, 3)):
                I, L = c["ind"], c["lhs"]
                p0 = c["p0"] if c["p0"] != W else "x"
                tail = (f"{I}{L} = lambda {p0}, {W}" if t % 2 == 0
                        else f"{I}{L} = lambda {W}, n=1")
                add(side, "lambda_params", f"lps_{k}_{c['i']}", k,
                    c["pre"], tail, colon)
            for t, c in enumerate(picks(k, 2, 3)):
                I = c["ind"]
                tail = (f"{I}callbacks.append(lambda {W}",
                        f"{I}print(list(map(lambda {W}",
                        f"{I}handlers[\"{c['lhs']}\"] = (lambda {W}")[
                    (k + t) % 3]
                add(side, "lambda_inline", f"li_{k}_{c['i']}", k,
                    c["pre"], tail, colon)
            for c in picks(k, 3, 3):
                I, L = c["ind"], c["lhs"]
                add(side, "lambda_in_def", f"ld_{k}_{c['i']}", k, c["pre"],
                    f"{I}def make_{L}():\n{I}    return lambda {W}", colon)
            for c in picks(k, 4, 4):
                add(side, f"def_name_{ln}", f"dn_{k}_{c['i']}", k,
                    c["pre"], f"{c['ind']}def {W}", paren)
            for t, c in enumerate(picks(k, 5, 4)):
                I, L = c["ind"], c["lhs"]
                line = (f"{L} = None" if (k + t) % 2 == 0
                        else "@lru_cache(maxsize=None)")
                add(side, "def_eq_decoy", f"de_{k}_{c['i']}", k, c["pre"],
                    f"{I}{line}\n{I}def {W}", paren)
            for c in picks(k, 6, 4):
                I, L = c["ind"], c["lhs"]
                add(side, "def_after_lambda", f"dl_{k}_{c['i']}", k,
                    c["pre"], f"{I}{L} = lambda v: v\n{I}def {W}", paren)
    return res
