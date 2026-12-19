"""single_double_quote: inside an open string literal, the closing quote is
the one that opened it: `print("No route found` -> `"`,
`print('No route found` -> `'`.

Shortcuts the original 32 prompts allow, and the groups that break them
(see README_single_double_quote_beeg3.md):
  * "the token `("` / `('` 1-11 tokens back": string contents of 1 to
    ~30 tokens (content_short / content_long) move the opener; keyword
    (`(text="`), fstring (`(f"`) and prev_arg (`(KEY, "`) open the
    string with other tokens (`="`, `"` alone, ` "`);
  * "the last quote character seen" / "the first quote on the line":
    inner_quote puts a quoted word of the other kind inside the string
    (the last quote character before the end is then the other kind);
    prev_arg opens the call with a closed string of the other kind;
  * "the file's quote style": prev_line writes a line with a string of
    the other kind just above;
  * "the words of the message": every group uses new contents.
Every content (the value) is used with both quote kinds. Contents are
sorted by token length and split alternately (fitting gets the shortest
and the longest), so both sides cover the same lengths.
"""
from __future__ import annotations

import re

TASK = "single_double_quote_beeg3"
LIMIT = 250

CONTENTS = [
    "x", "OK", "Done", "Hello world", "data.csv", "Enter a number",
    "Loading the model", "results/output_final.txt", "Number of nodes",
    "Invalid input, try again", "Starting training loop now",
    "The answer to part 1 is", "Could not find the requested key",
    "Error: the configuration file is missing",
    "Total distance travelled by the robot in meters",
    "https://example.com/api/v2/users/list",
    "Please enter the name of the city you want to search for now",
]
WORDS = ["yes", "abc", "left", "name", "id", "quit", "north", "x1",
         "done", "red", "on", "end", "main", "help", "test", "max", "a"]
KEYS = ["msg", "text", "label", "sep", "title", "prompt", "fmt", "path"]
LINES = ["mode", "label", "sep", "name", "path", "key", "unit", "kind"]


def _fit(prefix, tail, enc):
    while len(enc.encode(prefix + tail, allowed_special="all")) > LIMIT:
        nl = prefix.find("\n")
        if nl < 0:
            break
        prefix = prefix[nl + 1:]
    return prefix + tail


def make(rows, enc, tok1):
    by = {r["idx"]: r for r in rows}
    dq, sq = by[0]["right"], by[16]["right"]
    other = {'"': "'", "'": '"'}
    tokid = {'"': dq, "'": sq}
    ntok = lambda s: len(enc.encode(s))
    pres = []
    for i in range(16):
        t = by[i]["text"]
        pres.append((i, t[:t.rfind('("')]))
    s = sorted(range(len(CONTENTS)), key=lambda k: (ntok(CONTENTS[k]), k))
    sides = (("fit", s[0::2]), ("heldout", s[1::2]))
    res = []

    def add(side, group, label, k, pre, tail, q):
        res.append(dict(side=side, group=group, label=label,
                        value=CONTENTS[k], size=ntok(CONTENTS[k]),
                        text=_fit(pre, tail, enc), right=tokid[q],
                        wrong=tokid[other[q]]))

    def picks(k, g, n):
        return [pres[(k * 5 + g * 3 + t * 7) % 16] for t in range(n)]

    for side, ks in sides:
        for k in ks:
            S = CONTENTS[k]
            # content_short / content_long: the original call, new content
            grp = "content_short" if ntok(S) <= 6 else "content_long"
            for i, pre in picks(k, 0, 3):
                for q in "\"'":
                    tag = "d" if q == '"' else "s"
                    add(side, grp, f"content_{k}_{i}_{tag}", k, pre,
                        f"({q}{S}", q)
            for t, (i, pre) in enumerate(picks(k, 1, 2)):
                w = WORDS[(k + t) % len(WORDS)]
                for q in "\"'":
                    o = other[q]
                    tag = "d" if q == '"' else "s"
                    # inner_quote: a quoted word of the other kind inside
                    body = (f"{S} {o}{w}{o}" if t % 2 == 0
                            else f"{o}{w}{o} {S}")
                    add(side, "inner_quote", f"inner_{k}_{i}_{tag}", k, pre,
                        f"({q}{body}", q)
            for t, (i, pre) in enumerate(picks(k, 2, 2)):
                key = KEYS[(k + 3 * t) % len(KEYS)]
                for q in "\"'":
                    o, tag = other[q], ("d" if q == '"' else "s")
                    # prev_arg: a closed string of the other kind first
                    add(side, "prev_arg", f"prevarg_{k}_{i}_{tag}", k, pre,
                        f"({o}{key}{o}, {q}{S}", q)
            for t, (i, pre) in enumerate(picks(k, 3, 2)):
                key = KEYS[(k + 5 * t + 1) % len(KEYS)]
                for q in "\"'":
                    tag = "d" if q == '"' else "s"
                    # keyword: `(key="` opener
                    add(side, "keyword", f"kw_{k}_{i}_{tag}", k, pre,
                        f"({key}={q}{S}", q)
            for i, pre in picks(k, 4, 2):
                for q in "\"'":
                    tag = "d" if q == '"' else "s"
                    # fstring: `(f"` opener (no braces in the contents)
                    add(side, "fstring", f"fstr_{k}_{i}_{tag}", k, pre,
                        f"(f{q}{S}", q)
            for t, (i, pre) in enumerate(picks(k, 5, 2)):
                nm = LINES[(k + t) % len(LINES)]
                w = WORDS[(k + 2 * t + 4) % len(WORDS)]
                nl = pre.rfind("\n") + 1
                ind = re.match(r"[ \t]*", pre[nl:]).group(0)
                for q in "\"'":
                    o, tag = other[q], ("d" if q == '"' else "s")
                    # prev_line: a string of the other kind on the line above
                    p2 = pre[:nl] + f"{ind}{nm} = {o}{w}{o}\n" + pre[nl:]
                    add(side, "prev_line", f"prevline_{k}_{i}_{tag}", k, p2,
                        f"({q}{S}", q)
    return res
