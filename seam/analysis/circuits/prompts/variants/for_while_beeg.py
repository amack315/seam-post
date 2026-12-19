"""for_while: ` in` after `for NAME`, `:` after `while NAME`.

Every original ends `<indent>for NAME` / `<indent>while NAME`, where NAME
is a collection defined a few lines up (queue, heap, stack, ...); pairs
differ only in the keyword. Shortcuts the 32 originals allow, and the
groups that break them (README_for_while_beeg.md):
  * "the keyword is 1-3 tokens back" and "these particular names": the
    loop name renamed everywhere in the snippet to names of 1 to ~28
    characters / 1 to 9 tokens (rename_short / rename_long), so the
    keyword is up to 10 tokens back;
  * "the token after the keyword": names whose first token is itself
    ` in`, ` for` or ` while` (indices, forwarded_msgs, while_queue;
    rename_kw), so a keyword token sits between the real keyword and
    the answer;
  * "a for / while / in anywhere in the recent context": a decoy line or
    block inserted right before the last line (decoy), containing the
    other keyword (a finished for loop before `while`, a finished while
    loop before `for`, a generator expression, a comment ending in the
    keyword); every decoy goes before both forms.
Values sorted by token length (names) and split alternately, so fitting
and held-out values cover the same lengths.
"""
from __future__ import annotations

import re

TASK = "for_while_beeg"
NAMES = ["Q", "tasks", "open_set", "worklist", "to_process",
         "nodes_to_visit", "pending_jobs_queue", "remaining_work_items",
         "unexplored_frontier_cells", "items_waiting_for_processing",
         "next_batch_of_nodes_to_expand"]
# names whose first token is ` in`, ` for` or ` while` (rename_kw): one
# per keyword on each side
KWNAMES = {"fit": ["indices", "forwarded_msgs", "while_queue"],
           "heldout": ["inbox", "forward_queue", "while_stack"]}
LONG = 4  # tokens
# decoy line(s) put right before the last line, at its indentation; IND
# is replaced by that indentation
DECOYS = {
    "fit": {
        "for_block": "for k in range(3):\nIND    print(k)\n",
        "while_block": "while not ready:\nIND    ready = True\n",
        "comment_for": "# visit the neighbours for\n",
        "comment_while": "# keep looping while\n",
    },
    "heldout": {
        "genexp": "total = sum(v for v in values)\n",
        "while_counter": "while i < 10:\nIND    i += 1\n",
        "comment_for2": "# process each item for\n",
        "comment_while2": "# expand the search while\n",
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
    ntok = lambda nm: len(enc.encode(" " + nm))
    fit, out = _split(NAMES, ntok)
    by = {r["idx"]: r for r in rows}
    res = []
    for i in range(16):
        a, b = by[i], by[i + 16]          # a: while (':'), b: for (' in')
        ma = re.search(r"\n([ \t]*)while (\w+)$", a["text"])
        mb = re.search(r"\n([ \t]*)for (\w+)$", b["text"])
        assert ma and mb and ma.group(2) == mb.group(2), i
        ind, old = ma.group(1), ma.group(2)
        forms = (("while", a), ("for", b))
        for side, names in (("fit", fit), ("heldout", out)):
            kw_names = [(nm, "rename_kw") for nm in KWNAMES[side]]
            for nm, grp in [(nm, None) for nm in names] + kw_names:
                t = ntok(nm)
                grp = grp or ("rename_long" if t >= LONG
                              else "rename_short")
                for kw, r in forms:
                    text = re.sub(rf"\b{old}\b", nm, r["text"])
                    res.append(dict(side=side, group=grp, value=nm, size=t,
                                    text=_trim(text, enc), right=r["right"],
                                    wrong=r["wrong"],
                                    label=f"rename_{nm}_{kw}_{i}"))
            for dk, d in DECOYS[side].items():
                line = ind + d.replace("IND", ind)
                for kw, r in forms:
                    text = r["text"]
                    cut = text.rfind("\n") + 1
                    text = text[:cut] + line + text[cut:]
                    res.append(dict(side=side, group="decoy", value=dk,
                                    text=_trim(text, enc), right=r["right"],
                                    wrong=r["wrong"],
                                    label=f"decoy_{dk}_{kw}_{i}"))
    return res
