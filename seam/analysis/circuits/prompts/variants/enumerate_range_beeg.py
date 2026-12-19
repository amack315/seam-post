"""enumerate_range: ` enumerate` after `for a, b in`, ` range` after
`for a in` (the reference module).

Shortcuts the original 32 prompts allow, and the groups that break them
(see README_enumerate_range_beeg.md):
  * "a comma a few tokens before `in`": the second variable renamed to
    names of 1 to ~40 characters (two_short / two_long), so the comma
    sits 2 to ~11 tokens back;
  * "the loop variable is i / x / ...": the single variable renamed the
    same way (one_short / one_long), from enumerate prompts (the answer
    flips to range) and from range prompts (stays range).
Names sorted by length and split alternately: fitting and held-out names
cover the same lengths.
"""
from __future__ import annotations

import re

TASK = "enumerate_range_beeg"
NAMES = ["v", "val", "item", "entry", "value", "row_item", "line_text",
         "item_value", "current_line", "row_value_list", "the_value_here",
         "current_item_value", "row_item_text_value",
         "current_row_value_in_the_list",
         "the_current_element_of_the_input_list",
         "next_item_from_the_list_of_all_values"]
LONG = 12


def make(rows, enc, tok1):
    s = sorted(NAMES, key=len)
    fit, out = s[0::2], s[1::2]
    res = []
    for r in rows:
        text, i = r["text"], r["idx"]
        m = list(re.finditer(r"for (\w+), (\w+) in$", text))
        m1 = list(re.finditer(r"for (\w+) in$", text))
        for side, names in (("fit", fit), ("heldout", out)):
            for nm in names:
                ln = "long" if len(nm) >= LONG else "short"
                base = dict(side=side, value=nm, size=len(nm))
                if m:
                    mm = m[-1]
                    res.append(dict(base, group=f"two_{ln}",
                                    text=text[:mm.start()]
                                    + f"for {mm.group(1)}, {nm} in",
                                    right=r["right"], wrong=r["wrong"],
                                    label=f"two_{nm}_{i}"))
                    res.append(dict(base, group=f"one_{ln}",
                                    text=text[:mm.start()] + f"for {nm} in",
                                    right=r["wrong"], wrong=r["right"],
                                    label=f"one_{nm}_{i}"))
                elif m1:
                    mm = m1[-1]
                    res.append(dict(base, group=f"one_{ln}",
                                    text=text[:mm.start()] + f"for {nm} in",
                                    right=r["right"], wrong=r["wrong"],
                                    label=f"one_{nm}_{i}"))
    return res
