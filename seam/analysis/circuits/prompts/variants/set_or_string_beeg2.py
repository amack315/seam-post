"""set_or_string: after a variable (or `self.<name>`) at the start of
a line, `.add` if it was initialised as `set()`, ` +=` if as `""`.
Adapted from set_or_string_fixedvarname_beeg.py (the same prompt form,
here with a different variable per prompt); see
README_set_or_string_beeg2.md. Differences: the decoy_prefix names are
built from the prompt's own variable (`<name>_text` next to `<name> =
set()`), and a rename group renames the variable everywhere.

Shortcuts the originals allow, and the groups that break them:
  * "`set()` / `""` occurs somewhere earlier" (not tied to `current`):
    decoy_init (another variable of the OTHER type assigned right after
    `current`'s initialisation), decoy_near (the same, right before the
    last line, i.e. after `current`'s initialisation and closer to the
    answer), decoy_prefix (the decoy's name starts with `current`:
    `current_text = ""` next to `current = set()`). Answer unchanged.
  * "the distance from the initialisation": far_init puts 1 to 7 neutral
    statements right after it. Answer unchanged.
  * "this particular variable name": rename replaces the variable
    everywhere in the snippet by one of 17 names (both members of a
    source pair, so each name occurs with both answers). Answer unchanged.
  * "the FIRST initialisation of `current`": reassign assigns `current`
    the other type 0 to 6 statements after the first assignment; the
    last assignment decides, the answer flips.
Every value (decoy pair, statement count) is used on 8 of the 16 source
pairs, both members, so it occurs with both answers. Lists sorted by
length / count and split alternately (the fitting side holds both ends).
"""
from __future__ import annotations

import re

TASK = "set_or_string_beeg2"
# (name used as a set decoy in string prompts, name used as a string
# decoy in set prompts)
DECOYS = [("ids", "msg"), ("seen", "text"), ("keys", "label"),
          ("found", "buffer"), ("visited", "message"),
          ("used_names", "output_line"), ("unique_values", "result_text"),
          ("processed_items", "formatted_output"),
          ("visited_coordinates", "accumulated_message")]
# suffixes appended to the prompt's own variable name (set decoy, string
# decoy)
PREFIX = [("_ids", "_text"), ("s", "_str"), ("_seen", "_line"),
          ("_keys", "_label"), ("_nodes_seen", "_output_text")]
RENAME = ["acc", "items", "store", "bucket", "records", "collected",
          "pending_items", "data_store", "current_pool", "entries_found",
          "visited_states", "gathered_values", "the_container",
          "output_collection", "seen_so_far", "accumulated_results",
          "all_matching_elements"]
FILL = ["count = 0", "limit = 100", "step = 1", "flag = False",
        "offset = 0", "retries = 3", "depth = 0"]
LAST = re.compile(r"\n([ \t]*)((?:self\.)?\w+)$")


def _tok_ok(enc, text, r0):
    base = enc.encode(text, allowed_special="all")
    return all(enc.encode(text + s, allowed_special="all") == base + [i]
               for s, i in ((r0["right_str"], r0["right"]),
                            (r0["wrong_str"], r0["wrong"])))


def _split(xs, key):
    s = sorted(xs, key=key)
    return {"fit": s[0::2], "heldout": s[1::2]}


def make(rows, enc, tok1):
    dec = _split(DECOYS, lambda p: len(p[0]) + len(p[1]))
    pfx = _split(PREFIX, lambda p: len(p[0]) + len(p[1]))
    far = _split(range(1, 8), lambda k: k)          # fit 1,3,5,7
    rea = _split(range(0, 7), lambda k: k)          # fit 0,2,4,6
    ren = _split(RENAME, len)
    res, seen = [], {r["text"] for r in rows}

    def emit(side, group, value, size, r, text, flip=False):
        if text in seen or not _tok_ok(enc, text, r) or len(
                enc.encode(text, allowed_special="all")) > 254:
            return
        seen.add(text)
        a, b = (r["wrong"], r["right"]) if flip else (r["right"], r["wrong"])
        res.append(dict(side=side, group=group, value=value, size=size,
                        text=text, right=a, wrong=b,
                        label=f"{group}_{value}_{r['idx']}"))

    for r in rows:
        text, i = r["text"], r["idx"]
        ml = LAST.search(text)
        mi = list(re.finditer(r"\n([ \t]*)(" + re.escape(ml.group(2))
                              + r") = (set\(\)|\"\")\n", text))[-1]
        iind, var, is_set = mi.group(1), mi.group(2), mi.group(3) == "set()"
        lind = ml.group(1)
        selfp = "self." if var.startswith("self.") else ""
        a0, a1 = text[:mi.end() - 1], text[mi.end() - 1:]   # cut after init
        b0, b1 = text[:ml.start()], text[ml.start():]       # before last line
        pair = i % 16
        words = set(re.findall(r"\w+", text))
        fill = [s for s in FILL if s.split(" =")[0] not in words]

        def decoy(nm_set, nm_str):
            return f'{nm_str} = ""' if is_set else f"{nm_set} = set()"
        other = '""' if is_set else "set()"
        for side in ("fit", "heldout"):
            for j, (ns, nt) in enumerate(dec[side]):
                if (pair + j) % 2 or {ns, nt} & words:
                    continue        # (a name the prompt already uses)
                val, size = f"{ns}|{nt}", len(ns) + len(nt)
                emit(side, "decoy_init", val, size, r,
                     a0 + f"\n{iind}{selfp}{decoy(ns, nt)}" + a1)
                emit(side, "decoy_near", val, size, r,
                     b0 + f"\n{lind}{decoy(ns, nt)}" + b1)
            base = var.split(".")[-1]
            for j, (ss, st) in enumerate(pfx[side]):
                ns, nt = base + ss, base + st
                if (pair + j) % 2 or {ns, nt} & words:
                    continue
                emit(side, "decoy_prefix", f"{ss}|{st}", len(ss) + len(st),
                     r, a0 + f"\n{iind}{selfp}{decoy(ns, nt)}" + a1)
            for j, nm in enumerate(ren[side]):
                if (pair + j) % 2 or nm in words:
                    continue
                emit(side, "rename", nm, len(nm), r,
                     re.sub(r"\b" + re.escape(var.split(".")[-1]) + r"\b",
                            nm, text))
            for k in far[side]:
                if (pair + k) % 2 or k > len(fill):
                    continue
                f = "".join(f"\n{iind}{s}" for s in fill[:k])
                emit(side, "far_init", f"far{k}", k, r, a0 + f + a1)
            for k in rea[side]:
                if (pair + k) % 2 or k > len(fill):
                    continue
                f = "".join(f"\n{iind}{s}" for s in fill[:k])
                emit(side, "reassign", f"re{k}", k, r,
                     a0 + f + f"\n{iind}{var} = {other}" + a1, flip=True)
    return res
