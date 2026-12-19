"""final_kwarg: `=None` or `):\\n` after the last parameter of a `def`
signature (see README_final_kwarg_beeg.md).

In 11 of the 16 `=None` originals an earlier parameter of the SAME
signature has a default, so Python forces one on the last parameter (a
parameter without a default cannot follow one with a default). In the
other 5 the default is copied from earlier definitions of the same
function. The `):\\n` originals have no default anywhere.

Shortcuts the originals allow, and the groups that break them:
  * "`=None` occurs anywhere earlier in the prompt" (separates all 32):
    decoy_def_near / decoy_def_far put an unrelated function WITH
    defaults before the current one in `):\\n` prompts (answer stays
    `):\\n`), and one WITHOUT defaults in `=None` prompts (stays `=None`);
    add_default_near / add_default_far put the only `=None` of the
    prompt into the current signature of a `):\\n` prompt (answer flips
    to `=None`, forced by Python).
  * "the last parameter is named kwargs / label / current ...": the last
    parameter renamed (rename_plain answer `):\\n`, rename_forced and
    add_default_* answer `=None`; every name occurs with both answers).
Names sorted by length and split alternately (fitting / held-out); odd
counts, so the fitting side holds both the shortest and the longest.
"""
from __future__ import annotations

import re

TASK = "final_kwarg_beeg"
NAMES = ["x", "fn", "obj", "flag", "items", "config", "timeout", "callback",
         "verbose_mode", "output_stream", "default_encoding_name"]
DECOYS = ["run", "helper", "_cleanup", "make_config", "load_settings",
          "format_message", "build_request_handler"]
SIG = re.compile(r"\n([ \t]*)def (\w+)\(([^\n]*)$")


def _tok_ok(enc, text, rows0):
    """The prompt must end on a token boundary for both answers."""
    base = enc.encode(text, allowed_special="all")
    for s, i in ((rows0["right_str"], rows0["right"]),
                 (rows0["wrong_str"], rows0["wrong"])):
        if enc.encode(text + s, allowed_special="all") != base + [i]:
            return False
    return True


def _fit255(enc, text):
    """Drop whole leading lines until the prompt is under 255 tokens."""
    while len(enc.encode(text, allowed_special="all")) > 254:
        text = text[text.index("\n") + 1:]
    return text


def make(rows, enc, tok1):
    s = sorted(NAMES, key=len)
    names = {"fit": s[0::2], "heldout": s[1::2]}
    d = sorted(DECOYS, key=len)
    decoys = {"fit": d[0::2], "heldout": d[1::2]}
    none_id = next(r["right"] for r in rows if r["right_str"] == "=None")
    res, seen = [], {r["text"] for r in rows}

    def emit(side, group, value, i, text, right_none, size, must=None):
        r0 = rows[0]
        text = _fit255(enc, text)
        if must is not None and must not in text:
            return      # the trim cut the edit off
        if not _tok_ok(enc, text, r0) or text in seen:
            return      # (add_default_far of 19 is the forced prompt 3)
        seen.add(text)
        a, b = r0["right"], r0["wrong"]
        if (a == none_id) != right_none:
            a, b = b, a
        res.append(dict(side=side, group=group, value=value, size=size,
                        text=text, right=a, wrong=b,
                        label=f"{group}_{value}_{i}"))

    for r in rows:
        text, i = r["text"], r["idx"]
        m = list(SIG.finditer(text))[-1]
        ind, params = m.group(1), m.group(3).split(", ")
        head, last = params[:-1], params[-1]
        is_none = r["right"] == none_id
        forced = any("=" in p for p in head)
        star = "*" in head
        pre = text[:m.start()] + f"\n{ind}def {m.group(2)}("
        # earlier parameters that may take a default (not self, not *)
        free = [k for k, p in enumerate(head) if p not in ("self", "*")]
        for side in ("fit", "heldout"):
            for nm in names[side]:
                if nm in [p.split("=")[0] for p in head] or nm == last:
                    continue
                if not is_none:
                    emit(side, "rename_plain", nm, i,
                         pre + ", ".join(head + [nm]), False, len(nm))
                    if free and not star:
                        near = [p + "=None" if k == free[-1] else p
                                for k, p in enumerate(head)]
                        emit(side, "add_default_near", nm, i,
                             pre + ", ".join(near + [nm]), True, len(nm))
                        if len(free) >= 2:
                            far = [p + "=None" if k in free else p
                                   for k, p in enumerate(head)]
                            emit(side, "add_default_far", nm, i,
                                 pre + ", ".join(far + [nm]), True, len(nm))
                elif forced:
                    emit(side, "rename_forced", nm, i,
                         pre + ", ".join(head + [nm]), True, len(nm))
            # decoy: an unrelated function of the OTHER kind before the
            # current one (with defaults in `):` prompts, without in
            # `=None` prompts); the answer does not change.
            for dn in decoys[side]:
                me = "self, " if ind else ""
                args = "value, extra" if is_none else "value=None, extra=None"
                dec = (f"\n{ind}def {dn}({me}{args}):\n{ind}    return value"
                       "\n")
                emit(side, "decoy_def_near", dn, i,
                     text[:m.start()] + "\n" + dec + text[m.start():],
                     is_none, len(dn), dec)
                defs = list(re.finditer(rf"\n{ind}def \w+\(", text))
                if len(defs) >= 2:
                    p0 = defs[0].start()
                    emit(side, "decoy_def_far", dn, i,
                         text[:p0] + "\n" + dec + text[p0:], is_none,
                         len(dn), dec)
    return res
