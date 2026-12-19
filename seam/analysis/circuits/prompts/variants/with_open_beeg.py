"""with_open: the mode of `with open(<file>, "` is `r` for an input file
and `w` for an output file (see README_with_open_beeg.md).

In the originals the file is always the literal "input.txt" (answer r)
or "output.txt" (answer w); the 16 pairs share everything else.
Shortcuts the originals allow, and the groups that break them:
  * "the token `input` / `output` (or `.txt`) right before the mode":
    fname (16 other in / out file names: in.txt / out.txt, data_in.csv,
    test_input.txt, ...) and var_path (a variable instead of a literal:
    input_path / output_path, infile / outfile, args.input, ...);
  * "the last `input` / `output` word, or the last mode, anywhere
    earlier": decoy_open_near / decoy_open_far put a complete `with
    open(...)` block of the OTHER kind right before the call (near) or 3
    or 5 neutral statements before it (far); decoy_assign puts an
    assignment of an other-kind path (`out_path = "output.csv"`) right
    before it. The answer does not change.
Each value (a name pair, a decoy pair) is used on 8 of the 16 source
pairs, both members, so it occurs with both answers. Value lists sorted
by length and split alternately (odd counts: the fitting side holds the
shortest and the longest).
"""
from __future__ import annotations

import re

TASK = "with_open_beeg"
FNAMES = [("in.txt", "out.txt"), ("input.csv", "output.csv"),
          ("inputs.json", "outputs.json"), ("data_in.csv", "data_out.csv"),
          ("input_1.txt", "output_1.txt"), ("in_file.dat", "out_file.dat"),
          ("sample_in.txt", "sample_out.txt"),
          ("test_input.txt", "test_output.txt"),
          ("data/input.txt", "data/output.txt"),
          ("input_data.json", "output_data.json"),
          ("puzzle_input.txt", "puzzle_output.txt"),
          ("my_input_file.log", "my_output_file.log"),
          ("raw_input_points.csv", "final_output_points.csv"),
          ("inputs/day_07_input.txt", "outputs/day_07_output.txt"),
          ("experiment_input_values.json",
           "experiment_output_values.json")]
VARS = [("infile", "outfile"), ("in_fn", "out_fn"), ("in_path", "out_path"),
        ("in_file", "out_file"), ("args.input", "args.output"),
        ("input_csv", "output_csv"), ("input_path", "output_path"),
        ("input_fname", "output_fname"),
        ("input_filename", "output_filename")]
DECOYS = [("in.log", "out.log"), ("input.csv", "output.csv"),
          ("input.json", "output.json"), ("input_data.dat", "output_data.dat"),
          ("source_input.txt", "result_output.txt"),
          ("inputs/input_2.csv", "outputs/output_2.csv"),
          ("cache_input_table.json", "cache_output_table.json")]
FILL = ["count = 0", "limit = 100", "step = 1", "done = False",
        "offset = 0", "retries = 3"]
END = re.compile(r"\n([ \t]*)with open\(\"(input|output)\.txt\", \"$")


def _tok_ok(enc, text, r0):
    base = enc.encode(text, allowed_special="all")
    return all(enc.encode(text + s, allowed_special="all") == base + [i]
               for s, i in ((r0["right_str"], r0["right"]),
                            (r0["wrong_str"], r0["wrong"])))


def _fit255(enc, text):
    while len(enc.encode(text, allowed_special="all")) > 254:
        text = text[text.index("\n") + 1:]
    return text


def _split(xs):
    s = sorted(xs, key=lambda p: len(p[0]) + len(p[1]))
    return {"fit": s[0::2], "heldout": s[1::2]}


def make(rows, enc, tok1):
    fn, vs, dc = _split(FNAMES), _split(VARS), _split(DECOYS)
    res, seen = [], {r["text"] for r in rows}

    def emit(side, group, value, size, r, text, must):
        text = _fit255(enc, text)
        if must not in text or text in seen or not _tok_ok(enc, text, r):
            return
        seen.add(text)
        res.append(dict(side=side, group=group, value=value, size=size,
                        text=text, right=r["right"], wrong=r["wrong"],
                        label=f"{group}_{value}_{r['idx']}"))

    for r in rows:
        text, i = r["text"], r["idx"]
        m = END.search(text)
        ind, is_in = m.group(1), m.group(2) == "input"
        pre, pair = text[:m.start()], i % 16
        call = f"\n{ind}with open("
        body = ind + ("\t" if ind.startswith("\t") else "    ")
        for side in ("fit", "heldout"):
            for j, (a, b) in enumerate(fn[side]):
                if (pair + j) % 2:
                    continue
                f = a if is_in else b
                emit(side, "fname", f"{a}|{b}", (len(a) + len(b)) / 2, r,
                     pre + f'{call}"{f}", "', f)
            for j, (a, b) in enumerate(vs[side]):
                if (pair + j) % 2:
                    continue
                v = a if is_in else b
                emit(side, "var_path", f"{a}|{b}", (len(a) + len(b)) / 2, r,
                     pre + f'{call}{v}, "', f"open({v}, ")
            for j, (a, b) in enumerate(dc[side]):
                if (pair + j) % 2:
                    continue
                val, size = f"{a}|{b}", (len(a) + len(b)) / 2
                # decoy of the OTHER kind: a write block before a read,
                # a read block before a write
                if is_in:
                    blk = (f'\n{ind}with open("{b}", "w") as out_f:'
                           f'\n{body}out_f.write("")')
                    asg = f'\n{ind}out_path = "{b}"'
                else:
                    blk = (f'\n{ind}with open("{a}", "r") as in_f:'
                           f'\n{body}header = in_f.readline()')
                    asg = f'\n{ind}in_path = "{a}"'
                tail = text[m.start():]
                emit(side, "decoy_open_near", val, size, r, pre + blk + tail,
                     blk)
                k = 3 + (pair + j) % 4          # 3 or 5 statements between
                fill = "".join(f"\n{ind}{s}" for s in FILL[:k])
                emit(side, "decoy_open_far", val, size, r,
                     pre + blk + fill + tail, blk)
                emit(side, "decoy_assign", val, size, r, pre + asg + tail,
                     asg)
    return res
