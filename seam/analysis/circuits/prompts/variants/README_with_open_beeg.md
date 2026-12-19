# with_open_beeg

**The task.** A `with open(<file>, "` statement stops right before the
mode letter. The next token is `r` when the file is an input and `w`
when it is an output. In the originals the file is always the literal
`"input.txt"` (answer `r`) or `"output.txt"` (answer `w`); the two
members of a pair are otherwise identical. The real rule: read the
mode off what the file named in THIS call is for.

**Shortcuts considered.**
* *The exact token `input` / `output` (with `.txt`) right before the
  mode*: the only difference within each original pair, so a circuit
  can key on one token at a fixed distance.
* *The last `input` / `output` word, or the last mode letter, anywhere
  before the call*: originals 4/20, 6/22, 10/26 already contain an
  earlier `open(..., 'r')` or `'w'` with both answers, so copying the
  last mode is not a full shortcut on the originals, but nothing tests
  an input / output word of the other kind close to the call.
* *The function the call is in* (`parse_input`, `read_csv`): the same
  for both members of a pair, no cue.

**Augmentations.** Each value is used on 8 of the 16 source pairs, both
members, so it occurs with both answers. Value lists sorted by length
and split alternately (odd counts: the fitting side holds the shortest
and the longest).
* `fname`: the file name replaced by another in / out pair (15 pairs:
  `in.txt` / `out.txt`, `data_in.csv`, `test_input.txt`,
  `data/input.txt`, `inputs/day_07_input.txt`,
  `experiment_input_values.json`, ...): other tokens, other extensions,
  directories, the in / out word at other places in the name.
* `var_path`: a variable in place of the literal (9 pairs: `infile` /
  `outfile`, `in_fn`, `args.input`, `input_filename`, ...): no string,
  no `.txt`.
* `decoy_open_near` (answer unchanged): a complete `with open` block of
  the OTHER kind right before the call: before a read, `with
  open("<out name>", "w") as out_f: out_f.write("")`; before a write,
  `with open("<in name>", "r") as in_f: header = in_f.readline()`.
  Breaks "last in / out word" and "last mode letter".
* `decoy_open_far`: the same block, then 3 or 5 neutral statements
  (`count = 0`, `limit = 100`, ...) before the call.
* `decoy_assign`: `out_path = "<out name>"` before a read,
  `in_path = "<in name>"` before a write, right before the call.
  7 decoy pairs (`in.log` / `out.log` ... `cache_input_table.json`).

Counts: fitting 400 variants + 32 originals (200 + 16 each way),
held-out 320 (160 each way). Per group, fitting / held-out: fname
128 / 112, var_path 80 / 64, decoy_open_near 64 / 48, decoy_open_far
64 / 48, decoy_assign 64 / 48.

**Coverage.** The in / out word now comes in many tokens, positions and
spellings (or as a variable name), and a word and a mode of the other
kind sit 1 to ~8 lines before the call in the decoy groups. The cue
left that works everywhere: whether the file named inside this `open`
is the input or the output. Not covered: files whose role is shown only
by later use (`f.read()` after the call: the prompt ends before it) and
modes other than `r` / `w` (`a`, `rb`: not the task's answer pair).

**Doubtful cases left out.** File names without an in / out word whose
role is only conventional (`results.txt`, `report.txt`, `log.txt`
which may be appended to, `source.txt` / `destination.txt`, `data.txt`):
a programmer would not agree on one mode. The decoy blocks are
complete, so the indentation of the call is unchanged; tab-indented
prompts (8/24) get a tab-indented block body.

**Examples:** every prompt, decoded and grouped, is in
`full_with_open_beeg.md` of the build directory. Two, the end of each:

```python
# decoy_open_near, from 25 (answer w)
    def parse_cnf_file(self, cnf_filename):
        with open("input.json", "r") as in_f:
            header = in_f.readline()
        with open("output.txt", "
# var_path, from 4 (answer r)
def get_button_coordinates(file_path):
    with open(input_filename, "
```
