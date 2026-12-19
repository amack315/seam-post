# bracket_counting_beeg

**The task.** A list literal stops after its last element:
`values =[[5, 3, 11` or `values =[5, 3, 11`. The next token closes what
is open: ` ]]\n` (one token) when two brackets are open, `]\n` when one
is. The real rule: count the brackets still open (opened minus closed),
not the brackets written.

**Shortcuts considered.**
* *The token after ` =` is a second `[`* (`=`,`[`,`[` against `=`,`[`).
  On the originals this IS the depth, because no inner list is ever
  closed: the most plausible shortcut.
* *A `[`,`[` pair within 2-14 tokens back*: the originals' lists have 1
  to 7 elements, so the opener is never further.
* *The number of `[` tokens on the line* (2 against 1): equal to the
  depth on every original.
* *A nested list written recently* (any `[[` in the window).
* *Integer elements 0-15*: the originals hold nothing else.

**Augmentations.** Every variant is built at both depths from one value;
the context before `values` is an original's (one of the 16 pairs),
trimmed from the front by whole lines when the prompt would pass 250
tokens. Values are sorted by token length (or element count) and split
alternately, so fitting gets the shortest and longest and held-out lies
inside.
* `len_short` / `len_long`: `values =[[L` / `values =[L` with L 1-6 /
  7-20 random integers (the opener up to ~60 tokens back). 17 lists, 3
  contexts each.
* `closed_inner`: `[[A], [B` (2) / `[[A], B` (1): the `[[` opener in
  both, an inner list closed in both.
* `late_open`: `[A, [B` (2) / `[A, [b0], b1, ..` (1): no `[[` token at
  all; the depth-1 prompt has as many `[` as the depth-2 one.
* `nested3`: `[[[A], [b0]], [b1, ..` (2) / `[[[A], [b0]], b1, ..` (1):
  three brackets opened at the start, the depth-1 prompt has 4 `[`
  against 5. For these three groups 17 (A, B) pairs of 3-17 elements,
  2 contexts each.
* `spaced`: another variable name (17 names, 1-40 characters) and
  ` = [[` (one token ` [[`) or `=[[`, against ` = [` / `=[`.
* `prev_nested`: the line above is a closed `NAME = [[x, y], [y, x]]`
  (as ` [[` or `[`,`[`), before both depths: the nearest `[[` is then
  just above even when one bracket is open. 17 decoy names.
* `content`: elements that are names, floats, negatives, strings,
  booleans, calls, subscripts (17 element lists).

Fitting 270 variants + the 32 originals, held-out 240; every group is
half ` ]]\n`, half `]\n` (counts in `summary.md`).

**Coverage.** The opener token, the opener distance, the `[` count, a
recent `[[`, the variable name and the element type each take both
values with both answers somewhere in the fitting set; what still works
on every group is the open-bracket count. Not covered: depth 3 or more
at the end (the answer pair has no ` ]]]`), lists spread over several
lines, other bracket kinds inside (`[(1, 2), [3` would need `]]` after a
tuple: left out to keep the groups about one thing).

**Doubtful cases.** None for a Python reader: the depth-1 prompts close
a valid list (`[[11], 9, 8]`, `[[[11], [9]], 8]` are legal and
unambiguous). `nested3` is hard for a small model; it tests the same
rule, but if the model itself fails it, the group says nothing about the
circuit (compare against the model's own accuracy per group). Mixed
lists like `[[11], 9, 8]` are less common in real code than the
originals' shapes.

**Examples** (last line; every prompt in `full_bracket_counting_beeg.md`):
* `len_long`: `values =[[4, 2, 12, 8, 12, 6, 2` -> ` ]]\n`;
  `values =[4, 2, 12, 8, 12, 6, 2` -> `]\n`
* `closed_inner`: `values =[[11], [9, 8` -> ` ]]\n`;
  `values =[[11], 9, 8` -> `]\n`
* `late_open`: `values =[11, [9, 8` -> ` ]]\n`; `values =[11, [9], 8` -> `]\n`
* `nested3`: `values =[[[11], [9]], [8` -> ` ]]\n`;
  `values =[[[12, 15], [15]], 3` -> `]\n`
* `spaced`: `test_values = [[15, 5, 15, 8, 14, 12` -> ` ]]\n`;
  `xs =[7, 0, 8, 15` -> `]\n`
* `prev_nested`: `grid = [[0, 1], [1, 0]]` then `values =[[2` -> ` ]]\n`;
  then `values =[2` -> `]\n`
* `content`: `values =[[a, b` -> ` ]]\n`; `values =[x` -> `]\n`
