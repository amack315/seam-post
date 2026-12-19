# var_swap_beeg

**The task.** A snippet ends in a half-written swap of two variables,
`A, B = B,`; the next token is ` A`, the name on the left of the swap
that the right-hand side has not written yet. In the 32 originals the
names are always `x` and `y`, and a comment above the line names them in
the same order: prompts 0-15 end `# swap x and y` / `x, y = y,`
(answer ` x`), prompts 16-31 are the same snippets ending
`# swap y and x` / `y, x = x,` (answer ` y`). The two halves of a pair
differ in nothing else: the edit reverses the order of the names in the
comment and in the line together.

**Shortcuts considered.**
* *"Answer the first name of the comment"* (or "the first of x / y
  mentioned in the last lines"): right on all 32 originals, because the
  comment always lists the answer first. Plausible: the comment is a
  short, salient copy of the names.
* *"The name just before the swap line is the wrong one"* (the comment's
  second name): also right on all 32.
* *"Answer x / y"*, *"answer the alphabetically first name"*, *"answer the
  usual first member of a pair"*: with only x and y, each of these is a
  fixed bias that the originals balance only 16 / 16; a circuit that
  learned the x/y-specific logit difference cannot be told apart from one
  that copies the left-hand name. An earlier version renamed
  only prompts 0-15, so every renamed prompt was answered by the first
  name of its pair, and "always the first-named variable" scored 100% on
  held-out names.
* *"The most recent name is wrong"*, *"copy the name 4 tokens back"*, *"copy
  the first token of the line"*: these coincide with the rule in every
  prompt of the form `A, B = B,` and cannot be separated from it without
  changing the task (rule 8); not covered.
* *Copying from an earlier line with the same names* (e.g. a context line
  `a, b = b, a`, present in four snippets): avoided rather than tested,
  see the clash rule below.

**Augmentations.** All variants keep the snippet and edit only the last
two lines (plus, for renamed pairs, x and y elsewhere in the snippet).
* `xy_comment_rev` (answers ` x` / ` y`): the comment lists the names in
  the other order (`# swap y and x` above `x, y = y,`). The first name of
  the comment is now the wrong answer, the name just before the line the
  right one. 32 prompts (every original, both halves).
* `xy_comment_none` (answers ` x` / ` y`): the comment line removed; only
  the code decides. 32 prompts.
  Split: by snippet (pair i / i+16, `value` = `snippet<i>`), sorted by
  token length, A B B A ...: 8 snippets (16 prompts per group) on each
  side, both sides spanning 69-261 tokens.
* `names_{short,long}_{same,rev,none}` (answer = a new name): x and y
  renamed to one of 44 pairs of single-token names (88 distinct names:
  12 pairs of letters such as `d/c`, `w/k`, `o/z`; 32 of words such as
  `lo/hi`, `col/row`, `second/first`, `end/start`, `result/res`,
  `width/height`). For each pair and each snippet, BOTH halves are made:
  the x-role name is the answer in the prompt from i < 16 and the y-role
  name in the one from i + 16, so every name is the right answer in half
  of its prompts and the wrong one in the other half. The comment is the
  same order (`same`), reversed (`rev`) or absent (`none`), cycled over
  snippets so every pair gets all three. Several pairs put the names
  against alphabetical or idiomatic order (`second/first`, `end/start`,
  `col/row`, `d/c`), and since both halves exist neither alphabetical
  order nor the usual order of the pair predicts the answer.
  x and y are replaced as whole words everywhere in the snippet: in three
  snippets they occur earlier as the same variables (`def unite(x, y)`,
  `x, y = x + x_vel, y + y_vel`, `def union_sets(self, x, y)`). A pair is
  skipped for a snippet when either new name already occurs there as a
  whole word (a clash, or an earlier line the model could copy).
  `short` / `long`: combined name length under / at least 8 characters.
  Split: pairs sorted by combined length (`size`, 2-12), A B B A ...: 22
  pairs fitting (2-12 characters), 22 held-out (2-11), 16-26 prompts per
  pair, x-role and y-role answers exactly half each. 1306 prompts (650
  fitting, 656 held-out; 94-124 per held-out group).

**Checker.** The answer is itself varied, so every variant carries
`role` ("x" / "y"); `build.py` checks such variants for right !=
wrong and counts the 30% balance by role. Result: 1370 variants, 0
errors, 1 warning (72 prompts over 255 tokens, all from originals 4/20
and 5/21 with longer names; their start is cut).
Every variant carries `role` ("x" or "y": the original name its answer
stands for). Downstream code (circuit.py, merge.py, run_prompts.py) reads
right / wrong per prompt, so nothing else depends on a fixed pair.

**Coverage.** With the comment reversed or removed, no cue from the
comment works on all groups (first comment name: wrong on `*_rev`;
name before the line is wrong: false on `*_rev`); with 44 name pairs in
both roles, no name, letter, alphabetical or idiomatic preference works.
What remains true everywhere is the structure of the line itself: the
answer is its first name, the one not yet written on the right. Not
covered: (1) the cues that are equivalent to that rule in this form
(most recent name is wrong; copy the first token of the line), which
only another task form could separate (e.g. three-way rotations
`a, b, c = b, c,`), deliberately not added since it changes the task;
(2) context lines with the same two names swapped earlier (skipped by the
clash rule); (3) answers other than single tokens with a leading space.

**Doubtful cases.**
* Renaming leaves names that contain x / y as parts, `x_vel`, `y_vel`
  (snippet 9) and `par_x`, `par_y` (snippet 14): unchanged, since they
  are different variables; they still carry an x / y fragment near
  renamed names.
* Some pairs are rare after the clash rule (`i/j`, `a/b`: 2-5 prompts per
  comment kind) because those letters occur in most snippets.
* `xy_comment_rev`: the comment names the swap in the other order; in
  English "swap y and x" means the same swap, so the code still decides
  unambiguously. No variant was left out.

**Examples.** Every prompt decoded in `full_var_swap_beeg.md` of the
output directory. Endings (the snippet above is unchanged):

    xy_comment_rev, from 3 (answer ' x'):   # swap y and x / x, y = y,
    xy_comment_rev, from 19 (answer ' y'):  # swap x and y / y, x = x,
    xy_comment_none, from 3 (answer ' x'):  x, y = y,
    xy_comment_none, from 19 (answer ' y'): y, x = x,
    names_short_same, lo/hi from 31 (answer ' hi'): # swap hi and lo / hi, lo = lo,
    names_short_none, lo/hi from 2 (answer ' lo'):  lo, hi = hi,
    names_long_rev, tree/graph from 14 (answer ' tree'):
        def union_sets(self, tree, graph): ... # swap graph and tree / tree, graph = graph,
    names_long_same, second/first from 29 (answer ' first'): # swap first and second / first, second = second,
    names_long_none, second/first from 0 (answer ' second'): second, first = first,
