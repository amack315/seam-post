# var_if_beeg

**The task.** The snippet stops right after a literal at the end of a
top-level line: `NAME = 3` (an assignment, so the line is complete and
the next token is a newline) or `if NAME == 3` (an if condition, so
the next token is `:`). The real rule: is the line an if header or a
simple statement? Pairs `i` / `i+16` differ in the `if` and in
` =` vs ` ==` (`i < 16` assignment, `i >= 16` if).

**Shortcuts considered.**
* *` ==` vs ` =` right before the literal*: the operator alone
  separates all 32 originals without looking at `if`. Very plausible,
  and not the rule: `ok = x == 3` is complete at `3`.
* *` =` anywhere on the line -> newline*: conditions never contain
  ` =`; plausible.
* *` if` 4-8 tokens back* (a fixed distance), and *an `if` on this
  line or the line above -> `:`*: plausible.
* *A number before the answer*, *specific names*: the literal is
  always a 1-4 digit number; names are all different but short.

**Augmentations.** From each of the 16 pairs (the original NAME and
literal LIT kept unless varied):
* `name_short` / `name_long` (both answers): NAME renamed, `NAME = LIT`
  / `if NAME == LIT`. 9 names sorted by token count, split
  alternately: fitting n, x, limit, default_timeout_ms,
  number_of_worker_threads (1-10 tokens); held-out k, max_size,
  retry_count, max_connections_per_host (1-7 tokens); long = 4+ tokens.
* `literal` (both answers): LIT replaced; within each kind sorted and
  split alternately so both sides have each kind: fitting 7, 100000,
  'a', True; held-out 42, 1024, 'hello', False.
* `compare_assign` (both answers): `FLAG = NAME OP LIT` -> newline (a
  comparison stored in a flag) against `if FLAG and NAME OP LIT` ->
  `:`. OP cycles over `== != < > <= >=` by pair, so ` ==` occurs before
  a newline answer on both sides. Flags: fitting found, is_match;
  held-out ok, same_size.
* `augmented` (both answers): `NAME AUG LIT` -> newline (no ` =`
  token on the line) against `if NAME CMP LIT` -> `:` (no ` ==`).
  Values (AUG, CMP): fitting (+=, <), (*=, !=); held-out (-=, >),
  (//=, >=).
* `if_block` (both answers): both forms inside an if body:
  `if COND:` then indented `NAME = LIT` -> newline, or indented
  `if NAME == LIT` -> `:`.
* `if_inline` (both answers): `if COND: NAME = LIT` -> newline (an
  `if` on the same line, a one-line body) against
  `if COND and NAME == LIT` -> `:`.
  Conditions: fitting `ready`, `x > 0`; held-out `not done`,
  `self.debug`.
Counts: fitting 544 variants + 32 originals (96 name_short, 64
name_long, 128 literal, 64 each other group), held-out 512 (64, 64,
128, 64 each); every group half newline, half `:`.

**Coverage.** ` ==` now occurs before both answers (compare_assign),
lines without ` =` and without ` ==` occur with both (augmented,
comparisons with other operators), and an `if` on the line or the line
above occurs with both (if_inline, if_block, compare_assign). Names,
literals and the distance to `if` vary for both answers. The cue left
is the rule: does the line start with `if` (after its indentation)?
Not covered: `elif` / `while` headers, multi-line conditions, literals
that are not plain (lists, calls), and annotated assignments.

**Doubtful cases.** `NAME = LIT` could in principle continue (` +`,
`,`), and `if NAME == LIT` could continue (` and`); between newline and
`:` the answer is unambiguous. Comparisons with booleans
(`if NAME == True`) and strings are unidiomatic for some but valid. No
variant was left out.

**Examples** (last lines; every prompt in `full_var_if_beeg.md`):
* name_long: `if number_of_worker_threads == 10` -> `:`;
  `number_of_worker_threads = 10` -> newline
* literal: `num_variables = 'hello'` -> newline; `if num_variables == 'hello'` -> `:`
* compare_assign: `found = row_i < 0` -> newline;
  `if found and total_ingredients >= 100` -> `:`
* augmented: `test_input += 10` -> newline; `if x_pos >= 0` -> `:`
* if_block: `if ready:` / `    if moving_window_size == 20` -> `:`;
  `if ready:` / `    moving_window_size = 20` -> newline
* if_inline: `if x > 0: piece_number = 841` -> newline;
  `if x > 0 and piece_number == 841` -> `:`
