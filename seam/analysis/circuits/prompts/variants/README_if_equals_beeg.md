# if_equals_beeg

**The task.** The snippet stops right after an expression EXPR (a name,
attribute or subscript such as `count`, `event.key`,
`current_board[i][j]`) at the start of a line. If the line is
`if EXPR`, EXPR is being tested and the next token is ` ==`; if the
line is just `EXPR`, it is the target of an assignment and the next
token is ` =`. The real rule: is EXPR part of an if condition, or the
start of a statement? Pairs `i` / `i+16` differ only in the `if`
(`i < 16` comparison, `i >= 16` assignment).

**Shortcuts considered.**
* *` if` 2-8 tokens back -> ` ==`* (always the token right before
  EXPR); a fixed-distance lookup breaks when EXPR is longer. Plausible.
* *Specific subjects*: the 16 subjects are all different, but a small
  circuit could still key on, e.g., a subscript ending in `]`.
* *An ` if` on this line (or nearby) -> ` ==`*: in the originals the
  assignment lines never have an `if` close by, so "is there an `if`
  near the end" separates them. Plausible.
* *EXPR starts right after a newline + indentation -> ` =`*: the
  mirror image of the previous cue. Plausible.
* *Many ` ==` in the context*: present in both forms, not separating.

**Augmentations.** Bases: 14 of the 16 pairs; pairs 4/20 and 7/23 are
not used because their subject is a call (`len(l2)`,
`self.get_item_from_coordinates(...)`), which cannot be assigned to.
* `subject_short` / `subject_long` (both answers): EXPR replaced by a
  new subject of 1-4 / 5-12 tokens, `if SUBJ` -> ` ==`, `SUBJ` ->
  ` =`. 13 subjects sorted by token count, split alternately: fitting
  n, result_code, node.value, current_player_index, grid[r][c],
  matrix[i][j][k], response.headers['status'] (1-12 tokens); held-out
  total, flag, self.state, board[row][col], self.cache[key],
  self.positions[index].status (1-7 tokens).
* `cond_inline` (both answers): a condition COND put before the
  original EXPR on the same line: `if COND: EXPR` -> ` =` (a one-line
  if body) against `if COND and EXPR` -> ` ==`. Both have ` if` a
  few tokens back and neither has EXPR after a newline.
* `cond_block` (both answers): `if COND:` then EXPR alone on the next
  line, indented -> ` =` (an `if` one line up, EXPR after a newline)
  against `if COND or EXPR` -> ` ==`.
  8 conditions sorted by token count, split alternately: fitting
  `ready`, `i < n`, `node is not None`, `count >= limit`; held-out
  `not done`, `x > 0`, `self.enabled`, `len(items) > 1`.
Counts: fitting 420 variants + 32 originals (112 short, 84 long, 112
inline, 112 block), held-out 392 (84, 84, 112, 112); every group half
` ==`, half ` =`.

**Coverage.** With the cond groups, "an `if` nearby" occurs with both
answers, and "EXPR right after a newline" occurs with ` =` (block) and
"EXPR right after a non-newline token" with both (` and` / ` or` ->
` ==`, `:` -> ` =`). The subjects vary the distance from `if` to the
answer for both answers. The cue that works everywhere is whether EXPR
is inside the if condition (after `if` / `and` / `or`) or starts a
statement (after a newline or a one-line if's `:`). Not covered:
`elif` / `while` conditions, assignments after `;` or `else:`, tuple
targets (`a, b`), and subjects that are calls (left out, above).

**Doubtful cases.** After `if SUBJ` the most likely Python token is
often `:` or another operator, not ` ==`; the task compares only ` ==`
with ` =`, and `if SUBJ =` is a syntax error, so ` ==` is the right one
of the pair (the originals have the same property). Some conditions
use names that do not occur in the snippet (`ready`, `limit`); the
grammar decides the answer, not the names. Left out: the two call
subjects (above).

**Examples** (last lines; every prompt in `full_if_equals_beeg.md`):
* subject_short: `    if n` -> ` ==`; `    n` -> ` =`
* subject_long: `                if response.headers['status']` -> ` ==`;
  `                response.headers['status']` -> ` =`
* cond_inline: `if ready: current_board[i][j]` -> ` =`;
  `    if ready and event.key` -> ` ==`
* cond_block: `        if x > 0:` / `            world_matrix[x1 + dx][y1 + dy]` -> ` =`;
  `                    if x > 0 or room[i][cam_x]` -> ` ==`
