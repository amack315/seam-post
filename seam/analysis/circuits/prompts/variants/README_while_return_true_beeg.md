# while_return_true_beeg

**The task.** The snippet stops right after `return True` or
`while True` on the last line, usually inside a function that has just
written several `return False` lines. After `return True` the statement
is complete and the next token is a newline; after `while True` the
loop header needs `:`. The real rule: which keyword started the line.
Pairs `i` / `i+16` differ only in the keyword (`i < 16` return,
`i >= 16` while).

**Shortcuts considered.**
* *The token right before the answer is ` while` / ` return`* (always
  one token back, the answer right after ` True`). A circuit that reads
  "two tokens back" passes all 32 originals. Very plausible.
* *` True` as the last token*: constant in both forms, not separating,
  but a circuit may only work when it is there.
* *A ` while` / ` return` anywhere in the recent context*: the contexts
  are full of `return False`, and some have `while` loops (6, 14).
  Plausible.

**Augmentations.** From each of the 16 pairs, both forms:
* `expr_short` / `expr_long` (both answers): `True` replaced by an
  expression E, `return E` -> newline, `while E` -> `:`. 19 expressions
  sorted by token count, split alternately: fitting `queue`, `1`,
  `done`, `running`, `i < n`, `while_flag`, `count < limit`,
  `self.running`, `self.has_next()`,
  `attempts_left > 0 and not self.stopped` (1-14 tokens); held-out
  `stack`, `ok`, `not found`, `not done`, `x > 0`, `node is not None`,
  `return_code == 0`, `len(stack) > 0`,
  `left <= right and not stop_requested` (1-10 tokens); long = 4+
  tokens. `while_flag` and `return_code` start with the token ` while`
  / ` return`, so `return while_flag` and `while return_code == 0`
  have the other keyword token after the real one.
* `decoy` (both answers): a line or block inserted right before the
  last line at its indentation, every decoy before both forms. Fitting:
  a finished `while i < n:` loop, an `if found: return result` block, a
  comment ending in `return`, a comment ending in `while`. Held-out: a
  finished `while not ready:` loop, an `if not items: return None`
  block, two other comments ending in `return` / `while`.
Counts: fitting 448 variants + 32 originals (160 short, 160 long, 128
decoy), held-out 416 (128, 160, 128); every group half newline, half
`:`.

**Coverage.** The keyword is now 1-14 tokens back for both answers, the
last token is not always ` True`, keyword tokens occur inside the
expression, and the other keyword occurs on the line(s) just before.
The cue left is the keyword that starts the last line. Not covered:
other headers (`if True`, `elif`) and other simple statements
(`x = True`, `yield True`), which would change the task.

**Doubtful cases.** `return E` could continue (` and`, ` +`) and so
could `while E`; between newline and `:` the answer is unambiguous for
every expression used. `while 1` is old-style but valid. Inserting a
loop or an if block before a `return True` that ends a function body
keeps the code valid. No variant was left out.

**Examples** (last lines; every prompt in `full_while_return_true_beeg.md`):
* expr_short: `            while running` -> `:`; `            return running` -> newline
* expr_long (keyword-named): `            while while_flag` -> `:`; `            return while_flag` -> newline
* expr_long: `                return return_code == 0` -> newline;
  `            while len(stack) > 0` -> `:`
* decoy: `                    if found:` / `                        return result` /
  `                    while True` -> `:`;
  `    while i < n:` / `        i += 1` / `    return True` -> newline
