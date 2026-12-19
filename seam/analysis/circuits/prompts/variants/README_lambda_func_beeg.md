# lambda_func_beeg

**The task.** After `NAME = lambda <parameters>` the next token is `:`
(the parameter list ends); after `def NAME` it is `(` (the parameter
list starts). The real rule: which keyword introduced what was just
written, `lambda` or `def`.

**Shortcuts considered.**
* *The `lambda` tokens (` l`,`am`,`b`,`da`) 2-8 tokens back* / *`def`
  1-6 tokens back*: the originals' names and parameter lists are short.
* *A ` =` on the line means lambda*: every original lambda is assigned.
* *The nearest of the two keywords*: the contexts hold other lambdas,
  but never a `def` right above a lambda.
* *Specific names* (`x`, `v`, the originals' function names).

**Augmentations.** Each name (17, 1-14 tokens, 1-37 characters) is used
both as a lambda parameter (answer `:`) and as a function name (answer
`(`); the context, indentation and assigned name are those of an
original lambda prompt, trimmed from the front past 250 tokens. Names
sorted by token length and split alternately (fitting gets the shortest
and the longest). With W the name and L the original's assigned name:
* `lambda_param_short` / `_long`: `L = lambda W` (W of 1-2 / 3+ tokens);
  4 contexts.
* `lambda_params`: `L = lambda p, W` or `L = lambda W, n=1`.
* `lambda_inline`: `callbacks.append(lambda W`, `print(list(map(lambda W`
  (no `=`; `(lambda` is the single token `lambda`) or
  `handlers["L"] = (lambda W`.
* `lambda_in_def`: `def make_L():` / `return lambda W` (a `def` one line
  above).
* `def_name_short` / `_long`: `def W`; 4 contexts.
* `def_eq_decoy`: `L = None` or `@lru_cache(maxsize=None)` on the line
  above `def W` (a ` =` / `=` a few tokens back).
* `def_after_lambda`: `L = lambda v: v` on the line above `def W`.
3 contexts per name in `lambda_params` / `_inline` / `_in_def`, 4 in
`def_eq_decoy` / `def_after_lambda`.

Fitting 225 variants (117 `:`, 108 `(`; 133 / 124 with the 32
originals), held-out 200 (104 `:`, 96 `(`). Each group has one answer, as in the
reference module: every name occurs in both kinds of group, so a circuit
that answers by the name, or always one way, fails half of each name's
prompts.

**Coverage.** Keyword distance, the `lambda` tokenization, a ` =` nearby,
the nearest keyword and the names each occur with both answers; what is
left is the keyword that opened the current definition. Not covered:
`async def`, lambdas with `*args` / `**kw` only, a lambda with no
parameters (`f = lambda` would itself end before `:`: ambiguous, left
out), `def` inside a class with decorators other than `lru_cache`.
A `def` line can never have ` =` before its name, so "` =` on the
current line" is broken only in one direction (lambdas without it).

**Doubtful cases.** None for the syntax: `:` after a lambda's last
parameter and `(` after a `def` name are the only legal continuations
among the pair (`lambda W, n=1` is followed by `:` or another
parameter, and `,` is not in the pair). `def W` directly under
`L = None` is unusual style but legal.

**Examples** (last lines; every prompt in `full_lambda_func_beeg.md`):
* `lambda_param_long`: `threshold_tokens = lambda compute_cost` -> `:`
* `lambda_params`: `updatetest = lambda parse_line_tokens, n=1` -> `:`;
  `hidden_func = lambda input1, v` -> `:`
* `lambda_inline`: `callbacks.append(lambda v` -> `:`;
  `print(list(map(lambda v` -> `:`
* `lambda_in_def`: `def make_f():` / `return lambda v` -> `:`
* `def_name_long`: `def callback` -> `(`
* `def_eq_decoy`: `@lru_cache(maxsize=None)` / `def v` -> `(`;
  `fmt = None` / `def v` -> `(`
* `def_after_lambda`: `resNum = lambda v: v` / `def compute_cost` -> `(`
