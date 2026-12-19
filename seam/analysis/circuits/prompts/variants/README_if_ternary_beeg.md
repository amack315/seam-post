# if_ternary_beeg

**The task.** The prompt stops after `else`. If the `else` belongs to an
`if` statement (`if c:` / body / `else`), the next token is `:`. If it
belongs to a conditional expression (`x = a if c else`), a value
follows; the task scores ` (` against `:` there (as in the originals:
` (` stands for "an expression starts", `:` would be a syntax error).
The real rule: is this `else` part of a statement or of an expression.

**Shortcuts considered.**
* *An ` if` 2-10 tokens before `else`* (the expression's condition; the
  originals' conditions are short).
* *`else` right after a newline and indentation*: always the statement
  on the originals.
* *An `if ...:` header two lines up*.
* *The line starts with `NAME =`* (every original expression is an
  assignment).
* *The condition's or value's words*.

**Augmentations.** Each condition (17, of 1-16 tokens) is used in both
forms; the context, the assigned name, the value and the indentation are
an original's (originals 1 and 13 leave a paren open in the value; there
the value is `1` / `'1'`), trimmed from the front past 250 tokens.
Conditions sorted by token length and split alternately (fitting gets
the shortest and the longest). With C the condition, V the value:
* `cond_short` / `cond_long`: `if C:` / `x = V` / `else` against
  `x = V if C else`; C of 1-6 / 7-16 tokens. 3 contexts per condition.
* `body_decoy`: `if C:` / `x = V if d else w` / `else` (an expression
  ` if` close above, answer `:`) against `if C:` / `x = V if d else`
  (an `if` header above, answer ` (`).
* `multiline`: `x = (` / `V` / `if C` / `else` (the expression across
  lines, `else` at a line start) against `if C:` / `x = (` / `V` / `)` /
  `else`.
* `elif_chain`: `if C:` / .. / `elif d:` / .. / `else` against
  `x = V if C else w if d else`.
* `return_form`: `if C:` / `return V` / `else` against
  `return V if C else`.
* `call_arg`: `if C:` / `print(V)` / `else` against `print(V if C else`.
2 contexts per condition in the last five groups.

Fitting 234 variants + the 32 originals, held-out 208; every group is
half `:`, half ` (`.

**Coverage.** A near ` if`, `else` at a line start, an `if` header above,
the assignment form and the words each occur with both answers; what is
left is whether the `else` continues an expression. Not covered:
`for`/`while`/`try` ... `else` (other statement kinds), ternaries inside
comprehensions or lambdas, `else` after a one-line `if c: x = 1`.

**Doubtful cases.** The ternary answer ` (` is the task's convention,
not the only natural token (`None`, a name, ... are as likely); every
variant keeps the comparison where it is unambiguous: `:` cannot follow
an expression's `else`, and ` (` cannot follow a statement's `else`.
Conditions like `x` / `ok` refer to names the context may not define;
harmless to the syntax.

**Examples** (last lines; every prompt in `full_if_ternary_beeg.md`):
* `cond_long`: `if len(items) > 3:` / `src_nodes = src_parents` / `else`
  -> `:`; `src_nodes = src_parents if len(items) > 3 else` -> ` (`
* `body_decoy`: `if x:` / `src_nodes = src_parents if a else None` /
  `else` -> `:`; `if x:` / `src_nodes = src_parents if a else` -> ` (`
* `multiline`: `self.direct_movement = (` / `False` / `if x` / `else`
  -> ` (`; the statement with a parenthesised body -> `:`
* `elif_chain`: `subjects = deque([subject]) if x else None if a else`
  -> ` (`
* `return_form`: `return 1 if i % 2 == 0 else` -> ` (`
* `call_arg`: `if ok:` / `print(windows)` / `else` -> `:`
