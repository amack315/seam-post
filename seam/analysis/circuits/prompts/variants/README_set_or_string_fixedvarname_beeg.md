# set_or_string_fixedvarname_beeg

**The task.** A variable named `current` (or `self.current`) is
initialised as `set()` or as `""`, and a few lines later a line starts
with `current`. The next token is `.add` if `current` is a set and
` +=` if it is a string. The two members of a pair differ only in the
initialisation. The real rule: look up how THIS variable was last
assigned. The name is always `current` in this task (the other
set_or_string task varies it), so it is kept here.

**Shortcuts considered.**
* *`set()` or `""` anywhere earlier*, not tied to `current`: originals
  3/19 (`task_graph = [set() ...]`), 13/29 (`points = set()`) and 8/24
  (`"action": ""`) already contain an unrelated one with both answers,
  but only of one kind each; nothing puts a decoy right next to
  `current`'s initialisation or closer to the answer.
* *The token `current` attended to without its full name*: a variable
  like `current_text` would carry the same first token.
* *The distance from the initialisation* (3 to 12 lines in the
  originals).
* *The first assignment rather than the last*: the originals assign
  `current` once.

**Augmentations.** Each value is used on 8 of the 16 source pairs, both
members, so it occurs with both answers; value lists sorted by length /
count and split alternately (the fitting side holds both ends). Names
the prompt already uses are skipped.
* `decoy_init` (answer unchanged): a variable of the OTHER type
  assigned right after `current`'s initialisation (`label = ""` after
  `current = set()`, `seen = set()` after `current = ""`; `self.` kept
  for attributes). 9 pairs, 3 to 19 characters (`ids` / `msg` ...
  `visited_coordinates` / `accumulated_message`).
* `decoy_near` (answer unchanged): the same decoy right before the last
  line, at its indentation: the decoy is now the closest `set()` /
  `""` to the answer.
* `decoy_prefix` (answer unchanged): decoy names that start with
  `current` (`current_text = ""` after `current = set()`, `currents =
  set()` after `current = ""`), 5 pairs.
* `far_init` (answer unchanged): 1 to 7 neutral statements (`count =
  0`, `limit = 100`, ...) after the initialisation; fitting 1, 3, 5, 7,
  held-out 2, 4, 6.
* `reassign` (answer flipped): `current` reassigned to the other type
  0 to 6 neutral statements after its first assignment (`current =
  set()`, ..., `current = ""` -> ` +=`); fitting 0, 2, 4, 6, held-out
  1, 3, 5.

Counts: fitting 336 variants + 32 originals (168 + 16 each way),
held-out 248 (124 each way). Per group, fitting / held-out: decoy_init
80 / 60, decoy_near 80 / 60, decoy_prefix 48 / 32, far_init 64 / 48,
reassign 64 / 48.

**Coverage.** "Some `set()` / `""` earlier", "the nearest one", "one
on a line with a `current...` name" and "the first assignment of
`current`" each fail on at least one group; what works on all of them
is the last assignment of exactly `current`. Not covered: renaming
`current` (this task holds it fixed), other initialisations (`set(x)`,
`str()`, `''`), and a type change through a call (`current =
set(current)`).

**Doubtful cases.** `reassign` with 0 statements between
(`current = set()` then `current = ""`) is unidiomatic but its answer
is unambiguous; kept. Neutral statements inside an `__init__` are
plain locals; harmless. Original 15/31 indexes `current[-1]`, which a
set does not support (in the original prompt); unchanged. No variant
left out apart from name collisions.

**Examples:** every prompt, decoded and grouped, is in
`full_set_or_string_fixedvarname_beeg.md` of the build directory. Two:

```python
# reassign, from 7 (answer ' +=')
def generate_solutions(num_solutions, num_tasks):
    current = set()
    count = 0
    limit = 100
    step = 1
    current = ""

    for _ in range(num_solutions):
        solution = [generate_task_data(num_tasks) for _ in range(num_tasks)]
        current
# decoy_near, from 14 (answer .add)
    def collect_item(self, item):
        msg = ""
        self.current
```
