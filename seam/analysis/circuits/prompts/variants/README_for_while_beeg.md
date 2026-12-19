# for_while_beeg

**The task.** The snippet stops right after a loop keyword and a name,
`for queue` or `while queue`, where the name is a collection built a few
lines up (a queue, heap, stack, ...). After `for NAME` the next token is
` in` (the loop variable comes before the iterable); after `while NAME`
it is `:` (the name is the whole condition). The real rule: which loop
keyword opened the line. Pairs `i` / `i+16` differ only in the keyword
(`i < 16` while, `i >= 16` for).

**Shortcuts considered.**
* *The keyword sits 1-3 tokens back* (always right before the name;
  the names are 1-3 tokens). A circuit that reads "the token two back"
  breaks once the name is long. Plausible.
* *Specific names*: queue, heap, stack, H, q, ... Plausible for a small
  circuit (some names may favour `while`).
* *A `for` / `while` / ` in` token anywhere in the recent context*
  instead of the one that opened this line: two originals (13, 14)
  already have a `for ... in` a few lines up of a `while` prompt; most
  have none. Plausible.
* *The name was defined as a collection*: the same in both forms, so
  not a separating cue.

**Augmentations.** From each of the 16 pairs, both forms:
* `rename_short` / `rename_long` (both answers): the loop name renamed
  everywhere in the snippet (its definition and uses too), names of
  1-3 / 4-9 tokens (1-29 characters), so the keyword is 2-10 tokens
  back. 11 names sorted by token count and split alternately: fitting
  tasks, open_set, to_process, remaining_work_items,
  unexplored_frontier_cells, items_waiting_for_processing (1, 2, 3, 4,
  8, 9 tokens); held-out Q, worklist, nodes_to_visit,
  pending_jobs_queue, next_batch_of_nodes_to_expand (2, 3, 4, 7, 8
  tokens (sizes are token counts).
* `rename_kw` (both answers): names whose FIRST token is a keyword
  token: ` in` (indices / inbox), ` for` (forwarded_msgs /
  forward_queue), ` while` (while_queue / while_stack). `for inbox`
  has ` in` right before the answer and `while forward_queue` has
  ` for` one token after the real keyword. One name per keyword on each
  side (fitting first, held-out second above).
* `decoy` (both answers): a line or block inserted right before the
  last line at its indentation, every decoy before both forms. Fitting:
  a finished `for k in range(3):` loop, a finished `while not ready:`
  loop, a comment ending in `for`, a comment ending in `while`.
  Held-out: a generator expression `total = sum(v for v in values)`, a
  finished `while i < 10:` loop, two other comments ending in `for` /
  `while`.
Counts: fitting 416 variants + 32 originals (96 short, 96 long, 96 kw,
128 decoy), held-out 384 (64 short, 96 long, 96 kw, 128 decoy); every
group half ` in`, half `:`.

**Coverage.** The distance from keyword to answer now runs 2-10 tokens
for both answers; names are new and every name occurs in both forms;
keyword tokens appear inside names and in the line(s) just before the
last line, with either answer. What stays constant: the keyword is the
first token of the last line, and the name is a plain identifier.
Not covered: `for` with a tuple target (`for a, b`) or `while` with a
longer condition (`while not queue`, `while len(queue) > 0`), which
have no counterpart in the other form; loops that are not at the start
of the line.

**Doubtful cases.** None left out. `for NAME` where NAME is the
collection itself (`for queue in`) rebinds the collection; it is the
originals' convention, kept. `while NAME` with a freshly renamed name is
as natural as the original. The rename uses whole-word replacement; no
new name collides with a word already in a snippet (checked).

**Examples** (last lines; every prompt in `full_for_while_beeg.md`):
* rename_short: `        while open_set` -> `:`; `        for open_set` -> ` in`
* rename_long: `        while items_waiting_for_processing` -> `:`; `        for nodes_to_visit` -> ` in`
* rename_kw: `    inbox = deque()` / `    inbox.append((x, y, day))` / `    for inbox` -> ` in`; `        while while_queue` -> `:`
* decoy: `        for k in range(3):` / `            print(k)` / `        while queue` -> `:`;
  `    # keep looping while` / `    for H` -> ` in`
