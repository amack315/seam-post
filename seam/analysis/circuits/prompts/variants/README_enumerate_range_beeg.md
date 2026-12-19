# enumerate_range_beeg

**The task.** A `for` loop header stops right before the iterable. With
two loop variables (`for i, x in`) the next token is ` enumerate`; with
one (`for x in`) it is ` range`. The real rule: count the loop variables.

**Shortcuts considered.**
* *A comma within a few tokens before `in`* (found in the published SEAM
  circuit: right on all 32 originals, wrong whenever the comma is 8 or
  more tokens back). The originals use short names, so the comma is
  always 2-3 tokens back.
* *Specific variable names* (`i`, `x`, `idx`): the originals use few.

**Augmentations.** From every original, the loop header is rewritten:
* `two_short` / `two_long` (answer ` enumerate`): `for <first>, NAME in`,
  NAME 1-11 / 12-40 characters, so the comma is 2 to ~11 tokens back.
* `one_short` / `one_long` (answer ` range`): `for NAME in`, from
  enumerate prompts (the answer flips) and from range prompts.
16 names, sorted by length and split alternately: 8 fitting, 8 held-out,
both covering 1-40 characters. Each name occurs in both forms, so a
circuit that always answers one way fails half the prompts of every name.

**Coverage.** The comma distance now varies over the whole range in both
answers' contexts, and the names are new; the remaining cue that works
everywhere is the number of variables. Not covered: other loop forms
(`for (a, b) in`, tuple unpacking of three) and other iterables before
the header; the originals have neither.

**Doubtful cases.** None: both answers are standard Python idiom for
these headers (` range` for a single variable is the task's convention,
as in the originals).
