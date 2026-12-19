# Varied prompts per task

**Why.** A circuit is found on a task's prompts and must reproduce the
model's answer on them. With only the 32 prompts OpenAI released per task
(16 pairs that differ by one edit), a small circuit can pass by keying on
a cue that happens to separate those 32 prompts but is not what the model
does: on enumerate_range, "a comma a few tokens before `in`" instead of
"two loop variables". We found such shortcuts in 3 of 4 tasks looked at
closely. The fix: many more prompts per task, varied exactly where a
shortcut could hide, split into a fitting side (used to find the circuit)
and a held-out side (used only to test it), and a pass mark the circuit
must meet on every kind of prompt separately.

**Where the prompts come from.** `originals/tasks.jsonl` of the Hugging
Face dataset aemack/seam-circuit-tasks: per task, the 32 prompts of Gao et
al. 2025 (their released csp_yolo2 visualisation files;
`../search/csp_tasks.py` extracts them), as tinypython_2k token ids, with
the right and wrong next token. Each prompt is a Python snippet that stops exactly where the next
token decides the task. Variants are edits of these snippets.

## One module per task

`variants/<task>.py` defines `TASK` and `make(rows, enc, tok1)`, returning
the variants (fields in `__init__.py`). `variants/enumerate_range_beeg.py` is
the reference. `build.py` adds the originals, checks, and writes
the files. Each module comes with `README_<task>.md` (below).

## Rules (the checker enforces the ones marked *)

1. **The answer stays unambiguous.** A Python programmer reading the
   variant must agree on the right next token. Edit only what the
   variation is about; when an edit is meant to flip the answer, set the
   new answer. If in doubt, leave the variant out and say so in the
   README.
2. **Every value appears with both answers.*** The thing varied (a name,
   a decoy, a distance) must occur in prompts with either answer.
   Otherwise a circuit that always gives one answer passes all prompts
   with that value (the flaw an earlier var_swap set had: every held-out prompt answered
   with the first name).
3. **Both sides are balanced*:** at least 30% of prompts each way.
4. **Held-out differs only in which values, not in their range.** Split
   the list of values alternately after sorting by the property that
   could matter (length, distance, ...), so both sides cover the same
   range; give `size` so the checker can see it.* (Holding out only the
   longest names would test length, not names.)
5. **Fitting and held-out values do not overlap.*** Same group kinds on
   both sides.
6. **Groups have 8 or more prompts*** and name a kind of variation (and,
   where useful, a level of it: short / long).
7. **Prompts stay under 255 tokens** (longer ones lose their start).
8. **Do not change what the task is.** Variants test the same rule as
   the originals, under other surface forms.

## README_<task>.md, per task

* **The task** in one paragraph: what decides the answer, in plain words.
* **Shortcuts considered:** the cheap cues that separate the 32 originals
  without the real rule (a specific token, a position, a name, a
  distance, a token that only occurs with one answer, ...), and which
  ones are plausible.
* **Augmentations:** each group, what it varies, which shortcuts it
  breaks, how many prompts, how fitting and held-out values were split.
* **Coverage:** why these groups together leave no cheap cue that works
  on all of them; what is NOT covered and why.
* **Doubtful cases** left out or flagged.
* Two decoded examples per group (or a pointer to `full_<task>.md`).
