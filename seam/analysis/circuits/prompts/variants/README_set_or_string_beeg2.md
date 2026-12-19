# set_or_string_beeg2

**The task.** A variable (a different one per prompt, sometimes
`self.<name>`) starts a line inside a loop or function. If it was
initialised as `set()` the next token is `.add`; if as `""` it is ` +=`.
The real rule: look up how THIS variable was last initialised.

**Shortcuts considered.**
* *`set()` / `""` occurs somewhere earlier*, not tied to the variable (the
  published SEAM circuit took a form of this: "does ` set` occur
  earlier"; it got the decoy prompts wrong).
* *The variable's own name* (16 different names in the originals).
* *The distance back to the initialisation.*
* *The first rather than the last initialisation.*

**Augmentations.** The module is `set_or_string_fixedvarname_beeg.py`
(the same prompt form with the name fixed to `current`; see its README for
the groups' details) adapted to a different variable per prompt:
* `decoy_init` / `decoy_near`: another variable of the other type
  assigned right after the initialisation / right before the last line.
  9 name pairs. Answer unchanged.
* `decoy_prefix`: the decoy's name starts with the prompt's own variable
  (`graph_str = ""` next to `graph = set()`). 5 suffix pairs.
* `rename`: the variable renamed everywhere in the snippet, 17 names of
  3-21 characters.
* `far_init`: 1-7 neutral statements after the initialisation.
* `reassign`: the variable reassigned to the other type 0-6 statements
  later; the answer flips.
Every value is applied to both members of a source pair (both answers).
Lists sorted by length / count and split alternately; every group is
exactly half each answer.

**Coverage.** A cue that works on every group has to tie the type to the
variable that ends the prompt and take its last assignment: a decoy of
the other type sits at the start, near the end, or under a name sharing
the variable's prefix; the name itself varies; the distance varies; and a
later reassignment overrides the first. Not covered: initialisation
through other expressions (`set(x)`, `str()`, a function's return), and a
type that only follows from usage.

**Doubtful cases.** Names already used in a prompt are skipped for it.
Reassigning with no statement in between is unidiomatic but unambiguous.
