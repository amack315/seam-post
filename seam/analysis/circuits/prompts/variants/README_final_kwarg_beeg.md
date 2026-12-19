# final_kwarg_beeg

**The task.** A `def` signature stops right after its last parameter's
name. The next token is `=None` (the parameter gets a default) or `):\n`
(the signature closes). Two things decide it. (1) Python syntax: if an
earlier parameter of the same signature has a default, the last one
must have one too (a parameter without a default cannot follow one
with a default); 11 of the 16 `=None` originals are of this kind.
(2) Consistency: in the other 5 `=None` originals (0, 4, 6, 11, 14) no
earlier parameter of the current signature has a default, but earlier
definitions of the same function gave this parameter `=None`. The 16
`):\n` originals have no default anywhere in the prompt.

**Shortcuts considered.**
* *`=None` occurs anywhere earlier in the prompt* (separates all 32
  originals: every `=None` prompt contains one, no `):\n` prompt does).
  The most plausible shortcut.
* *`=None` within a few tokens before the end*: works on the 11 forced
  originals only, not on the 5 copied ones, so not a full shortcut.
* *The last parameter's name* (`kwargs`, `label`, `current`, ...): the
  originals use one name per pair.
* *The function's name*: shared by both members of a pair, no cue.

**Augmentations** (each value sorted by length and split alternately
into fitting / held-out; odd-length lists, so the fitting side holds
the shortest and the longest).
* `rename_plain` (answer `):\n`): a `):\n` original with the last
  parameter renamed (11 names, 1-21 characters: `x`, `obj`, `timeout`,
  `default_encoding_name`, ...).
* `rename_forced` (answer `=None`): a forced `=None` original (an
  earlier default in the same signature) with the last parameter
  renamed the same way. Breaks the name shortcut: every name occurs
  with both answers.
* `add_default_near` (answer `=None`, flipped): a `):\n` original with
  `=None` added to the parameter just before the last one, last
  parameter renamed. The only `=None` in the prompt is now in the
  current signature, and Python forces the answer.
* `add_default_far` (answer `=None`, flipped): the same with `=None` on
  every earlier parameter except `self` (signatures with at least two
  such parameters).
* `decoy_def_near` (answer unchanged): an unrelated function of the
  OTHER kind inserted right before the current `def`, same indentation:
  `def NAME(value=None, extra=None): return value` in `):\n` prompts,
  `def NAME(value, extra): return value` in `=None` prompts (with
  `self, ` inside a class). 7 decoy names, 3-21 characters. Breaks
  "`=None` anywhere earlier".
* `decoy_def_far` (answer unchanged): the same decoy before the FIRST
  `def` at the current one's indentation (prompts with at least two
  such definitions), so the copied definitions sit between decoy and
  answer.

Counts: fitting 510 variants + 32 originals (`=None` 315 + 16,
`):\n` 227 + 16), held-out 411 (`=None` 244, `):\n` 167). Per group,
fitting / held-out: rename_plain 95 / 80, rename_forced 65 / 55,
add_default_near 83 / 70, add_default_far 39 / 35, decoy_def_near
128 / 96, decoy_def_far 100 / 75.

**Coverage.** "`=None` anywhere earlier" fails on decoy_def (`):\n`
prompts with a defaulted function right above) and on add_default is
right only because the `=None` is now in the current signature; "the
last parameter's name" fails because every name takes both answers. The
cue left that works everywhere: does the current signature already
have a default, else do earlier definitions of this function give this
parameter one. Not covered: the copied case is not varied by renaming
(see below); defaults other than `None` (the answer pair is `=None`);
keyword-only parameters after `*` (no default forced).

**Doubtful cases left out.**
* Renaming the last parameter in the 5 copied `=None` originals: with a
  new name the earlier definitions no longer show this parameter
  defaulted, so `=None` is no longer clear.
* Removing the defaults from a forced `=None` original's current
  signature: earlier definitions of the same function may still show
  defaults, so either answer is defensible.
* `add_default` on original 16/0 (only `self` before the last
  parameter) and on 22/6 (`lottery_odds(n, m, *, p`: `p` is
  keyword-only, so a default on `m` does not force one on `p`).
* `add_default_far` of original 19 equals `rename_forced` of original
  3 for the same name: kept once (as rename_forced).
* `):\n` is the convention, never forced: any signature can take a
  default. The `):\n` variants keep the originals' situation (no
  default in the current signature or in earlier definitions of this
  function); the decoy function is unrelated by name and arguments.

Prompts over 254 tokens lose whole leading lines (originals 3, 5, 14,
19 and 21 are long); a variant whose edit would be cut off is dropped.

**Examples:** every prompt, decoded and grouped, is in
`full_final_kwarg_beeg.md` of the build directory (`build.py`).
Two, the end of each:

```python
# add_default_near, from 28 (answer =None)
class Command(InstantCommand):
    def __init__(self, robot, timeout=None, config
# decoy_def_near, from 16 (answer ):\n)
    def close(self, current):
        if current is not None:
            current.set_mode("notifycurrent")

    def run(self, value=None, extra=None):
        return value

    def reset(self, current
```
