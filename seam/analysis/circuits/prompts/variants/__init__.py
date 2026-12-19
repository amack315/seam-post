"""Varied prompts per task, third version: one module per task (analysis
only). See ../README.md for the rules every module follows.

A task module `variants/<task>.py` defines

    TASK = "<task name in the task file>"
    def make(rows, enc, tok1) -> list[dict]

rows: the task's original prompts (dicts from the task file: idx, ids,
right, wrong, right_str, wrong_str, plus "text" = the decoded prompt).
enc: the tinypython_2k tokenizer; tok1(s): the single token id of s, or
None when s is not one token.
Each returned dict is one variant:
    side   "fit" or "heldout"
    group  the kind of prompt (circuit_run --group-loss compares groups)
    text   the prompt text, ending where the model predicts the answer
    right, wrong   token ids (the task's answer pair, either order)
    label  unique within the task, e.g. "<group>_<value>_<source idx>"
    value  what was varied (a name, a decoy, ...): fit and held-out values
           must not overlap
    size   optional number describing the value (e.g. its length): the
           held-out sizes must lie within the fitting sizes' range
The originals are added to the fitting side by build.py (groups
orig_<answer>); a module returns variants only.
"""
