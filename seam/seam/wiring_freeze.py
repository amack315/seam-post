"""The wiring freeze: once no table can swap again, stop the rewiring
bookkeeping and free it.

WHY. Every table (the gate, W_Q, the drive table a1s, the push table)
swaps an edge only when its swap coin falls below
swap_test.allowed(step, total, cfg.rw_swap_end), a half cosine that is
EXACTLY 0.0 from step rw_swap_end x total on (0.75 at the recipe). After
that, everything that only feeds a swap is dead work: the evidence the
backward passes accumulate onto the tracked shadows (the gate's
gate_bwd evidence, W_Q's, the drive table's sm_ev, the push table's
push_ev), the nomination races into the reservoirs, the between-steps
refreshes (evidence decay, admissions, prices, in-degree counts, the
cross-rank evidence averages), and the buffers that hold it all (at the
recipe's width 128: the drive table's 256 tracked slots per row of
evidence, second moments, ages, grace flags and reservoir dominate, tens
of GB per GPU and about half of a checkpoint).

WHEN. frozen(step, total, end) is true when allowed(step) == 0.0. The
swaps of refresh `step` (model.rewire_step(step), called after
opt.step()) are decided against allowed(step), and allowed never rises
again, so evidence collected at step s or later can only change a swap
if allowed(s) > 0. train.py calls freeze_model() at the TOP of the first
iteration whose step is frozen (also right after a resume past it), i.e.
between steps (rank identity). Nothing dropped feeds the forward pass or a
weight update, so the training that follows is the one without the
freeze; only the bookkeeping is gone. The decision is a function of
(step, total, end) alone, identical on every rank.

WHAT. freeze_block() deletes, per block, every buffer in TRACK_RE (the
four tables' tracked sets and their evidence, ages, reservoirs, grace
flags and price state) and the cached race / pack attributes. The
evidence paths then switch themselves off, because each one already
tests for its buffer (block._gate_ev, the sm / push packs,
block._qk_ev_packs, heads' W_Q evidence), and model.rewire_step /
qk_rewire_step skip their refreshes (model.wiring_frozen). Kept: the
live tables (adj, a1s, a2s, push_b, wq_adj, adj_qk), every weight, the
gate's own Adam moments (gadj_m / gadj_v: the gate's Adam keeps
stepping when it is not on EdgeAdam), the push weight floor, the visit
tiers, the learned-category state (seam/meta_rewire.py has its own end,
meta_end, and its own tapping rule).

The gate's live wiring `adj` is a NON-persistent buffer while tracking
exists (the checkpoint carries it as adj_track's first mlp_delta
columns, model._canonicalize_gate_tracking); freezing makes it
persistent. That key is the marker of a frozen checkpoint: a block
whose state dict holds `adj` (never present otherwise) is frozen by its
load pre-hook (install_load_hook) before its keys are matched, so a
frozen checkpoint loads into a freshly built model, through train.py's
resume as through SeamModel.from_state_dict / eval_ckpt. A checkpoint
written before the freeze loads as before (and train.py freezes it at
the first frozen step).

SEAM_POSTFREEZE_REF=1 (read per call of frozen) keeps the old path:
tracking and refreshes run to the end of training. That is the reference
of tests/test_wiring_freeze.py. EQUIVALENCE, as checked: on CPU (where
the reference collects no evidence) weights, wiring and optimizer state
are bitwise equal across the freeze and across resumes on either side
of it. On CUDA a training step is NOT bitwise reproducible even without
the freeze (MEASURED, 2x H200: two copies of one model differ
at step 0 by ~1e-8 in the gate / W_Q / attention gradients, atomics in
the backward, and the loss readout differs at ~1e-6), so the CUDA check
is: every block's output stream bitwise equal with and without the
bookkeeping, every gradient within the reference's own run-to-run spread
(cross / within <= 1.17 over 5 samples each), the wiring unchanged by
frozen steps, and a frozen state dict reloading as frozen.
"""

from __future__ import annotations

import os
import re

import torch

# per-block buffers that only the rewiring rules read (local names)
TRACK_RE = re.compile(
    r"^("
    r"adj_track|ev_track|ev2_track|age_track|track_filter|res_track|grace"
    r"|a[12]_(track|ev|ev2|age|res|grace|price)"
    r"|push_(track|ev|ev2|age|res|grace|price)"
    r"|qk_(adj_track|ev|ev2|age|res|grace)(_q)?"
    r"|(gate|wq)_price"
    r")$")

# cached per-block attributes derived from the tracking state
_CACHES = ("_sm_track_pack", "_a1_racew", "_filt_fresh")


def frozen(step: int, total_steps: int, end_frac: float) -> bool:
    """No refresh at `step` or later can swap (swap_test.allowed is 0),
    unless SEAM_POSTFREEZE_REF=1."""
    if os.environ.get("SEAM_POSTFREEZE_REF"):
        return False
    from seam.swap_test import allowed
    return allowed(step, total_steps, end_frac) == 0.0


def is_frozen(block) -> bool:
    return bool(block.__dict__.get("_wiring_frozen", False))


@torch.no_grad()
def freeze_block(block) -> int:
    """Drop the block's tracking buffers; make `adj` persistent. Returns
    the bytes freed. Idempotent."""
    freed = 0
    for name in list(block._buffers):
        if TRACK_RE.match(name):
            t = block._buffers.pop(name)
            block._non_persistent_buffers_set.discard(name)
            if t is not None:
                freed += t.numel() * t.element_size()
    for name in _CACHES:
        block.__dict__.pop(name, None)
    if "adj" in block._buffers:
        block._non_persistent_buffers_set.discard("adj")
    block.__dict__["_wiring_frozen"] = True
    return freed


def freeze_model(model) -> int:
    """freeze_block on every block; returns the bytes freed (per rank)."""
    n = sum(freeze_block(b) for b in model.blocks)
    model.__dict__["_wiring_frozen"] = True
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return n


def install_load_hook(block) -> None:
    """Freeze the block before its keys are matched when the state dict
    being loaded is a frozen one (it carries the block's `adj`)."""
    def hook(state_dict, prefix, local_metadata, strict, missing_keys,
             unexpected_keys, error_msgs):
        if prefix + "adj" in state_dict and not is_frozen(block):
            freeze_block(block)
    block._register_load_state_dict_pre_hook(hook)


def ckpt_frozen(state_dict) -> bool:
    """A model state dict written after the freeze."""
    return any(k.startswith("blocks.") and k.split(".")[-1] == "adj"
               for k in state_dict)
