"""Which selections rank by the signed value instead of its magnitude
(cfg.pos_sel, a model change; default none).

Every top-k in the model ranks by |x| ("AbsTopK"): a feature can be
selected at either sign, and the two signs of one id tend to mean
different things. A site listed here ranks by max(x, 0) instead: positive
candidates by size, non-positive ones tie at the bottom (they fill
leftover room in id order, as exact zeros do today) -- and the site's
output is then clamped so that no negative value leaves it.

Sites: "ncap" (the MLP's neuron cap, kernels/cuda/agg_select.cu), "gate"
(the MLP's output selection, cuda/gate_fwd.cu, with the output values
clamped at zero in kernels/gated_sparse_mlp.py), "attn" (the merges of positional and retrieved proposals
into the attention slots, cuda/stream_ops.cu, clamped the same way, and
the value write's coefficients; the proposal stages before the merge keep
|x|, see heads.topk_abs).

The CUDA kernels take it as a compile-time macro (SEAM_POS_SEL: its own
build per mode, no run-time branch); one process holds one mode, set from
the config when the model is built (model.SeamModel) through the
SEAM_POS_SEL environment variable, which the reference paths read too.
"""

from __future__ import annotations

import os

SITES = ("ncap", "gate", "attn")


def parse(s: str) -> tuple:
    out = tuple(x for x in (s or "").replace(" ", "").split(",") if x)
    if out == ("all",):
        out = SITES
    bad = [x for x in out if x not in SITES]
    if bad:
        raise ValueError(f"pos_sel: unknown site(s) {bad}; known {SITES}")
    return tuple(x for x in SITES if x in out)


def set_mode(s: str) -> None:
    os.environ["SEAM_POS_SEL"] = ",".join(parse(s))


def on(site: str) -> bool:
    return site in os.environ.get("SEAM_POS_SEL", "").split(",")


def defs(site: str) -> tuple:
    return ("SEAM_POS_SEL",) if on(site) else ()
