"""The embedding tables: which features a token switches on, and their
initial values.

Every embedded feature is one EVENT (token v, offset s): "token v
appeared s positions ago", s < cfg.embed_win. No two events share an id, so
every embedded feature has exactly one meaning. The layer-0 stream at
position t is the concatenation over s < embed_win of token x_{t-s}'s
feature at offset s. Id layout: id = embed_win * perm(v) + s, perm a
random permutation of the vocabulary drawn from cfg.seed_supports. Initial
values: N(0, decay^2s) (init.init_embed_values).

With learned meta-latents (cfg.embed_metas; the recipe, embed_win = 1;
seam/meta_rewire.py) a token's row is its own feature plus up to
embed_meta_k meta features, tokens and metas sharing one random id order
(build_learned_tables). Slots a token does not use hold -1 (pads);
model.embed turns pads into value-0 entries under the top E ids, and layer
0's widening merge treats zeros as empty slots (a zero is an absent
feature).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class EmbedTables:
    supports: torch.Tensor      # [V, E] int32 feature ids, -1 = pad
    values: torch.Tensor | None  # [V, E] fp32 initial values (None: recipe)
    slot_offset: torch.Tensor   # [E] int64, the offset s of each slot
    n_ids: int                  # embedded ids (all < n_ids)
    meta_ids: torch.Tensor | None = None  # [M] int64 ids of the meta
    # features (offset 0), the candidate targets of seam/meta_rewire.py


def _layout_ids(sizes: list[int], n_off: list[int],
                seed: int) -> list[torch.Tensor]:
    """ids[l] [sizes[l], n_off[l]] int64: the feature id of event (l, i, s)
    for groups of nodes l (the last group: the tokens), all nodes in one
    random order, each node's events on consecutive ids."""
    g = torch.Generator().manual_seed(seed)
    L = len(sizes) - 1
    ids = [torch.empty(sizes[l], n_off[l], dtype=torch.int64)
           for l in range(L + 1)]
    # one order over every node, tokens first (so a meta-free layout draws
    # exactly randperm(vocab))
    lv = [L] + list(range(L))
    width = torch.cat([torch.full((sizes[l],), n_off[l], dtype=torch.int64)
                       for l in lv])
    pos = torch.randperm(width.numel(), generator=g)   # node -> rank
    start = torch.empty_like(width)
    start[torch.argsort(pos)] = torch.cumsum(width[torch.argsort(pos)], 0) \
        - width[torch.argsort(pos)]
    o = 0
    for l in lv:
        st = start[o:o + sizes[l]]
        ids[l] = st[:, None] + torch.arange(n_off[l])[None, :]
        o += sizes[l]
    return ids


def build_learned_tables(cfg) -> EmbedTables:
    """cfg.embed_metas learned meta-latents (seam/meta_rewire.py): tokens
    and metas share one random id order; row v = [v's own feature, up to
    cfg.embed_meta_k metas], empty slots -1. Values: 1 for the token's own
    feature, cfg.meta_e0 for a membership. "seed" memberships are written
    by meta_rewire.seed_metas (they need the token frequencies)."""
    V, M, R = cfg.vocab_size, cfg.embed_metas, cfg.embed_meta_k
    if cfg.embed_win != 1:
        raise ValueError("embed_metas needs embed_win = 1")
    ids = _layout_ids([M, V], [1, 1], cfg.seed_supports)
    tok, meta = ids[1][:, 0], ids[0][:, 0]
    sup = torch.full((V, 1 + R), -1, dtype=torch.int64)
    sup[:, 0] = tok
    val = torch.zeros(V, 1 + R)
    val[:, 0] = 1.0
    if cfg.meta_init == "random":
        g = torch.Generator().manual_seed(cfg.seed_supports + 7919)
        pick = torch.stack([torch.randperm(M, generator=g)[:R]
                            for _ in range(V)])
        sup[:, 1:] = meta[pick]
        val[:, 1:] = cfg.meta_e0
    return EmbedTables(sup.to(torch.int32), val,
                       torch.zeros(1 + R, dtype=torch.int64), V + M,
                       meta_ids=meta.clone())


def build_tables(cfg) -> EmbedTables:
    if cfg.embed_metas:
        return build_learned_tables(cfg)
    W = cfg.embed_win
    ids = _layout_ids([cfg.vocab_size], [W], cfg.seed_supports)[0]
    return EmbedTables(ids.to(torch.int32), None, torch.arange(W),
                       cfg.vocab_size * W)
