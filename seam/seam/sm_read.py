"""The GatedSparseMLP's read table on the rows an output can be
(cfg.sm_read_core_rows; a memory change, not a model change).

WHY. The read table a2 / g2 has one row per OUTPUT feature j: z_j gathers
the neurons a2[j, :] with weights g2[j, :], and it is read only at the
gate's selected outputs `oi` (kernels/gated_sparse_mlp.py, sst_tread_*).
Under head attention every output is a CORE id (< m_core = cfg.m_write):
  * the gate's candidates are its adjacency's targets (gate_scores:
    cand = adj[idx]; cuda/gate_fwd.cu likewise, and a token with fewer
    distinct candidates than K_out pads with its last real one), and every
    row of the gate, core or attention, targets core ids only
    (heads.init_head_gate; slot 0 of an attention row (i, h) is core i);
  * the gate's rewiring can only bring in targets that were outputs: its
    tracked shadows start in [0, m_write) (block.Block) and its nominees
    are the token's selected outputs (cuda/gate_bwd.cu term C: s_oi);
so the m - m_core = 524,288 rows of the attention ids are never gathered,
get no gradient, no rewiring evidence (cuda/sm_track.cu indexes a2's
tracked set by the same `oi`) and no nominee, never swap (the swap test
needs ev2 > 0) and are never stepped by EdgeAdam (it steps rows with a
nonzero gradient only; a tier micro-step of a zero-gradient row changes
nothing). MEASURED on a 26,000-step run of the recipe (24 layers): every
one of those rows of a2s, g2s and a2_track equals its construction value
bit for bit, a2_ev / ev2 / res / grace and the rows' EdgeAdam state
(mom, R, n_src) are exactly zero. At the recipe that is 403M of 1,425M
parameters and, with the a2_* buffers and the optimizer rows, 20.2 GB of
the 72.2 GB training checkpoint (52.0 GB trimmed; the inference-only slim
file 11.5 -> 8.2 GB; MEASURED). The drive table a1 / g1 (rows = INPUT features,
which include attention ids) and the gate (rows = every id) keep m rows.

WHAT THE TRIMMED MODEL KEEPS EXACTLY. Two things in the rewiring read the
WHOLE read table, not just the rows they refresh, and see the inert rows:
  1. the install weight of a promoted edge is capped by its neuron's mean
     live |g2| over the whole table (swap_test.mean_abs_by_target), which
     averages over the 524,288 inert rows' construction weights too;
  2. the a2 in-degree readout (rw_price.Pricer -> profile_stats, logged
     every rw_stats_every steps) counts their edges.
Both are integer sums (|g| in 2^-32 fixed point, edge counts), so the
inert rows' share is kept as three per-layer constants -- the "ghost":
a2_ghost_s [n_h] (sum of the fixed-point |g2|), a2_ghost_c [n_h] (edge
counts per neuron) and a2_ghost_n [2] (the fixed-point total and the
edge count, for the mean's fill value) -- computed once from the inert
rows (at construction from the full init draw, on load from an m-row
checkpoint) and added to the trimmed table's sums: the same integers, so
the same floats. And the per-row hash draws of a refresh (the anneal coin
swap_test.row_coin) are indexed by a row's POSITION in the [layers x due
rows] gather, so the trimmed refresh draws the coins of the full due-row
list and keeps those of its core rows (core due rows are a prefix of each
layer's ascending due rows). The refresh's admission / promotion counters
(logged ratios) get the inert rows' exact contribution added
(sm_rewire.refresh: they test no swap, have t = 0 shadows, admit nothing).
Not reproduced: the inert rows' own a2_age (it ticked, nothing reads it),
and prices on the a2 table (they hash row positions over the whole table;
config.py refuses the combination).

LOADING. An m-row state dict (every checkpoint written before this
switch) loads into a trimmed model by keeping its first m_write rows
(load_pre_hook; EdgeAdam.load_state_dict slices its row state the same
way, after checking the dropped rows are zero); a trimmed state dict
loads into an untrimmed model by padding with this process's
construction rows (which are what those rows hold in any run).
"""

from __future__ import annotations

import warnings

import torch

# per-block state with one row per read-table row (output feature)
ROW_KEYS = ("a2s", "g2s", "a2_track", "a2_ev", "a2_ev2", "a2_res", "a2_age",
            "a2_grace")
GHOST_KEYS = ("a2_ghost_s", "a2_ghost_c", "a2_ghost_n")


def trimmed(cfg) -> bool:
    return cfg.sm_read_rows < cfg.m


@torch.no_grad()
def ghost_of(a2_rows: torch.Tensor, g2_rows: torch.Tensor, nh: int):
    """(s [nh] int64, c [nh] int64, n [2] int64) of the inert rows: exactly
    swap_test.mean_abs_by_target's integer sums over them (first = 0)."""
    t = a2_rows.reshape(-1).long()
    q = (g2_rows.abs().reshape(-1).double() * 2.0 ** 32).round().long()
    s = torch.zeros(nh, dtype=torch.int64, device=t.device) \
        .index_add_(0, t, q)
    c = torch.zeros(nh, dtype=torch.int64, device=t.device) \
        .index_add_(0, t, torch.ones_like(t))
    n = torch.stack([q.sum(), torch.tensor(q.numel(), device=t.device)])
    return s, c, n


def register_ghost(block, cfg, a2_full, g2_full) -> None:
    """The ghost buffers of a trimmed, rewired block, from the full
    construction draw (persistent: a trimmed checkpoint carries them)."""
    r = cfg.sm_read_rows
    s, c, n = ghost_of(a2_full[r:], g2_full[r:], cfg.sm_nh_eff)
    block.register_buffer("a2_ghost_s", s, persistent=True)
    block.register_buffer("a2_ghost_c", c, persistent=True)
    block.register_buffer("a2_ghost_n", n, persistent=True)


def ghost(block):
    """swap_test.mean_abs_by_target's `ghost` of a block: (s, c, q_total,
    edge count as a host int: no read-back), or None (untrimmed / frozen
    wiring)."""
    s = getattr(block, "a2_ghost_s", None)
    if s is None:
        return None
    n_edges = (block.cfg.m - block.a2s.shape[0]) * block.a2s.shape[1]
    return s, block.a2_ghost_c, block.a2_ghost_n[0], n_edges


def load_pre_hook(module, state_dict, prefix, local_metadata, strict,
                  missing_keys, unexpected_keys, error_msgs) -> None:
    """Block load hook: bring the read table's row state in `state_dict`
    to this block's row count (module docstring, LOADING)."""
    cfg = module.cfg
    own = getattr(module, "a2s", None)
    k2 = prefix + "a2s"
    if own is None or k2 not in state_dict:
        return
    r_own, r_sd = own.shape[0], state_dict[k2].shape[0]
    if r_own == r_sd:
        if r_own == cfg.m:
            for k in GHOST_KEYS:
                state_dict.pop(prefix + k, None)
        return
    if r_own < r_sd:
        # m-row checkpoint -> trimmed model: the ghost from ITS inert rows
        if ghost(module) is not None and prefix + GHOST_KEYS[0] \
                not in state_dict:
            s, c, n = ghost_of(state_dict[k2][r_own:],
                               state_dict[prefix + "g2s"][r_own:],
                               cfg.sm_nh_eff)
            for k, v in zip(GHOST_KEYS, (s, c, n)):
                state_dict[prefix + k] = v
        ev2 = state_dict.get(prefix + "a2_ev2")
        if ev2 is not None and bool(ev2[r_own:].bool().any()):
            warnings.warn(f"{prefix}a2_ev2 has evidence on rows >= "
                          f"{r_own}: the read rows being dropped were in "
                          "use (seam/sm_read.py)")
        for k in ROW_KEYS:
            v = state_dict.get(prefix + k)
            if v is not None and v.shape[0] == r_sd:
                state_dict[prefix + k] = v[:r_own]
        return
    # trimmed checkpoint -> untrimmed model: pad with construction rows
    for k in ROW_KEYS:
        v = state_dict.get(prefix + k)
        mine = getattr(module, k, None)
        if v is not None and mine is not None and v.shape[0] == r_sd:
            state_dict[prefix + k] = torch.cat(
                [v, mine[r_sd:].detach().to(v.device, v.dtype)])
    for k in GHOST_KEYS:
        state_dict.pop(prefix + k, None)


def resize_rows(src: torch.Tensor, rows: int, what: str) -> torch.Tensor:
    """EdgeAdam row state of an m-row checkpoint to `rows` rows: the tail
    must be zero (never stepped) when dropped; zeros when added."""
    n = src.shape[0]
    if n == rows:
        return src
    if n > rows:
        if bool(src[rows:].bool().any()):
            raise RuntimeError(f"EdgeAdam {what}: rows >= {rows} hold state; "
                               "they cannot be dropped (seam/sm_read.py)")
        return src[:rows]
    return torch.cat([src, src.new_zeros((rows - n,) + tuple(src.shape[1:]))])
