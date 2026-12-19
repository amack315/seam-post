"""SeamConfig: every shape and knob of a SEAM model (Sparse Edge,
Associative Memory-based transformer). Derived quantities are properties
so they cannot drift; `analytic_param_count` is asserted exactly by
model.py at construction.

Knobs marked ARCH KNOB change what the model computes (not how fast): a
change to one is a model change, never part of a speedup. Everything under "engineering" is semantics-free and may be tuned
freely.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

_VALID = {
    "dtype": {"bf16", "fp32"},
    "backend": {"reference", "cuda"},
    "mlp": {"gated_sparse"},
    "gate_mode": {"off", "rms"},
    "gate_adj_init": {"random", "powerlaw"},
    "qk_adj_init": {"random", "powerlaw"},
    "out_norm": {"rms", "l1", "median"},
    "out_sel": {"sum_abs", "abs_sum"},
    "wq_ev_norm": {"chan", "row"},
    "sm_a1_init": {"uniform", "powerlaw"},
    "embed_order": {"random"},
    "meta_init": {"seed", "random", "none"},
}

_TORCH_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}

# Options that earlier versions of this code had and no longer build. A
# checkpoint stores every SeamConfig field of the code that wrote it
# (ck["config"]), so the published checkpoints still carry these keys, each
# at the value below (the option off). SeamConfig.from_dict drops them and
# refuses a checkpoint that has any of them at another value: that model
# used an option this code does not have. _ANY: a setting of an option
# that another, still validated field selects (sm_agg, mlp); dropped
# whatever its value.
_ANY = object()
_REMOVED = {
    "sm_race_rounds": _ANY,       # sm_agg "race" (an approximate drive)
    "sm_race_buckets": _ANY,
    "embed_meta_offsets": (),     # a fixed TokenDAG of meta-latents
    "dres_rank": 0,               # a dense residual stream
    "dres_read": False,
    "sm_delta_sched": "",         # narrowing the drive table during a run
    "H": _ANY,                    # mlp "gated_bottleneck": a dense hidden
                                  # layer's width
}


@dataclass
class SeamConfig:
    # --- shapes ---
    m: int = 262144           # feature dictionary size (>= the embedded ids + 2K)
    K: int = 128              # l0 of the residual stream (features per position)
    L: int = 32               # layers
    T: int = 1024             # training sequence length
    d: int = 1024             # parity-code width (the pool hash h lives in R^d)
    vocab_size: int = 50257
    vocab_size_padded: int = 50304

    # --- attention: value write ---
    pool: int = 32            # top-`pool` stream features by |x_hat| form the
                              # pool hash h and are the candidates for the
                              # value write and for K/Q selection. Scoring
                              # the pool instead of the full K-wide stream
                              # is the cost lever (+2.7% vs +24% of a step).
    nu: int = 4               # value features written per token (ledger
                              # width). 4 beat 8 at every eval (-0.014 nats
                              # @1B) and halves the ledger. ARCH KNOB.
    rho: float = 0.999        # fixed per-token decay used ONLY when no decay
                              # head is passed (fp64 oracle suites); the
                              # model always learns rho_t from the pool hash.
    rho_init_lo: float = 0.99   # decay-head init: decay RATES spread
    rho_init_hi: float = 0.9995 # log-uniformly across layers from lo (layer
                              # 0, fast) to hi (layer L-1, slow), the mamba2
                              # dt-init convention. A uniform init at 0.999
                              # left the head untrained (gradient ~1e-3).
    rho_mode: str = "hashed"  # "hashed": rho_t from the pool hash (w_rho,
                              # b_rho). "layer" (a MODEL
                              # CHANGE, head attention only): one learned
                              # decay per layer, exp(-softplus(b_rho)), the
                              # same for every token (w_rho unused).
    value_sel: str = "wv"     # the value write's scores (head attention).
                              # "wv": <phi_j, W_V h> (the pool hash). MODEL
                              # CHANGES, no hash: "top":
                              # the pool coefficient c_j itself (no
                              # parameters); "diag": (1 + value_diag_scale
                              # * u_j) * c_j with one learned u per core
                              # feature and layer (v_diag, starts at 0).
    pos_sel: str = ""         # comma list of selections that rank by the
                              # signed value instead of |value| and let no
                              # negative value out: "ncap", "gate", "attn",
                              # or "all" (kernels/selmode.py). ARCH KNOB.
    gate_init_pos: bool = False  # under pos_sel "gate": off-diagonal gate
                              # init |N(0, std)| instead of N(0, std).
                              # NEGATIVE (5e8): with every vote
                              # positive the hub targets' votes add up
                              # instead of cancelling and win slots at
                              # every position: val 5.8102 at step 100
                              # against 5.7326 symmetric (recipe 5.7253),
                              # 3.9064 final. Kept as the ablation.
    pos_ste: bool = False     # under pos_sel "gate": an output zeroed
                              # because its value came out <= 0 (its gate
                              # positive) still takes the gradient when
                              # that gradient asks for a larger value.
                              # NEGATIVE (5e8, on the positive
                              # init): slots stay filled (99.8% against
                              # 91%) and it led by 0.004-0.009 to step 700,
                              # then the gradient norm climbed (4 against
                              # 0.15) and it finished 3.9175 against
                              # 3.9064: the push on a zeroed output has no
                              # effect on the forward until it crosses
                              # zero, so nothing bounds it.
    mlp_over: int = 0         # the MLP computes this many extra outputs
                              # (the next candidates by gate) and writes
                              # the K_core largest VALUES (|value| unless
                              # pos_sel "gate"): the selection is then on
                              # what would be written, not on the vote
                              # alone, and under pos_sel an output zeroed
                              # for its value gives its slot to the next
                              # candidate. ARCH KNOB.
    value_diag_scale: float = 1.0  # multiplies v_diag's learning rate
                              # (AdamW's step is scale-free in the gradient)
    kv_rho_min: float = 0.97  # floor on the learned per-token decay. The
                              # scan keeps state in the sequence-start frame
                              # (deposits carry exp(-sum log rho)); without a
                              # floor a head that drifts to real forgetting
                              # overflows fp32 (rho 0.94 mean -> e^63,
                              # squared in grads). 0.97 bounds the T=1024
                              # exponent at e^31 while allowing e^-15
                              # forgetting per 512-token chunk.

    # --- attention: sparse keys/queries ---
    qk_delta: int = 32        # K/Q adjacency fan-out per stream feature; slot
                              # 0 is the identity (at init keys/queries ~= the
                              # pool), the rest per qk_adj_init.
    qk_k: int = 32            # keys/queries SELECTED per token (AbsTopK over
                              # the pool*qk_delta candidate union). Key
                              # coefficients are unit-normalized per token (a
                              # key's magnitude multiplies its memory in every
                              # later readout); query scale is free.
    qk_adj_init: str = "powerlaw"  # non-identity slots: "powerlaw" draws
                              # targets ~ (j+1)^-gate_adj_alpha, so hub
                              # features guarantee q/k INTERSECTION at init
                              # (sparse-exact scores have no crosstalk: no
                              # intersection, no score, no gradient).
                              # "random" is the coverage control.
    qk_tied: bool = True      # one adjacency for both sides (structural q/k
                              # intersection). False = separate adjacencies
                              # and rewiring stacks per side, selected in two
                              # passes (~+0.5% step); a retrieval CUE target
                              # need not be a good FILING target. ARCH KNOB.
    qk_rewire: bool = False   # learn the K/Q adjacency (qk_rewire.py: the
                              # gate rewiring stack on the selection module).
    qk_track: int = 64        # tracked fan-out per row (qk_delta live slots +
                              # shadow slots accumulating evidence)
    qk_admit: int = 2         # reservoir admissions per row per phase
    qk_rewire_every: int = 32 # per-row phase length in steps
    qk_refresh_batch: int = 8 # refresh events are processed every this many
                              # steps in one batched pass (per-step calls
                              # cost ~0.9 s/step in host syncs)
    qk_ev_decay: float = 0.05 # shadow-evidence EMA decay per phase
    qk_res_p: int = 32        # nomination reservoir width per row

    # --- attention: head-labelled mode (seam/heads.py) ---
    attn_heads: int = 0       # n_h > 0: head-labelled attention. The
                              # dictionary is m_core core ids plus one copy
                              # of the first m_head per head (attention ids
                              # m_core + h * m_head + i);
                              # m is derived. The stream is K_core core
                              # slots then K - K_core attention slots; the
                              # MLP writes core only. Replaces K/Q
                              # selection by keys = the pool and factorized
                              # queries (W_Q [m_core, qk_delta], channel mix
                              # A); qk_k is the query count. ARCH KNOB.
    m_core: int = 0           # core ids (attn_heads > 0)
    m_head: int = 0           # core ids each head can label: attention
                              # features (i, h) exist for i < m_head (the
                              # embedded ids come first); 0 = m_core
    head_vmap: str = "off"    # value map sigma_h: core id -> head-h slot
                              # [0, m_head), the attention id of (i, h)
                              # being m_core + h * m_head + sigma_h(i)
                              # (seam/heads.py build_vmap). "off": sigma_h
                              # (i) = i, ids >= m_head have no attention
                              # feature. "hash": EVERY core id (tokens and
                              # categories included) hashed into [0,
                              # m_head), a different balanced hash per
                              # head. "drop": the identity
                              # below m_head and no slot above, through the
                              # map's code path: the "off" model, kept as
                              # the equivalence check's configuration.
                              # ARCH KNOB.
    K_core: int = 64          # core stream slots (attn_heads > 0)
    pos_window: int = 32      # positional window S (tokens back)
    pos_k: int = 32           # core features per past token in the window
    pos_out: int = 64         # positional proposals merged per token
    key_attn: int = 8         # attention-channel share of the pool / keys
    q_floor: int = 2          # queries reserved per key channel
    out_kv: int = 64          # decode: values kept by sum over channels |z|
    out_kc: int = 16          # per-channel decode winners before the mix
    head_alpha: float = 0.5   # A init: 1 on the diagonal, alpha elsewhere
    head_attn_in: float = 1.0 # A init: columns of attention input channels
                              # scaled by this (core inputs keep 1)
    head_attn_off: float = -1.0  # >= 0: the off-diagonal entries of those
                              # columns start at head_alpha * this instead
                              # (the diagonal keeps head_attn_in)
    pool_split: bool = False  # unit-normalize the pool's core and attention
                              # parts separately (each to norm 1/sqrt 2)
    head_beta: float = 0.25   # W_out init background
    out_norm: str = "rms"     # scale of retrieved outputs before gamma_attn:
                              # rms | l1 | median (heads.scale_out)
    attn_reserve: int = 0     # attention slots guaranteed to the strongest
                              # retrieved outputs at the merge (0 = none)
    out_sel: str = "sum_abs"  # decode's value selection key: sum_g' |z(v, g')|
                              # (sum_abs) or |sum_g' z(v, g')| (abs_sum: the
                              # single-channel read's magnitude)
    pos_dedupe: bool = True   # positional: sum a window feature's offsets
                              # before selecting (True) or select per
                              # occurrence and sum only the selected ones
    q_dedupe: bool = True     # queries: sum a target's (pool entry, slot)
                              # pairs before selecting (True), or select
                              # per pair (the read sums duplicates anyway)
    sel_bf16: bool = False    # head attention's wide selections (positional,
                              # queries, decode) on bf16 keys
    wq_ev_norm: str = "row"   # W_Q evidence input scale: the whole pool
                              # row at unit RMS (row), or each input
                              # channel's entries on their own (chan: an
                              # earlier form)
    copy_readout: bool = True # logit(v) += beta_h |x_hat(tok(v), h)|

    # --- attention: state and decode ---
    kv_cap: int = 128         # max (value, coeff) entries per key row
    kv_evict_every: int = 512 # eviction cadence in tokens. SEMANTIC: rows are
                              # exact and uncapped within a chunk and capped
                              # to kv_cap at each boundary by decayed |coeff|
                              # (ties value-id ascending). Must equal C_chunk.
    kv_grace_frac: float = 0.0  # fraction of kv_cap reserved at a boundary
                              # for the top entries first written in that
                              # chunk (protection from immediate eviction)
    K_out: int | None = None  # decode winners merged per token; None -> K
    gate_mode: str = "off"    # optional decode noise gate: "rms" drops
                              # candidates with |score| <= gate_c * RMS of the
                              # legal scores. Off in the recipe. ARCH KNOB.
    gate_c: float = 2.0

    # --- MLP ---
    mlp: str = "gated_sparse" # the MLP (one kind): GatedSparseMLP -- a learned
                              # sparse gate G [m, mlp_delta] picks the
                              # output support, edge tables a1/g1 [m,
                              # sm_delta] drive neurons and the push table
                              # (or the read table a2/g2) carries them to the
                              # outputs; every table is a sparse edge list,
                              # no dense weight exists.
    mlp_delta: int = 8        # gate fan-out per feature (slot 0 = identity).
                              # ARCH KNOB.
    gate_init_std: float = 0.1  # off-diagonal gate init. Zero is a trap: an
                              # unselected candidate gets no gradient, so a
                              # zero edge is never selected and frozen for
                              # the run; 0.1 lets the 2-3 sigma tail compete
                              # with the weakest identity slot.
    gate_adj_init: str = "powerlaw"  # gate wiring: "powerlaw" targets ~
                              # (j+1)^-gate_adj_alpha make low ids hubs (a
                              # dense workspace core shared across layers);
                              # "random" is iid.
    gate_adj_alpha: float = 1.0
    adj_strata: bool = False  # power-law adjacency init (gate, K/Q) stratified
                              # into embedded events [0, embed_n_ids) and free
                              # features [embed_n_ids, m): each stratum gets
                              # adj_free_share / 1 - that of the draws, a
                              # power law within (init._strata_powerlaw).
                              # ARCH KNOB.
    adj_free_share: float = -1.0  # free-stratum share of draws; < 0: its
                              # size share (equal mean in-degree)
    gate_track: int = 32      # tracked fan-out per row: mlp_delta live slots
                              # plus Top-KAST shadows that accumulate gradient
                              # while invisible to the forward. Shadows are
                              # what lets hard thresholding move: a new edge
                              # enters at g=0 and cannot win a magnitude
                              # comparison in one step.
    gate_admit_every: int = 4 # admission (reservoir -> shadows) fires every
                              # this many refresh events
    gate_admit: int = 2       # admissions per row per admission event
    rewire: bool = True       # learn the gate's and the sparse MLP's
                              # wiring (tracked shadows + the swap test);
                              # False = frozen wiring (no tracking buffers).
                              # K/Q has its own switch, qk_rewire. ARCH KNOB.
    rw_swap_end: float = 0.75 # swap allowance: a half cosine from 1 at step 0
                              # to 0 at this fraction of the run, frozen after
                              # (seam/swap_test.py). ARCH KNOB.
    rw_t0: float = 2.0        # swap test: a shadow is significant when
                              # G^2 > rw_t0^2 F. ARCH KNOB.
    rw_trial: float = 2.0     # swap test: refresh windows of evidence a live
                              # edge needs before it can be dropped
    rw_max_swaps: int = 1     # swap test: swaps per row per refresh (greedy
                              # pairs, seam/swap_test.py). ARCH KNOB. Worth
                              # tuning later: 4 with refresh_every 8 gained
                              # 0.036 / 0.001 at seeds 1338 / 1339 at 24
                              # layers; not adopted.
    gate_ev_decay: float = 0.05   # shadow-evidence EMA decay (horizon ~20
                              # refreshes; integration across refreshes is
                              # what buys selection quality)
    gate_props: int = 8       # nomination reservoir slots per row (how ids
                              # outside a row's tracked set get in)
    gate_lr: float = 0.005    # lr of the gate's own Adam (train/train.py
                              # --gate-lr); gadj is stepped by
                              # model._gate_rewire_step, not by the main
                              # optimizer, because a swapped slot's moments
                              # must be zeroed in place
    refresh_every: int = 32   # per-row phase length in steps for the gate and
                              # the sparse-MLP edge-table rewiring
    # Tracked-shadow admission (gate, K/Q, a1s / a2s; docs/ARCHITECTURE.md
    # section 8, "Learning the wiring").
    rw_worthless_t: float = 0.0  # >0: at each admission ALSO replace every
                              # out-of-grace shadow whose t-statistic is below
                              # this (uncapped; up to the valid nominees). A
                              # random target on a busy row still collects
                              # random-sign evidence (t ~ |N(0,1)|, mean 0.8),
                              # so the test is "t below noise", not "t == 0"
    rw_grace_steps: int = 0   # >0: a newly admitted shadow is shielded from
                              # eviction for this many steps (rounded up to
                              # whole admissions); 0: one admission (legacy).
                              # In steps so faster admission does not shorten it
    rw_race: bool = False     # shared-draw race nomination (seam/rw_race.py,
                              # kernels/cuda/rw_race.cuh): one Exp draw per
                              # (token, target) shared by all source rows,
                              # every survivor competes (no top-32 cut),
                              # tracked targets skipped, buckets re-salted
                              # per admission window. False = legacy A-Res.
    rw_stats_every: int = 0   # collect admission / promotion statistics every
                              # this many steps (host syncs); 0 = off
    # GatedSparseMLP
    sm_nh: int = 0            # neurons; 0 -> m
    sm_delta: int = 8         # drive fan-out per feature (a1/g1 [m, sm_delta])
    sm_d2: int = 0            # read fan-in per output feature (a2/g2 [m,
                              # sm_d2]); 0 -> sm_delta
    sm_a1_init: str = "uniform"  # drive targets: "powerlaw" (~ (n+1)^-sm_alpha:
                              # low-id neurons become integrator hubs) or
                              # "uniform". The read table is aligned with the
                              # drive at init.
    sm_alpha: float = 1.0
    sm_agg: str = "sort"      # how the drive sums and selects its neurons:
                              # "sort" (sst_fwd, kernels/cuda/sparse_mlp.cu)
                              # or "bitmap" (kernels/cuda/agg_select.cu,
                              # sort-free: the same list)
    sm_lookup: str = "search"  # how the read and the backward find a
                              # target in the token's kept-neuron list:
                              # "search" (binary search) or "bitmap" (a
                              # bitmap + rank over the neuron ids; the same
                              # positions, so the same numbers; sm_nh <=
                              # 2^17); "bitmap-fused" also takes the drive
                              # backward's input gradients from the same
                              # walk (a different fixed summation order:
                              # equal at rounding, not bit for bit)
    sm_agg_cap: int = 0       # bitmap: dense table entries per token. 0 ->
                              # uncapped up to K * sm_delta = 4096, measured
                              # from the tokens' distinct driven neurons
                              # above that; > 0 fixed. A SPEED knob for
                              # large fan-outs: tokens over the cap are
                              # redone at full size
                              # (kernels/agg_select.bitmap_plan)
    sm_ncap: int = 0          # >0: keep only the top-ncap driven neurons per
                              # token by |u| (the [N, K*sm_delta] neuron list
                              # is the site's cost; 1024 is 4x thinner at
                              # K=128, sm_delta=32)
    sm_gp_init: float = 1.0   # gamma_p init = this x gamma_mlp_init
    ws_rank: int = 0          # >0: the linear workspace of rank r inside the
                              # gated sparse MLP (seam/workspace.py; the
                              # recipe uses 128); 0 = absent
    ws_e_init: float = 1.0    # workspace E init: N(0, ws_e_init^2 / r)
    mlp_out: str = "read"     # how neurons reach the outputs (gated_sparse):
                              # "read" = the read table a2s/g2s (rows =
                              # outputs); "push" = the push table push_b /
                              # push_w (rows = neurons, push_c core targets
                              # each; seam/push_mlp.py; a model change, not
                              # the recipe)
    push_c: int = 32          # push: targets per neuron
    push_price_kind: str = ""  # push: "" | zipf | util: prices on the push
                              # table ONLY, independent of rw_price_kind (which
                              # is global over rw_price_tables); same beta / s /
                              # max / sig, no integral state
    push_free_only: bool = False  # push: targets only free ids (init + rewiring)
    free_home: int = 0        # > 0 (or -1 = free ids // L): HOME SETS. Layer l's
                              # starting gate targets (slots 1.., live and
                              # shadow) are drawn from its home set, the
                              # free_home free ids with the smallest hash
                              # (id, l) (init.home_ids): a layer's new
                              # features start in a namespace of their own,
                              # dense enough that input votes collide.
                              # Start only: rewiring may use any free id.
                              # Needs gate_free_only. ARCH KNOB.
    free_home_push: bool = False  # free_home: the push table's starting
                              # targets and shadows from the same home set
                              # (needs push_free_only)
    gate_free_only: bool = False  # gate: every edge but the fixed slot 0 (a
                              # core row's identity, an attention row's core
                              # id) targets free ids [embed_n_ids, m_write)
                              # only, at init (live + shadow slots) and in
                              # rewiring (reservoir nominees below
                              # embed_n_ids discarded before admission).
                              # Token / category ids are then carried only
                              # by slot 0; the MLP creates free ids alone.
                              # ARCH KNOB.
    push_indeg_cap: int = 0   # push: >0 = a target (core id) holding this many
                              # push edges (in its layer) takes no new ones: the
                              # swap test vetoes shadows onto it (absolute count;
                              # the read table's fixed fan-in is 32)
    push_switch: bool = False  # push: SWITCHED roles (seam/push_mlp.py): key
                              # z_push + lam s_self, value res + z (gamma_p +
                              # gamma_mlp p); torch selection
    push_switch_lam: float = 1.0  # push_switch: lam (self-vote weight in the key)
    push_beta_init: float = 0.0  # push: beta (key p + beta z, value + beta z)
    push_beta_learn: bool = False  # push: beta a learned scalar per layer
    push_beta_floor: float = 0.0  # push: beta clamped to >= this after each
                              # step when learned
    push_init: str = "drivers"  # push: starting targets ("drivers" | "tied")
    push_w0: float = 0.0      # push tied: slot-0 weight (0 = 1 / sqrt(push_c))
    push_tie_slots: int = 7   # push tied: gate slots 1..this vote for the
                              # preferred ids of the neurons the row drives
    push_tie_lambda: float = 1.0  # push tied: those votes' weight / g1s
    push_tie_every: int = 256  # push: tie_rate readout cadence (steps; 0 off)
    sm_track: int = 64        # rewiring: tracked slots per row (live + shadows)
    sm_res_p: int = 32        # rewiring: nomination reservoir buckets per row
    sm_race_every: int = 1    # rewiring: the race runs on micro-batches with
                              # index % sm_race_every == 0 (evidence on all).
                              # ARCH KNOB.
    sm_indeg_cap: float = 0.0  # rewiring: >0 = a neuron whose a1 in-degree is
                              # >= this x the mean (m sm_delta / sm_nh) takes
                              # no new drive edge (sm_rewire.refresh). 0 =
                              # off. ARCH KNOB.
    sm_read_core_rows: bool = False  # MEMORY, no semantic effect: the read
                              # table a2/g2 and everything that shadows its
                              # rows (a2_* rewiring buffers, EdgeAdam row
                              # state) keep only the m_write rows an MLP
                              # output can be (under attn_heads the MLP
                              # writes core ids only, so rows m_core..m are
                              # never read). Old m-row state loads by
                              # slicing (seam/sm_read.py)
    # wiring balance by prices (seam/rw_price.py; ARCH KNOBS, all off at
    # rw_price_kind = "")
    rw_price_kind: str = ""   # "" off | "zipf" (target in-degree ~ rank^-s)
                              # | "util" (marginal cost of deg log deg)
    rw_price_tables: str = "a1,gate"  # the priced tables (a1, a2, gate, push, wq = head attention's W_Q)
    rw_price_s: float = 1.0   # zipf: the target profile's exponent (0 flat)
    rw_price_beta: float = 0.0  # proportional gain: price = beta x log
                              # (in-degree / target), stateless
    rw_price_eta: float = 0.0  # zipf: integral gain per sweep of the table
                              # (dual ascent; state in the checkpoint)
    rw_price_neg: bool = False  # zipf: signed prices (subsidise under-use)
    rw_price_sig: bool = True  # the price also raises the significance bar
                              # (swap_test.decide); False: it only
                              # re-weights gain and saliency (inert as a
                              # veto: NEGATIVE, swap_test.decide)
    rw_price_max: float = 8.0  # |price| bound, nats
    rw_price_adm: bool = False  # priced admission (rw_price.Pricer.refuse)
    rw_price_seed: int = 0    # reservoir buckets per row and admission
                              # reserved for under-used targets
    # degree normalisation of the drive table's rewiring (a1 only; with
    # --rw-price-kind util --rw-price-nosig as the gain / saliency scale;
    # seam/swap_test.py decide(sal_floor=), sm_rewire.race_weights; ARCH
    # KNOBS, 0 = off)
    rw_sal_floor: float = 0.0  # a live a1 edge's curvature F is at least
                              # this x the row's mean live F (an edge
                              # into a never-kept neuron has F = 0 and
                              # would be dropped first)
    rw_deg_race: float = 0.0  # the a1 race's target factor is scaled by
                              # ((mean in-degree + 1) / (in-degree + 1))
                              # ^ this (nominations favour thin neurons)

    # --- embedding ---
    embed_win: int = 4        # ONE feature per (token, offset < embed_win)
                              # event, id = embed_win * perm(token) + offset
                              # (perm: a seed_supports permutation of the
                              # vocab): the embedding is exactly
                              # monosemantic and ids >= vocab * embed_win are
                              # never embedded. The layer-0 stream is
                              # embed_win wide; layer 0's attention merge
                              # widens it to K (attention.merge_attention:
                              # slots no live winner fills are zero-valued
                              # entries under unique ids). Replaced the
                              # window embedding (32 random copies per
                              # event) and beat frequency-ordered ids; both
                              # removed.
                              # ARCH KNOB.
    embed_win_decay: float = 0.9  # value init std of offset s = decay^s (a
                              # recency prior; uniform init sat at the
                              # unigram floor)
    embed_order: str = "random"  # id layout: "random" (every token's / meta's
                              # events on consecutive ids, in random order;
                              # the only layout)
    embed_n_ids: int = 0      # embedded feature ids [0, embed_n_ids) (set by
                              # SeamModel from the embedding tables)
    embed_width: int = 0      # layer-0 stream width E (embedding table
                              # columns). 0 -> embed_win; with learned
                              # meta-latents the model fills it from the
                              # tables (1 + embed_meta_k).

    embed_metas: int = 0      # LEARNED meta-latents (seam/meta_rewire.py):
                              # this many core ids are metas, shuffled in
                              # among the token ids; a token switches on its
                              # own feature plus up to embed_meta_k metas
                              # with positive learned values (clamped at 0),
                              # and WHICH metas is learned when meta_rewire
                              # is on. Needs embed_win = 1.
                              # ARCH KNOB.
    embed_meta_k: int = 16    # meta slots per token
    embed_lr_mult: float = 1.0  # learning-rate multiplier of the embedding
                              # values (train/optim.py::param_groups)
    meta_init: str = "seed"   # "seed": meta a starts with one member (the
                              # training loop passes the most frequent
                              # tokens); "random": every token starts with
                              # embed_meta_k random metas; "none": no
                              # memberships (with meta_rewire off: one
                              # positive feature per token, the floor)
    meta_e0: float = 0.4      # a new membership's value, x the token's own
    meta_rewire: bool = False  # learn the memberships (seam/meta_rewire.py)
    meta_src: str = "acs"     # evidence sources (seam/meta_rewire.py): a =
                              # the readout gradient against the meta's
                              # code at the token's own position; c = window
                              # co-activity (exact gradient at live
                              # attention copies); s = alignment of the
                              # token's readout gradient with the members';
                              # b (the meta's head copies' codes at the next
                              # pos_window positions) and t (alignment on
                              # the next tokens' output rows) are built but
                              # not used: b was at chance, t is not a
                              # gradient of the loss
    meta_every: int = 8       # steps between checks
    meta_b_every: int = 1     # source b / c evidence on every n-th
    meta_c_every: int = 1     # micro-batch (throughput)
    meta_admit: int = 1       # admissions per token per check
    meta_cap: int = 64        # ... and new members per meta per check
    meta_size_cap: int = 768  # ... and members per meta in all (0 = none)
    meta_start: int = 96      # first check (evidence from 4 checks before)
    meta_z0: float = 4.0      # admit a non-member at a score >= this (the
                              # largest of 2048 unrelated scores is ~3.5)
    meta_zswap: float = 5.5   # ... in place of a member of a full row at a
                              # score >= this; 0 = never replace
    meta_zdrop: float = 3.0   # remove a member whose TRUE gradient says
                              # "smaller" (relative to the token's other
                              # memberships) at this z; 0 = only when its
                              # value reaches 0
    meta_decay: float = 0.9   # evidence kept per check
    meta_restart: bool = True  # a token's evidence restarts when its
                              # memberships change (the next admission is
                              # scored against what the last one left
                              # unexplained)
    meta_grace: int = 32      # steps a new member cannot be replaced
    meta_min_cnt: float = 8.0  # occurrences in the evidence before a token
                              # is scored
    meta_zswap_out: float = -100.0  # a full row's member is replaced only
    #                           if its own true-gradient z is at least this
    #                           (default: off, the least wanted one goes)
    meta_fade: float = 0.0    # > 0: a member the gradient wants gone is
    #                           scaled by this per verdict instead of being
    #                           removed, until below meta_fade_floor x own
    meta_fade_floor: float = 0.1
    meta_q_win: int = 32      # source q: how many later positions' gradients
    #                           are summed for a token
    meta_keep: int = 0        # > 0: THE WORTH RULE (meta_rewire "WORTH").
    #                           A token keeps at most this many members
    #                           past their trial; the embed_meta_k -
    #                           meta_keep further slots are trial slots. A
    #                           nominee enters a free slot without
    #                           displacing anyone; when a row holds more
    #                           than meta_keep members past their trial, the
    #                           one the quadratic model prices lowest goes.
    #                           Replaces meta_zswap / meta_zdrop / meta_fade
    meta_tenure: bool = False  # with meta_keep: THE SWAP TEST ON
    #                           MEMBERSHIPS (meta_rewire "TENURE"). A new
    #                           member is a shadow that happens to be live:
    #                           it is ON TRIAL until its own gradient says
    #                           "larger" at meta_t0 standard errors and its
    #                           gain beats the saliency of the row's
    #                           weakest tenured member (or the row has
    #                           fewer than meta_keep tenured); it is then
    #                           installed at the quadratic model's best
    #                           value. A trial member whose evidence is
    #                           weak (z < 1) after meta_grace steps leaves.
    #                           Tenured members leave only by a swap
    meta_remove: bool = True  # tenure: a trial member whose gradient says
    #                           "smaller" at meta_t0 standard errors is
    #                           removed. False: nothing is removed on
    #                           evidence; a member leaves only when the
    #                           optimizer has taken its value to 0 (values
    #                           are clamped at 0, and a zero is an absent
    #                           feature), when a nominee replaces it (weak
    #                           trial members, weakest first) or by a swap
    meta_t0: float = 2.0      # worth rule: a member whose best value is 0
    #                           is removed if its gradient sum is this many
    #                           standard errors from 0 (the swap test's t0)
    meta_curv: float = 1.0    # worth rule: scale on the curvature (the sum
    #                           of squared per-occurrence gradients)
    meta_wsum: float = 0.0    # worth rule, > 0: in the similarity sources
    #                           (s, q) a meta's direction is the sum of
    #                           its members' vectors WEIGHTED by
    #                           (worth / mean worth)^this, so members the
    #                           model does not depend on do not define
    #                           the meta (0 = every member counts alike)
    meta_whatif_at: int = 0   # > 0: at this step run the WHAT-IF test
    #                           (train.py meta_whatif): candidates switched
    #                           on at random positions in a no-gradient
    #                           forward pass, loss compared per position
    meta_ablate_at: int = 0   # > 0: at this step, delete groups of members
    #                           and measure the loss (train.py meta_ablate)
    meta_deflate: float = 0.0  # similarity sources (s, q) score the part of
    #                           the token's vector its current metas do
    #                           not explain (meta_rewire._deflate); 1 = full
    meta_freeze_at: int = 0   # from this step on: no checks, no evidence
    #                           (a diagnostic: what is rewiring still worth?)
    meta_log_top: int = 3000  # log every change on this many commonest
    #                           tokens (meta_changes.jsonl); 0 = none
    meta_end: float = 0.75    # admissions wind down (half cosine) to 0 at
                              # this fraction of the run
    meta_hide: int = 0        # > 0: the estimator's test. Hide this many
                              # memberships per token, rewire nothing, log
                              # where the estimate ranks the hidden ones

    # --- readout ---
    unembed_d: int | None = None  # readout densify width d_u (None -> d):
                              # logits have rank <= d_u and only the LAST
                              # densify widens, so 4096 costs one [*, d_u] x
                              # [d_u, V] GEMM and a [m, d_u/32] sign table,
                              # nothing per layer. ARCH KNOB.
    evict_dump: bool = False  # a merge-evicted incumbent's value is deposited
                              # via the unembed parity code into a dense
                              # per-position accumulator added to the
                              # readout's densified input (both merge sites
                              # per layer; learned scales evict_alpha [2]).
                              # The sparse stream stays exact top-K; only
                              # already-lost mass survives, visible to the
                              # unembed alone. ARCH KNOB.
    evict_fused: bool = False # deferred-deposit implementation of evict_dump:
                              # ONE densify over all sites' deposits after
                              # the block stack instead of 2L accumulator
                              # read-modify-writes (-26% tok/s naive)

    # --- seeds and scales ---
    seed_phi: int = 2024      # attention parity-code table
    seed_unembed_hash: int = 0  # unembed parity-code table (independent
                              # crosstalk from attention's)
    seed_supports: int = 2718 # frozen embedding supports
    seed_init: int = 1337     # parameter init
    gamma_attn_init: float | None = None   # None -> 1/sqrt(2L)
    norm_eps: float = 0.0

    # --- engineering (no semantic effect) ---
    C_chunk: int = 512        # scan chunk width; == kv_evict_every
    C_score: int = 128        # token tile for decode selection
    n_cand: int | None = None  # value ledger width; None -> T * nu
    cand_cap: int = 512       # decode compaction width (0 = pure radix)
    dtype: str = "bf16"
    backend: str = "reference"      # "cuda": fused Triton/CUDA kernels
    checkpoint_attention: bool = True
    checkpoint_heads: bool = False  # recompute the whole head-attention
                              # half in backward (attn_heads; memory)

    @classmethod
    def from_dict(cls, d: dict) -> "SeamConfig":
        """The config stored in a checkpoint (ck["config"]): fields of
        options this code no longer has (_REMOVED) are dropped if they hold
        the value that means "off", refused otherwise."""
        d = dict(d)
        for k, off in _REMOVED.items():
            if k not in d:
                continue
            v = d.pop(k)
            if off is _ANY:
                continue
            # (a tuple field may come back as a list, or "" from a
            # command-line string)
            same = (list(v or ()) == list(off) if isinstance(off, tuple)
                    else v == off)
            if not same:
                raise ValueError(
                    f"checkpoint config has {k}={v!r}: that option is not in "
                    f"this code (only {k}={off!r}, i.e. off, loads)")
        return cls(**d)

    def __post_init__(self):
        if self.attn_heads:
            if not self.m_head:
                self.m_head = self.m_core
            self.m = self.m_core + self.attn_heads * self.m_head
        for name, valid in _VALID.items():
            if getattr(self, name) not in valid:
                raise ValueError(f"{name}={getattr(self, name)!r} not in "
                                 f"{sorted(valid)}")
        for name in ("m", "K", "L", "T", "d", "pool", "nu", "C_chunk",
                     "C_score", "vocab_size", "vocab_size_padded",
                     "qk_delta", "qk_k", "kv_cap", "mlp_delta", "sm_delta",
                     "embed_win"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not self.nu <= self.pool <= self.K:
            raise ValueError("require nu <= pool <= K (the value write is a "
                             f"subset of the pool, the pool of the stream); "
                             f"got {self.nu}, {self.pool}, {self.K}")
        if self.vocab_size * self.embed_win > self.m:
            raise ValueError(
                f"the embedding needs vocab * embed_win = "
                f"{self.vocab_size * self.embed_win} <= m = {self.m}")
        if self.embed_width < 0 or (not self.embed_metas and
                                    self.embed_width not in (0, self.embed_win)):
            raise ValueError("embed_width must be 0 or, without learned "
                             "metas, embed_win")
        if not self.embed_win < self.K or not self.embed_width < self.K:
            raise ValueError("embed_win and embed_width must be < K (layer "
                             "0's attention widens the stream to K)")
        if 2 * self.K > self.m:
            raise ValueError("m must be >= 2K (attention.fill_dead draws "
                             "filler ids from the top 2K of the dictionary)")
        if self.d % 32:
            raise ValueError("d must be a multiple of 32 (packed code words)")
        if not 0.0 < self.rho <= 1.0:
            raise ValueError("rho must be in (0, 1]")
        if self.vocab_size > self.vocab_size_padded:
            raise ValueError("vocab_size_padded must be >= vocab_size")
        if self.qk_k > self.pool * self.qk_delta:
            raise ValueError(f"qk_k={self.qk_k} exceeds the candidate union "
                             f"pool*qk_delta={self.pool * self.qk_delta}")
        if self.qk_rewire and self.qk_track <= self.qk_delta:
            raise ValueError(f"qk_track={self.qk_track} must exceed "
                             f"qk_delta={self.qk_delta} (shadow slots)")
        if self.C_chunk != self.kv_evict_every:
            raise ValueError(
                f"C_chunk == kv_evict_every is required (got {self.C_chunk} "
                f"!= {self.kv_evict_every}): eviction is defined at chunk "
                "boundaries")
        if self.rho_mode not in ("hashed", "layer"):
            raise ValueError(f"rho_mode={self.rho_mode!r}")
        if self.value_sel not in ("wv", "top", "diag"):
            raise ValueError(f"value_sel={self.value_sel!r}")
        if not 0.0 <= self.kv_grace_frac <= 1.0:
            raise ValueError("kv_grace_frac must be in [0, 1]")
        if self.unembed_d is not None and (
                self.unembed_d < 1 or self.unembed_d & (self.unembed_d - 1)):
            raise ValueError(f"unembed_d={self.unembed_d} must be a power "
                             "of two (densify kernel tiling)")
        if self.evict_fused and not self.evict_dump:
            raise ValueError("evict_fused is an implementation of "
                             "evict_dump -- enable evict_dump")
        if self.gate_track < self.mlp_delta:
            raise ValueError(f"gate_track={self.gate_track} must be >= "
                             f"mlp_delta={self.mlp_delta}")
        if self.rewire and self.gate_track <= self.mlp_delta:
            raise ValueError("gate rewiring needs shadow slots: "
                             "gate_track > mlp_delta")
        if self.mlp_out not in ("read", "push"):
            raise ValueError(f"mlp_out={self.mlp_out!r}")
        if self.push_switch and self.mlp_out != "push":
            raise ValueError("push_switch needs mlp_out=push")
        if self.mlp_out == "push":
            if self.push_init not in ("drivers", "tied"):
                raise ValueError(f"push_init={self.push_init!r}")
            if self.push_c < 1 or self.push_c > 64:
                raise ValueError("push_c must be in [1, 64]")
            if "gate" not in self.pos_sel_sites:
                # the push key is max(p + beta z, 0) (seam/push_mlp.py)
                raise ValueError("mlp_out=push needs pos_sel with 'gate'")
            if self.push_switch and (self.push_beta_learn
                                     or self.push_beta_init != 0.0):
                raise ValueError("push_switch: beta must be the static 0")
            if self.push_beta_init < 0 or self.push_beta_floor < 0:
                # pushed-only proposals assume beta >= 0 (push_aggregate)
                raise ValueError("push: beta must stay >= 0")
            if float(getattr(self, "rw_deg_race", 0.0) or 0.0) > 0:
                raise ValueError("mlp_out=push: rw_deg_race not wired")
        if self.K * self.sm_delta > 4096 and not self.sm_ncap:
            raise ValueError("gated_sparse: K * sm_delta must be <= 4096 "
                             "(every driven neuron is listed; kernel "
                             "cap) or set sm_ncap")
        # (lists over 1,024 run the wide instantiations of
        # cuda/sm_track.cu and need sm_lookup = bitmap / bitmap-fused
        # with sm_nh <= 65,536)
        if self.sm_ncap < 0 or self.sm_ncap > 4096:
            raise ValueError("sm_ncap must be in [0, 4096]")
        if self.sm_agg not in ("sort", "bitmap"):
            raise ValueError(f"sm_agg={self.sm_agg!r}")
        if self.sm_lookup not in ("search", "bitmap", "bitmap-fused"):
            raise ValueError(f"sm_lookup={self.sm_lookup!r}")
        if self.sm_d2 < 0:
            raise ValueError("sm_d2 must be >= 0 (0 = sm_delta)")
        if self.sm_alpha <= 0:
            raise ValueError("sm_alpha must be > 0")
        if self.sm_indeg_cap < 0:
            raise ValueError("sm_indeg_cap must be >= 0 (0 = off)")
        if (self.sm_read_core_rows and self.rw_price_kind
                and "a2" in self.rw_price_tables.split(",")):
            # the priced refresh hashes (row position, bucket) and
            # prices from in-degrees: not reproduced on the trimmed
            # rows (seam/sm_read.py)
            raise ValueError("sm_read_core_rows does not support "
                             "prices on the a2 table")
        if self.free_home < -1:
            raise ValueError("free_home must be >= -1 (-1: free ids // L)")
        if self.free_home and not self.gate_free_only:
            raise ValueError("free_home needs gate_free_only")
        if self.free_home_push and not (self.free_home
                                        and self.push_free_only):
            raise ValueError("free_home_push needs free_home and "
                             "push_free_only")
        if self.rw_price_kind:
            if self.rw_price_kind not in ("zipf", "util"):
                raise ValueError("rw_price_kind must be '', 'zipf' or 'util'")
            tabs = set(self.rw_price_tables.split(","))
            if not tabs <= {"a1", "a2", "gate", "push", "wq"}:
                raise ValueError("rw_price_tables: a1, a2, gate, push, wq")
            if "wq" in tabs and self.rw_price_eta > 0:
                # W_Q's prices are stateless (beta only; no per-block
                # integral buffer). Head attention only: seam/qk_rewire.py
                # reads them for side "wq" and nowhere else.
                raise ValueError("rw_price_tables wq: rw_price_eta = 0 only")
            if self.rw_price_beta < 0 or self.rw_price_eta < 0 \
                    or self.rw_price_max <= 0 or self.rw_price_seed < 0:
                raise ValueError("rw_price_beta / eta / seed must be >= 0, "
                                 "rw_price_max > 0")
            if self.rw_price_kind == "util" and self.rw_price_eta:
                raise ValueError("rw_price_kind 'util' is stateless: "
                                 "rw_price_eta must be 0")
            if not (self.rw_price_beta or self.rw_price_eta):
                raise ValueError("rw_price_kind needs rw_price_beta or "
                                 "rw_price_eta > 0")
        if self.m > 2 ** 24:
            raise ValueError(f"m={self.m}: packed selection keys need "
                             f"{self.m.bit_length()} + log2(K) bits, int32 "
                             "holds 31")
        if self.attn_heads:
            if self.m_core < 2 * self.K:
                raise ValueError("attn_heads needs m_core >= 2K")
            if not 2 * self.K <= self.m_head <= self.m_core:
                raise ValueError("m_head must be in [2K, m_core]")
            if self.head_vmap not in ("off", "hash", "drop"):
                raise ValueError(f"head_vmap={self.head_vmap!r}")
            if not 0 < self.K_core < self.K:
                raise ValueError("K_core must be in (0, K)")
            if not 0 < self.key_attn < self.pool:
                raise ValueError("key_attn must be in (0, pool)")
            if self.qk_k > 128:
                raise ValueError("head attention: qk_k <= 128 (kernel)")
            if self.pos_out > self.K - self.K_core:
                raise ValueError("pos_out must be <= K - K_core")
        if self.K_out is None:
            self.K_out = self.K
        if self.gamma_attn_init is None:
            self.gamma_attn_init = 1.0 / math.sqrt(2 * self.L)

    # --- derived ---
    def layer_attn_cfg(self, layer: int) -> "SeamConfig":
        """The config layer `layer`'s attention runs under. Identity except
        layer 0, whose input is embed_width_eff wide: pool/nu shrink to fit;
        the decode keeps K winners (a power of two: the select kernels' tile)
        and the widening merge keeps every live input plus the best
        remaining winners (attention.merge_attention)."""
        if layer != 0 or self.attn_heads:
            return self
        import dataclasses
        pool = min(self.pool, self.embed_width_eff)
        return dataclasses.replace(self, pool=pool, nu=min(self.nu, pool),
                                   K_out=self.K)

    @property
    def pos_sel_sites(self) -> tuple:
        from seam.kernels import selmode
        return selmode.parse(self.pos_sel)

    @property
    def K_attn(self) -> int:
        return self.K - self.K_core

    @property
    def m_write(self) -> int:
        """Ids the MLP may write (and the adjacency inits draw from)."""
        return self.m_core if self.attn_heads else self.m

    @property
    def sm_read_rows(self) -> int:
        """Rows of the GatedSparseMLP's read table a2/g2 (one per id an
        MLP output can be): m_write under sm_read_core_rows, else m."""
        return self.m_write if self.sm_read_core_rows else self.m

    @property
    def rw_grace_adm(self) -> int:
        """Admissions a newly admitted gate shadow is shielded for."""
        from seam.gate_rewire import grace_admissions
        return grace_admissions(self.rw_grace_steps,
                                self.refresh_every * max(1, self.gate_admit_every))

    @property
    def embed_width_eff(self) -> int:
        return self.embed_width or self.embed_win

    @property
    def r(self) -> int:
        """Parity-code length: ceil(log2 m)."""
        return max(1, (self.m - 1).bit_length())

    @property
    def n_cand_eff(self) -> int:
        """Value ledger width: every value write of the sequence, undeduped
        upper bound. Fixed (not data-dependent) so no shape ever syncs."""
        return self.n_cand if self.n_cand is not None else self.T * self.nu

    @property
    def unembed_d_eff(self) -> int:
        return self.unembed_d if self.unembed_d is not None else self.d

    @property
    def sm_nh_eff(self) -> int:
        return self.sm_nh or self.m

    @property
    def sm_d2_eff(self) -> int:
        return self.sm_d2 or self.sm_delta

    @property
    def gamma_mlp_init(self) -> float:
        return 1.0 / math.sqrt(2 * self.L)

    @property
    def torch_dtype(self) -> torch.dtype:
        return _TORCH_DTYPES[self.dtype]

    def analytic_param_count(self) -> int:
        """Learnable parameter count; model.py asserts this exactly."""
        if self.attn_heads:
            G = self.attn_heads + 1
            qk = (self.m_core * self.qk_delta          # W_Q gains
                  + G * G                              # A
                  + self.attn_heads * G                # W_out
                  + self.attn_heads * self.pos_window  # W_pos
                  + 1)                                 # gamma_pos
        else:
            qk = 2 * self.m * self.qk_delta            # g_q, g_k
        per_layer = (
            2 * self.m                          # attn + mlp RMSNorm gains
            + 2                                 # gamma_attn, gamma_mlp
            + (self.d * self.d if self.value_sel == "wv" else 0)  # W_V
            + qk                                # K/Q or head params
            + (self.d if self.rho_mode == "hashed" else 0) + 1  # decay
                                                # head w_rho, b_rho
            + (self.m_core if self.value_sel == "diag" else 0)  # v_diag
            + self.m * self.mlp_delta           # gate G
        )
        per_layer += (self.m * self.sm_delta        # g1 (drive)
                      + (self.sm_nh_eff * self.push_c  # push_w
                         + int(self.push_beta_learn)  # beta
                         if self.mlp_out == "push" else
                         self.sm_read_rows * self.sm_d2_eff)  # g2 (read)
                      + 1)                          # gamma_p
        if self.evict_dump:
            per_layer += 2                              # evict_alpha
        ws = 0
        if self.ws_rank:
            r = self.ws_rank
            per_layer += r * r                          # workspace A_l
            ws = (2 * self.m_write * r                  # workspace E, R
                  + (self.attn_heads or 0))             # workspace s_h
        return (
            ws +
            self.L * per_layer
            + self.vocab_size * self.embed_width_eff    # embedding values
            + self.vocab_size_padded * self.unembed_d_eff   # W_U
            + self.m                                    # final RMSNorm gain
            + (self.attn_heads if self.attn_heads and self.copy_readout
               else 0)                                  # copy readout
        )
