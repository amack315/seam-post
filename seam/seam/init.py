"""Initializers. All randomized initializers take an explicit
torch.Generator; tensors are sampled in fp32 on CPU, then cast to
cfg.torch_dtype unless noted (selection tables and gates stay fp32: bf16
quantization creates selection ties).
"""

from __future__ import annotations

import math

import torch

from seam.config import SeamConfig


def _cast(x: torch.Tensor, cfg: SeamConfig) -> torch.Tensor:
    return x.to(cfg.torch_dtype)


# --------------------------------------------------------------------------
# scalars, gains, role maps
# --------------------------------------------------------------------------

def init_gain(cfg: SeamConfig) -> torch.Tensor:
    """[m] RMSNorm per-feature gain, ones."""
    return _cast(torch.ones(cfg.m), cfg)


def init_gamma_attn(cfg: SeamConfig) -> torch.Tensor:
    return _cast(torch.tensor(float(cfg.gamma_attn_init)), cfg)


def init_gamma_mlp(cfg: SeamConfig) -> torch.Tensor:
    return _cast(torch.tensor(cfg.gamma_mlp_init), cfg)


def init_role_map(cfg: SeamConfig) -> torch.Tensor:
    """[d, d] identity for W_V: at init the value scores are the pool's own
    coefficients (up to ~1/sqrt(d) parity crosstalk), so the write starts
    as "the token's strongest features"."""
    return _cast(torch.eye(cfg.d), cfg)


def init_rho_head(cfg: SeamConfig, layer: int = 0
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """(w_rho [d] zeros, b_rho scalar), b_rho = softplus^-1(lambda_layer)
    with the decay rates lambda spread LOG-UNIFORMLY across layers from
    -ln(rho_init_lo) (layer 0, fast) to -ln(rho_init_hi) (layer L-1, slow),
    the mamba2 dt-init convention. Kept fp32: b_rho sits near -5..-7 where
    bf16 resolution is a percent-level error on the decay rate."""
    lam_lo = -math.log(cfg.rho_init_lo)
    lam_hi = -math.log(cfg.rho_init_hi)
    f = layer / max(cfg.L - 1, 1)
    lam = math.exp(math.log(lam_lo) * (1 - f) + math.log(lam_hi) * f)
    b0 = math.log(math.expm1(lam))
    return (torch.zeros(cfg.d, dtype=torch.float32),
            torch.tensor(b0, dtype=torch.float32))


# --------------------------------------------------------------------------
# embedding and readout
# --------------------------------------------------------------------------

def init_embed_values(cfg: SeamConfig, g: torch.Generator) -> torch.Tensor:
    """[vocab, embed_win] ~ N(0, 1), column s (the value of "this token, s
    positions ago") scaled by embed_win_decay^s: a recency prior (the
    embedding without learned meta-latents). Ids: embedding.build_tables."""
    v = torch.randn(cfg.vocab_size, cfg.embed_win, generator=g)
    off = torch.arange(cfg.embed_win, dtype=torch.float32)
    v = v * (cfg.embed_win_decay ** off)[None, :]
    return _cast(v, cfg)


def init_wu(cfg: SeamConfig, g: torch.Generator) -> torch.Tensor:
    """[vocab_padded, d_u] ~ N(0, 1/d_u). Untied from the embedding."""
    w = cfg.unembed_d_eff
    return _cast(
        torch.randn(cfg.vocab_size_padded, w, generator=g) / math.sqrt(w), cfg)


# --------------------------------------------------------------------------
# adjacencies (all int32, slot 0 = the diagonal where noted)
# --------------------------------------------------------------------------

@torch.no_grad()
def free_redraw(adj: torch.Tensor, lo: int, hi: int, g: torch.Generator,
                first: int = 1) -> torch.Tensor:
    """cfg.gate_free_only: entries of columns >= `first` below `lo` (token /
    category ids) redrawn uniformly in the free ids [lo, hi), avoiding
    duplicates within a row (up to 8 redraw rounds, then left as drawn).
    Columns < first are untouched. In place; returns adj."""
    if lo <= 0 or hi <= lo:
        return adj
    body = adj[:, first:]
    bad = body.long() < lo
    for _ in range(8):
        n = int(bad.sum())
        if n == 0:
            break
        body[bad] = torch.randint(lo, hi, (n,), generator=g,
                                  dtype=torch.int64).to(adj.dtype)
        # flag a redrawn entry that collides with another entry of its row
        full = adj.long()
        srt, order = full.sort(1)
        eq = srt[:, 1:] == srt[:, :-1]
        fl = torch.zeros_like(full, dtype=torch.bool)
        fl[:, 1:] |= eq
        dup = torch.zeros_like(fl).scatter_(1, order, fl)[:, first:]
        bad = dup & bad
    return adj


@torch.no_grad()
def home_ids(cfg, layer: int) -> torch.Tensor:
    """cfg.free_home = S > 0: layer `layer`'s HOME SET, the S free ids f in
    [embed_n_ids, m_write) with the smallest hash(f, layer) (lowbias32 of
    the id mixed with the layer), sorted. Exactly S ids, uniformly
    scattered over the free range, independent across layers (two layers
    share ~S^2 / F ids by chance), no stored state: every rank computes the
    same set. [S] int64."""
    from seam.push_mlp import _mix, _M32
    lo = int(getattr(cfg, "embed_n_ids", 0) or 0)
    hi = int(cfg.m_write)
    S = int(cfg.free_home)
    if S < 0:
        # -1: the free ids shared out over the layers, F // L
        S = (hi - lo) // max(1, int(cfg.L))
    if not 0 < lo < hi or not 0 < S <= hi - lo:
        raise ValueError(f"free_home={S}: needs 0 < S <= {hi - lo} free ids")
    f = torch.arange(lo, hi, dtype=torch.int64)
    salt = _mix(torch.tensor((layer + 1) * 0x9E3779B9 + 0x4F1BBCDD)
                & _M32)
    key = _mix(f ^ salt) * (hi - lo) + (f - lo)      # distinct keys, no ties
    return f[torch.topk(key, S, largest=False).indices].sort().values


@torch.no_grad()
def pool_redraw(adj: torch.Tensor, pool: torch.Tensor, g: torch.Generator,
                first: int = 1) -> torch.Tensor:
    """Every entry of columns >= `first` redrawn uniformly from `pool` (ids),
    then up to 8 rounds re-drawing entries that collide with another entry
    of their row. Columns < first are untouched. In place; returns adj."""
    n = adj.shape[0]
    w = adj.shape[1] - first
    if w <= 0 or n == 0:
        return adj
    body = adj[:, first:]
    body.copy_(pool[torch.randint(0, pool.numel(), (n, w), generator=g)]
               .to(adj.dtype))
    ncol = adj.shape[1]
    col = torch.arange(ncol, dtype=torch.int64)
    for _ in range(8):
        # sort each row by (id, column): within an equal run the earliest
        # column comes first and is kept; the later members are redrawn
        # (only columns >= first can be)
        key = adj.long() * ncol + col
        srt, order = key.sort(1)
        eq = (srt[:, 1:] // ncol) == (srt[:, :-1] // ncol)
        fl = torch.zeros(adj.shape, dtype=torch.bool)
        fl[:, 1:] = eq
        bad = torch.zeros_like(fl).scatter_(1, order, fl)[:, first:]
        nb = int(bad.sum())
        if nb == 0:
            break
        body[bad] = pool[torch.randint(0, pool.numel(), (nb,), generator=g)] \
            .to(adj.dtype)
    return adj


def init_powerlaw_targets(rows: int, n_targets: int, D: int, alpha: float,
                          g: torch.Generator) -> torch.Tensor:
    """[rows, D] int32 targets drawn iid with P(j) ~ (j+1)^-alpha, then
    de-duplicated WITHIN each row (hubs collide often) by re-drawing flagged
    slots uniformly: out-degree stays exactly D with distinct targets, and
    the hubs keep their power-law mass from the first draws. No diagonal
    slot; rows != n_targets is legal (drive table: m rows -> N_h neurons).
    Inverse-CDF sampling in fp64: exact, O(rows*D log n)."""
    w = (torch.arange(n_targets, dtype=torch.float64) + 1.0) ** (-alpha)
    cdf = torch.cumsum(w, 0)
    cdf = cdf / cdf[-1].clone()
    u = torch.rand(rows, D, generator=g, dtype=torch.float64)
    adj = torch.searchsorted(cdf, u.reshape(-1)).reshape(rows, D) \
               .clamp_(max=n_targets - 1)
    if D > 1 and n_targets >= D:
        for _ in range(16):
            srt, order = torch.sort(adj, dim=1)
            eq = srt[:, 1:] == srt[:, :-1]
            flag_s = torch.zeros_like(adj, dtype=torch.bool)
            flag_s[:, 1:] |= eq          # flag the LATER member of each run
            flag = torch.zeros_like(flag_s).scatter_(1, order, flag_s)
            n = int(flag.sum())
            if n == 0:
                break
            adj[flag] = torch.randint(0, n_targets, (n,), generator=g)
    return adj.to(torch.int32)


def init_adj(cfg, g: torch.Generator, layer: int = 0,
             D: int | None = None, mode: str | None = None,
             seed_salt: int = 0) -> torch.Tensor:
    """[m, D] int32 adjacency with slot 0 ALWAYS the diagonal (the residual
    merge is free when every feature can select itself).

    Modes (cfg.gate_adj_init unless overridden):
      random    -- iid targets, drawn from `g`.
      powerlaw  -- POWER-LAW IN-DEGREE, constant out-degree: targets drawn
                   with P(j) ~ (j+1)^-gate_adj_alpha, so low ids become
                   HUBS (~4k in-edges each for the top 1k at m=2^20,
                   alpha=1), a dense workspace core shared across layers
                   (same ids hub everywhere; edge DRAWS differ per layer),
                   while the tail keeps sparse capacity. Drawn from a seed
                   derived from seed_init + layer + salt, so `g` is not
                   consumed and draws are call-order independent.
    """
    if mode is None:
        mode = cfg.gate_adj_init
    m = cfg.m
    if D is None:
        D = cfg.mlp_delta
    if mode == "random":
        adj = torch.randint(0, m, (m, D), generator=g, dtype=torch.int32)
    elif mode == "random_seeded":
        base = cfg.seed_init ^ 0x51ACE ^ seed_salt
        gg = torch.Generator().manual_seed(base + layer)
        adj = torch.randint(0, m, (m, D), generator=gg, dtype=torch.int32)
    elif mode == "powerlaw":
        alpha = float(cfg.gate_adj_alpha)
        base = cfg.seed_init ^ 0x9F0EA ^ seed_salt
        gg = torch.Generator().manual_seed(base + layer)
        u = torch.rand(m, D, generator=gg, dtype=torch.float64)
        nE = int(getattr(cfg, "embed_n_ids", 0) or 0)
        if getattr(cfg, "adj_strata", False) and 0 < nE < m:
            adj = _strata_powerlaw(u, m, nE, alpha, cfg.adj_free_share, gg)
        else:
            w = (torch.arange(m, dtype=torch.float64) + 1.0) ** (-alpha)
            cdf = torch.cumsum(w, 0)
            cdf = cdf / cdf[-1].clone()
            adj = torch.searchsorted(cdf, u.reshape(-1)).reshape(m, D) \
                       .clamp_(max=m - 1).to(torch.int32)
        # de-duplicate within rows (hubs collide often; the diagonal slot
        # counts too): flag BOTH members of every equal run, protect slot 0,
        # re-draw flagged slots uniformly
        adj[:, 0] = torch.arange(m, dtype=torch.int32)
        for _ in range(8):
            order = torch.argsort(adj.long(), 1)
            srt = torch.gather(adj.long(), 1, order)
            eq = srt[:, 1:] == srt[:, :-1]
            flag_s = torch.zeros_like(adj, dtype=torch.bool)
            flag_s[:, 1:] |= eq
            flag_s[:, :-1] |= eq
            dup = torch.zeros_like(flag_s)
            dup.scatter_(1, order, flag_s)
            dup[:, 0] = False           # diagonal never redrawn
            nd = int(dup.sum())
            if nd == 0:
                break
            adj[dup] = torch.randint(0, m, (nd,), generator=gg,
                                     dtype=torch.int32)
    else:
        raise ValueError(f"unknown adjacency mode {mode!r}")
    adj[:, 0] = torch.arange(m, dtype=torch.int32)
    return adj


def _strata_powerlaw(u, m, nE, alpha, free_share, g):
    """Stratified power-law targets (cfg.adj_strata). Two strata of feature
    ids: the embedded events [0, nE) and the free features [nE, m), which
    no token switches on. Each draw picks the free stratum with probability
    free_share (< 0: its size share (m - nE) / m, so both strata have the
    same mean in-degree), then a rank r within the stratum with
    P(r) ~ (r+1)^-alpha; the id is the stratum's r-th id. Embedded ids are
    already in random node order, so rank = id there; free ids carry no
    meaning, so rank = id - nE. Each stratum keeps its own hub core instead
    of the free features sitting in the tail of one global power law."""
    nF = m - nE
    share = (nF / m) if free_share is None or free_share < 0 else free_share
    pick_free = torch.rand(u.shape, generator=g, dtype=torch.float64) < share
    out = torch.empty(u.shape, dtype=torch.int64)
    for free, n, base in ((False, nE, 0), (True, nF, nE)):
        w = (torch.arange(n, dtype=torch.float64) + 1.0) ** (-alpha)
        cdf = torch.cumsum(w, 0)
        cdf = cdf / cdf[-1].clone()
        sel = pick_free == free
        r = torch.searchsorted(cdf, u[sel]).clamp_(max=n - 1)
        out[sel] = base + r
    return out.to(torch.int32)


def init_gate(cfg, g: torch.Generator, layer: int = 0) -> torch.Tensor:
    """[m, mlp_delta] fp32 gate weights: diagonal (slot 0) at 1, the rest
    N(0, gate_init_std) (see config for why zero is an absorbing state)."""
    w = torch.randn(cfg.m, cfg.mlp_delta, generator=g) * cfg.gate_init_std
    if "gate" in cfg.pos_sel_sites and cfg.gate_init_pos:
        # the ablation (config.gate_init_pos: a negative result)
        w = w.abs()
    w[:, 0] = 1.0
    return w.float()


def init_qk_adj(cfg, layer: int = 0) -> torch.Tensor:
    """[m, qk_delta] int32 K/Q adjacency: slot 0 identity (init keys and
    queries ~= the pool), the rest per cfg.qk_adj_init. Seeds derive from
    seed_init + layer, so draws are rank- and call-order independent."""
    return init_adj(cfg, torch.Generator().manual_seed(0), layer=layer,
                    D=cfg.qk_delta,
                    mode=("powerlaw" if cfg.qk_adj_init == "powerlaw"
                          else "random_seeded"),
                    seed_salt=0x7A3B1)  # decorrelate from the MLP gate


def init_qk_adj_q(cfg, layer: int = 0) -> torch.Tensor:
    """Query-side adjacency for cfg.qk_tied=False: same construction,
    decorrelated draw. Identity slots coincide across sides, so the init
    selection semantics are unchanged; only the non-identity candidate
    sets decouple."""
    return init_adj(cfg, torch.Generator().manual_seed(0), layer=layer,
                    D=cfg.qk_delta,
                    mode=("powerlaw" if cfg.qk_adj_init == "powerlaw"
                          else "random_seeded"),
                    seed_salt=0x51D37)  # decorrelate from the K-side draw


def init_qk_gains(cfg, g: torch.Generator) -> torch.Tensor:
    """[m, qk_delta] fp32 gains for one side (q or k): identity slot 1.0,
    off-diagonal N(0, gate_init_std), the same absorbing-state argument as
    init_gate (score-as-payload only pays selected edges)."""
    w = torch.randn(cfg.m, cfg.qk_delta, generator=g) * cfg.gate_init_std
    w[:, 0] = 1.0
    return w.float()
