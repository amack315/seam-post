"""SEAM attention: sparse keys/queries selected by learned adjacency, an
exact key-indexed sparse associative state with chunk-boundary eviction, and
a value decode that scores only features that were actually written.

Per token, from the RMSNormed stream x_hat (support idx, values val):

    pool     = top-`pool` features of x_hat by |value|     (normative tie-break)
    h        = sum_{j in pool} c_j phi_j                   (c unit-normalized)
    s_j      = <phi_j, W_V h>  over the pool               (transpose densify)
    v        = top-nu of the pool by |s_j|, coefficients = the scores,
               unit-normalized                             (the VALUE write)
    rho_t    = exp(-softplus(<h, w_rho> + b_rho))          (hashed per-token decay)
    k, q     = sparse selection through the learned QK adjacency (qk_select):
               gate_j = sum_{i in pool, s: adj[i,s]=j} g[i,s] c_i,
               keep the top-qk_k |gate| ids; k unit-normalized, q free scale

with phi_j = table[j] / sqrt(d) the fixed parity code of the feature (hash.py).
The pool -> h -> W_V step is the only place the parity codes touch the
forward path: they choose WHICH features a token writes (score-as-payload:
the selection is detached mask semantics, the scores are the coefficients,
so W_V learns) and they feed the decay head. Keys, queries, state and decode
are all id-indexed sparse objects; no dense d-vector survives past h.

State, per layer per sequence, is a sparse matrix over (key feature, value
feature):

    S_t[f, v] = rho_t S_{t-1}[f, v] + k_t[f] v_t[v]
    z_t[v]    = sum_f q_t[f] S_{t-1}[f, v]                 (strictly causal)

kept EXACT within a chunk of C_chunk tokens and capped at chunk boundaries:
each key row keeps its top-kv_cap entries by decayed |coeff| (fp32-quantized,
ties value-id ascending), with the top kv_grace_frac * kv_cap entries first
written this chunk protected from eviction (`_kv_sparse_scan` and the
fp64 sequential oracle at the bottom pin these rules; the equivalence suite
holds the CUDA path bitwise to them).

Decode: the ledger of value features written before t is the candidate set
(the legal candidates of a token tile are a contiguous prefix of the
first-write-ordered ledger, so scoring is prefix-bounded), z_t IS the score
block, and the top-K_out by |z| merge into the residual stream under the
normative tie-break. A feature that was never written is never a candidate.
The optional noise gate (`gate_mode="rms"`: drop |z| below gate_c * RMS)
is off in the recipe.

The value-decode backward is sparse: dz is nonzero only at the <= K_out
winners, so nothing [.., N_c]-shaped is ever saved (`_SlotSelect`).
"""

from __future__ import annotations

import os

import torch

from seam.config import SeamConfig
from seam.kernels.ledger_rows import rows_get, rows_set
from seam.sparse import rms_normalize, select_topk, sort_key

_TINY = 1e-30


# --------------------------------------------------------------------------
# parity-hash densify (Triton kernel in kernels/densify.py)
# --------------------------------------------------------------------------

def code_width(table: torch.Tensor) -> int:
    """d of a code table in either representation: [m, d] float signs, or
    [m, d/32] int32 packed bits (the model's form)."""
    return table.shape[1] * 32 if table.dtype == torch.int32 else table.shape[1]


def _code_rows(table: torch.Tensor, idx: torch.Tensor,
               dtype: torch.dtype) -> torch.Tensor:
    """±1 code rows idx.shape + (d,) from either representation -- the
    gather shim for the non-Triton paths (reference, fp64 oracle tiles)."""
    if table.dtype == torch.int32:
        from seam.hash import unpack_rows
        return unpack_rows(table, idx, dtype)
    return table[idx.long()].to(dtype)


class _Densify(torch.autograd.Function):
    """h = (1/sqrt(K)) sum_k vhat_k * table[idx_k], chunked over T so the
    [B, tc, K, d] gather is transient (autograd would otherwise retain it).

    NOTE: a side-stream backward to overlap densify_bwd with
    the layer's tensor-core backward GEMMs measured zero win on 1 and 8 GPUs.
    Removed there; don't re-attempt here without restructuring autograd order.

    The `scale` argument is applied INSIDE the kernel epilogue. Rescaling the
    [B, T, d] output afterwards instead cost two full-size fp32 temporaries per
    call (a `.to(fp32)`, a multiply, a `.to(bf16)`) — 800 MB of traffic per
    layer at B=64 for one FMA of work, and the single largest item in the
    first stage profile of this package.
    """

    T_CHUNK = 128

    @staticmethod
    def _run(idx, x, table, transpose, scale):
        # transpose=False: x [B,T,K] -> out [B,T,d];  True: x [B,T,d] -> [B,T,K]
        B, T, K = idx.shape
        d = code_width(table)
        out = torch.empty(B, T, d if not transpose else K,
                          dtype=x.dtype, device=x.device)
        eq = "btkd,btk->btd" if not transpose else "btkd,btd->btk"
        for t0 in range(0, T, _Densify.T_CHUNK):
            sl = slice(t0, t0 + _Densify.T_CHUNK)
            blocks = _code_rows(table, idx[:, sl], x.dtype)    # [B, tc, K, d]
            out[:, sl] = torch.einsum(eq, blocks, x[:, sl])
        return out * scale

    @staticmethod
    def _use_triton(x, table):
        return (x.is_cuda and x.dtype != torch.float64
                and (table.dtype == torch.int32 or table.shape[1] % 32 == 0))

    @staticmethod
    def forward(ctx, idx, vhat, table, scale):
        ctx.save_for_backward(idx, table)
        ctx.scale = scale
        if _Densify._use_triton(vhat, table):
            from seam.kernels.densify import densify_fwd
            return densify_fwd(idx, vhat, table, scale)
        return _Densify._run(idx, vhat, table, False, scale)

    @staticmethod
    def backward(ctx, dh):
        idx, table = ctx.saved_tensors
        if _Densify._use_triton(dh, table):
            from seam.kernels.densify import densify_bwd
            return None, densify_bwd(idx, dh, table, ctx.scale), None, None
        return None, _Densify._run(idx, dh, table, True, ctx.scale), None, None


def densify(idx: torch.Tensor, coef: torch.Tensor, table: torch.Tensor,
            scale: float | None = None) -> torch.Tensor:
    """sum_k coef_k phi_{idx_k} with phi_j = table[j]/sqrt(d)."""
    d = code_width(table)
    return _Densify.apply(idx, coef, table,
                          d ** -0.5 if scale is None else scale)


class _Score(torch.autograd.Function):
    """s_j = <phi_j, y> for each pool feature of each token: y [B, T, d],
    idx [B, T, w] -> [B, T, w]. This is the TRANSPOSE densify, so the packed
    kernel's backward serves as the forward and vice versa — per token it
    gathers w bit-packed sign rows (128 B each at d=1024) and reduces in fp32;
    no [B, T, w, d] gather and no bf16 [m, d] rows ever exist. The code table
    is a fixed buffer, so the only gradient is d s -> d y, one densify."""

    @staticmethod
    def forward(ctx, idx, y, table, scale):
        ctx.save_for_backward(idx, table)
        ctx.scale = scale
        if _Densify._use_triton(y, table):
            from seam.kernels.densify import densify_bwd
            return densify_bwd(idx, y.contiguous(), table, scale)
        return _Densify._run(idx, y, table, True, scale)

    @staticmethod
    def backward(ctx, ds):
        idx, table = ctx.saved_tensors
        if _Densify._use_triton(ds, table):
            from seam.kernels.densify import densify_fwd
            dy = densify_fwd(idx, ds.contiguous(), table, ctx.scale)
        else:
            dy = _Densify._run(idx, ds, table, False, ctx.scale)
        return None, dy, None, None


def _topw_normalized(ids_in, payload, w):
    """Top-`w` of `payload` by |value| (stable: ties break by position, which
    is feature-ascending because `ids_in` ascends), winners in |value|-desc
    order, coefficients unit-normalized in fp32/fp64 accumulation.

    THE GUARD (a model change, part of the recipe): the norm is
    sqrt(max(sum c^2, 1e-30)); where the sum of squares is at that floor
    (every selected payload exactly 0, or below 1e-15) the coefficients
    carry NO gradient. Without it such a token's gradient was multiplied
    by 1e15 (dc/dv = 1 / 1e-15): never seen at the recipe (all of a
    token's 24 unmasked value scores would have to vanish), but
    bench/rank_check.py's tiny model, with one unmasked pool entry per
    token, hit it about once per 80,000 tokens and then trained on
    gradients of 1e9-1e10. Forward values are
    unchanged.

    On CUDA one fused Function (seam/kernels/kv_decay.TopwFn: 2 launches
    forward + backward against ~34 here; the same selection, the same
    values bit for bit at w <= 8); _topw_normalized_ref is this chain."""
    from seam.kernels import kv_decay
    if kv_decay.usable_topw(ids_in, payload, w):
        return kv_decay.TopwFn.apply(ids_in, payload, w)
    return _topw_normalized_ref(ids_in, payload, w)


def _topw_normalized_ref(ids_in, payload, w):
    key = payload.detach().abs()
    order = torch.argsort(key.float() if key.dtype != torch.float64 else key,
                          dim=-1, descending=True, stable=True)[..., :w]
    ids = torch.gather(ids_in, -1, order).contiguous()
    c = torch.gather(payload, -1, order)
    acc = torch.float64 if c.dtype == torch.float64 else torch.float32
    ss = c.to(acc).pow(2).sum(-1, keepdim=True)
    out = c.to(acc) / ss.clamp_min(_TINY).sqrt()
    # the guard (see _topw_normalized): no gradient at the norm's floor
    out = torch.where(ss.detach() > _TINY, out, out.detach())
    return ids, out.to(payload.dtype)


def pool_selection(
    idx: torch.Tensor,      # [B, T, K] int32, ascending
    val: torch.Tensor,      # [B, T, K]
    gain: torch.Tensor,     # [m]
    pool: int,
    eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm, then the top-`pool` features by |x_hat| under the normative
    tie-break (|v| desc, feature asc), RETURNED IN ASCENDING FEATURE ORDER with
    the coefficient vector unit-normalized. Ascending order matters: the value
    selection downstream sorts scores with a stable sort, and pool position
    standing in for feature id is what keeps ITS tie-break normative too.

    Selection is detached (mask semantics); coefficients carry gradient.
    """
    xh = rms_normalize(idx, val, gain, eps)
    score = xh.detach().abs()
    order = torch.argsort(score.float() if score.dtype != torch.float64 else score,
                          dim=-1, descending=True, stable=True)[..., :pool]
    order = order.sort(dim=-1).values      # ascending positions = ascending ids
    ids = torch.gather(idx, -1, order).contiguous()
    c = torch.gather(xh, -1, order)
    acc = torch.float64 if c.dtype == torch.float64 else torch.float32
    n = c.to(acc).pow(2).sum(-1, keepdim=True).clamp_min(_TINY).sqrt()
    return ids, (c.to(acc) / n).to(c.dtype)


def value_selection(pool_idx, scores, nu):
    """The value write: top-`nu` pool features by |score|, score-as-payload.

    The coefficients ARE the (unit-normalized) W_V scores, not the stream
    values. The selection is detached, so this is the only path by which W_V
    receives gradient — a score that only fed the argsort could never learn
    (score-as-payload). The price is that written coefficients carry the hash
    reconstruction's ~1/sqrt(d) parity crosstalk; the normalize bounds it.
    """
    return _topw_normalized(pool_idx, scores, nu)




# --------------------------------------------------------------------------
# decay terms for the chunkwise scan
# --------------------------------------------------------------------------

_DECAY: dict[tuple, tuple] = {}


def decay_terms(C: int, rho: float, device, dtype,
                inclusive: bool = False):
    """(P, r, w, rho^C) for a chunk of width C:

        P[tau, tau'] = rho^(tau - 1 - tau') for tau' < tau, else 0   (intra)
        r[tau]       = rho^tau                                       (inter)
        w[tau]       = rho^(C - 1 - tau)                             (boundary)

    Built in fp64 and cached; 64 KB at C = 128.
    """
    key = (C, rho, str(device), dtype, inclusive)
    if key not in _DECAY:
        t = torch.arange(C, device=device, dtype=torch.float64)
        rr = torch.as_tensor(rho, dtype=torch.float64, device=device)
        lag = 0.0 if inclusive else 1.0
        delta = t[:, None] - t[None, :] - lag
        P = torch.where(delta >= 0, rr ** delta.clamp(min=0),
                        torch.zeros((), dtype=torch.float64, device=device))
        r = rr ** (t + (1.0 - lag))
        _DECAY[key] = (P.to(dtype), r.to(dtype),
                       (rr ** (C - 1 - t)).to(dtype), float(rho) ** C)
    return _DECAY[key]


# --------------------------------------------------------------------------
# candidate ledger
# --------------------------------------------------------------------------

def build_ledger(wid: torch.Tensor, n_cand: int, T: int,
                 m: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Deduplicated value-write ledger, ordered by FIRST-WRITE TIME ascending.

    wid [B, T, nu] int32 (the value ids of every token, in token order) ->
    (cand [B, n_cand] int32, tau [B, n_cand] int32), where tau_j is feature
    cand_j's first write time and unused slots carry (feature 0, tau = T).
    Legality is `tau < t` and t <= T - 1, so padding is never legal.

    Time order (not feature order) is what makes prefix scoring work: the legal
    set of a token tile is then a contiguous prefix. Index-only, no gradient.
    Two int16 sorts of [B, T*nu] — 0.1 ms each per layer at B=32, T=1024.

    `m` bounds the feature ids: the FEATURE sort may only use int16 keys when
    ids fit (m <= 2^15). BUG FIX: this sort keyed on
    `flat.to(torch.int16)` unconditionally, so at m > 2^15 two distinct
    features congruent mod 2^16 shared a key group and interleaved writes
    broke the run-adjacency the dedup relies on -> DUPLICATE ledger entries
    for one feature, with identical decode scores -> both copies enter the
    top-K_out whenever the feature is selected, doubling folded merge writes
    or planting duplicate ids in the stream support, in every m > 2^15
    run (attention's other int16 sorts are over T only -- this one is over
    feature ids). m=None
    (or > 2^15) takes the safe int32 sort; at m <= 2^15 the int16 key is
    bitwise-identical to the old behavior.
    """
    B, T_, nu = wid.shape
    N = T_ * nu
    dev = wid.device
    assert T <= 32767, "int16 tau sort assumes T < 2^15"
    flat = wid.reshape(B, N)
    t_of = torch.arange(T_, device=dev, dtype=torch.int32).repeat_interleave(nu)

    # stable sort by feature; `flat` is time-ordered, so each equal-feature run
    # stays time-ascending and its FIRST element carries the first-write time.
    fkey = flat.to(torch.int16) if (m is not None and m <= 1 << 15) else flat
    order = torch.argsort(fkey, dim=-1, stable=True)
    sf = torch.gather(flat, 1, order)
    st = torch.gather(t_of.expand(B, N), 1, order)
    is_first = torch.ones(B, N, dtype=torch.bool, device=dev)
    is_first[:, 1:] = sf[:, 1:] != sf[:, :-1]

    # compact the run representatives to the front; duplicates go to a dump
    # slot that is sliced off (masked_select would force a device sync).
    col = torch.cumsum(is_first.to(torch.int32), dim=-1, dtype=torch.int32) - 1
    col = torch.where(is_first, col, torch.full_like(col, N)).long()
    cand = torch.zeros(B, N + 1, dtype=torch.int32, device=dev)
    tau = torch.full((B, N + 1), T, dtype=torch.int32, device=dev)
    cand.scatter_(1, col, sf)
    tau.scatter_(1, col, st)
    cand, tau = cand[:, :N], tau[:, :N]

    ord2 = torch.argsort(tau.to(torch.int16), dim=-1, stable=True)
    cand, tau = torch.gather(cand, 1, ord2), torch.gather(tau, 1, ord2)

    if n_cand < N:
        cand, tau = cand[:, :n_cand].contiguous(), tau[:, :n_cand].contiguous()
    elif n_cand > N:
        cand = torch.cat([cand, torch.zeros(B, n_cand - N, dtype=torch.int32, device=dev)], 1)
        tau = torch.cat([tau, torch.full((B, n_cand - N), T, dtype=torch.int32, device=dev)], 1)
    return cand, tau


def _prefix_width(t1: int, nu: int, n_cand: int, k_out: int) -> int:
    """An exact, data-independent upper bound on how many
    distinct features can have been written before token t1."""
    w = min(n_cand, t1 * nu)
    w = min(n_cand, (w + 127) // 128 * 128)     # GEMM-friendly
    return max(k_out, w)

def merge_attention(idx, val, gamma, win_idx, win_val, alive, m, K):
    """y = TopK(x + gamma * o) over support(x) union ids(o), normative
    tie-break. `o` has <= K_out entries with DISTINCT features (the ledger is
    deduplicated), so the union is at most K + K_out wide and the winners of
    the top-K are distinct — no dense m-vector, no re-dedup.

    A winner that is already in support(x) is folded into that residual entry
    and its own slot marked dead, so a feature can never appear twice.
    """
    acc = torch.float64 if val.dtype == torch.float64 else torch.float32
    pos = torch.searchsorted(idx.contiguous(), win_idx.contiguous())
    pos = pos.clamp(max=idx.shape[-1] - 1)
    match = torch.gather(idx, -1, pos) == win_idx
    o = gamma.to(acc) * win_val.to(acc) * alive
    val_upd = val.to(acc).scatter_add(-1, pos, o * match)
    feats = torch.cat([idx, win_idx], dim=-1)
    vals = torch.cat([val_upd, o], dim=-1)
    dead = torch.cat([torch.zeros_like(idx, dtype=torch.bool), (~alive) | match], -1)
    if K <= idx.shape[-1]:
        # width-preserving: the K live inputs outrank every dead slot
        idx2, val2 = select_topk(feats, vals, K, m, dead)
        return idx2, val2.to(val.dtype)
    # WIDENING merge (layer 0: the embedding): every live input survives
    # (absolute priority -- the embedded window is never evicted) and the
    # best live winners by the normative tie-break fill the rest. A zero
    # input (embedding pads and offsets before the sequence start;
    # model.embed) is an absent feature: an empty slot, not an input. The
    # union can hold fewer than K live entries (dead decode
    # slots; winners folded into inputs): selected dead slots become
    # zero-valued entries under unique filler ids -- a zero value is an
    # absent feature -- so the stream stays strictly ascending with no
    # repeated id (a repeat races the fused gate's residual write).
    key = sort_key(feats, vals, m)
    Kin = idx.shape[-1]
    real = vals[..., :Kin] != 0       # after folding: a winner fills a zero
    key[..., :Kin] |= real.long() << 62
    dead[..., :Kin] = ~real
    key = torch.where(dead, torch.full_like(key, -1), key)
    win = torch.topk(key, K, dim=-1, sorted=False).indices
    f2 = torch.gather(feats, -1, win)
    v2 = torch.gather(vals, -1, win)
    d2 = torch.gather(dead, -1, win)
    f2, v2 = fill_dead(f2, v2, d2, m)
    return f2, v2.to(val.dtype)


def fill_dead(ids, vals, dead, m):
    """Give the `dead` slots of each row distinct ids absent from its live
    slots, value 0, and return the row sorted by id. Fillers come from the
    top 2K ids of the dictionary (at most K - 1 of them can be live, so
    K dead slots always find a free one). Values at dead slots are replaced by a constant 0 (no grad)."""
    K = ids.shape[-1]
    lead = ids.shape[:-1]
    ii = ids.reshape(-1, K).long()
    dd = dead.reshape(-1, K)
    vv = vals.reshape(-1, K)
    N = ii.shape[0]
    dev = ii.device
    F = torch.arange(m - 2 * K, m, device=dev)                 # [2K] asc
    live_s = torch.where(dd, torch.full_like(ii, m), ii).sort(-1).values
    pos = torch.searchsorted(live_s, F.expand(N, -1).contiguous())
    present = live_s.gather(1, pos.clamp(max=K - 1)) == F[None, :]
    # free fillers first (ascending), present ones pushed past them
    fk = present.long() * (2 * K) + torch.arange(2 * K, device=dev)[None, :]
    free = F[fk.argsort(-1)[:, :K]]                            # [N, K]
    rank = dd.long().cumsum(-1) - 1
    new = torch.where(dd, free.gather(1, rank.clamp_min(0)), ii)
    v = torch.where(dd, torch.zeros_like(vv), vv)
    new, order = new.sort(-1)
    v = v.gather(1, order)
    return (new.to(torch.int32).reshape(*lead, K), v.reshape(*lead, K))

def _slot_ids_pair(cand, tau, ids_a, ids_b, m, T):
    """Two _slot_ids gathers from ONE inverse-map build (kv attention needs
    slots for both the key and query id streams; the [B, m] inv scatter was
    paid twice)."""
    B, n_cand = cand.shape
    dev = cand.device
    slots = torch.arange(n_cand, dtype=torch.int32, device=dev) \
        .unsqueeze(0).expand(B, n_cand)
    inv = torch.full((B, m), n_cand, dtype=torch.int32, device=dev)
    inv.scatter_reduce_(1, cand.long(), slots, reduce="amin",
                        include_self=True)
    ga = inv.gather(1, ids_a.reshape(B, -1).long()).reshape(ids_a.shape)
    gb = inv.gather(1, ids_b.reshape(B, -1).long()).reshape(ids_b.shape)
    return ga, gb


def _slot_ids(cand, tau, v_ids, m, T):
    """Slot index of every write: position of its feature in the DEDUPED
    first-write-ordered ledger. Padding entries are (feature 0, tau = T) and
    sit after every real slot, so an amin scatter-reduce keeps the real slot
    for a genuinely-written feature 0. Static shapes, no host sync."""
    B, n_cand = cand.shape
    dev = cand.device
    slots = torch.arange(n_cand, dtype=torch.int32, device=dev) \
        .unsqueeze(0).expand(B, n_cand)
    inv = torch.full((B, m), n_cand, dtype=torch.int32, device=dev)
    inv.scatter_reduce_(1, cand.long(), slots, reduce="amin",
                        include_self=True)
    return inv.gather(1, v_ids.reshape(B, -1).long()) \
        .reshape(v_ids.shape)


class _SlotSelect(torch.autograd.Function):
    """Exact-state decode selection: the scan output IS the score block, so
    the gate + top-K_out run directly on it (fused gate_topk with SLOT
    indices as the candidate ids; winners map back to feature ids through
    the ledger). znorm has no ||z_hat|| here — rms/fixed/off only.
    Backward is sparse at slot granularity: winner grads scatter
    into the dense [B, T, N] score-grad, nothing else is saved."""

    @staticmethod
    def forward(ctx, scores, cand, tau, k_out, gate_mode, gate_c,
                gate_stride, sigma_fixed, tile, nu, cap=512, lag_off=0):
        assert gate_mode != "znorm", "slots: gate_mode rms/fixed/off only"
        B, T, N = scores.shape
        dev, gd = scores.device, scores.dtype
        win_slot = torch.empty(B, T, k_out, dtype=torch.int32, device=dev)
        win_val = torch.empty(B, T, k_out, dtype=gd, device=dev)
        alive = torch.empty(B, T, k_out, dtype=torch.bool, device=dev)
        slot_ids = torch.arange(N, dtype=torch.int32, device=dev) \
            .unsqueeze(0).expand(B, N).contiguous()
        fused = scores.is_cuda and gd != torch.float64
        for t0 in range(0, T, tile):
            t1 = min(t0 + tile, T)
            nw = _prefix_width(t1, nu, N, k_out)
            s = scores[:, t0:t1, :nw].contiguous()
            tw = tau[:, :nw]
            if fused:
                from seam.kernels.select import gate_topk
                ws, wv, al = gate_topk(s, tw, slot_ids[:, :nw], t0 + lag_off,
                                       gate_mode, gate_c, sigma_fixed,
                                       k_out, cap)
            else:
                t_abs = torch.arange(t0 + lag_off, t1 + lag_off, device=dev,
                                     dtype=torch.int32)
                legal = tw[:, None, :] < t_abs[None, :, None]
                if gate_mode == "rms":
                    sub = s[:, :, ::gate_stride]
                    lsub = legal[:, :, ::gate_stride]
                    ssq = (sub * sub * lsub).sum(-1)
                    sigma = (ssq / lsub.sum(-1).clamp_min(1)).sqrt()
                    thr = (gate_c * sigma).clamp_min(_TINY).unsqueeze(-1)
                elif gate_mode == "fixed":
                    thr = torch.full((1, 1, 1),
                                     max(gate_c * sigma_fixed, _TINY),
                                     dtype=gd, device=dev)
                else:
                    thr = torch.full((1, 1, 1), _TINY, dtype=gd, device=dev)
                a = s.abs()
                key = torch.where(legal & (a > thr), a,
                                  torch.full_like(a, -1.0))
                top = torch.topk(key, k_out, dim=-1, sorted=False)
                ws, al = top.indices.to(torch.int32), top.values > 0
                wv = torch.gather(s, 2, top.indices) * al
            win_slot[:, t0:t1] = ws
            win_val[:, t0:t1] = wv.to(gd)
            alive[:, t0:t1] = al
        win_idx = cand.gather(1, win_slot.reshape(B, -1).long()) \
            .reshape(B, T, k_out)
        ctx.save_for_backward(win_slot, alive)
        ctx.meta = (B, T, N, gd)
        ctx.mark_non_differentiable(win_idx, alive)
        return win_idx, win_val, alive

    @staticmethod
    def backward(ctx, _d_idx, d_win_val, _d_alive):
        win_slot, alive = ctx.saved_tensors
        B, T, N, gd = ctx.meta
        ds = torch.zeros(B, T, N, dtype=gd, device=win_slot.device)
        # scatter_ADD: dead slots all carry index 0 with a 0.0 payload and
        # must not clobber a live winner at slot 0; live slots are distinct
        ds.scatter_add_(2, win_slot.long(), (d_win_val * alive).to(gd))
        return (ds,) + (None,) * 11

def hashed_rho(h: torch.Tensor, w_rho: torch.Tensor, b_rho: torch.Tensor,
               rho_min: float | None = None) -> torch.Tensor:
    """rho_t = exp(-softplus(<w_rho, h_t> + b_rho)) in (0, 1), fp32.

    h is the CURRENT token's shared pool hash — decay depends on the input
    only, never the state, which is what keeps the chunked scan parallel
    (mamba2's constraint, inherited deliberately).

    rho_min: also clamp from below (the callers' .clamp_min); on CUDA the
    softplus / exp / clamp tail is then one launch each way
    (kernels/stream_ops, the forward bit-identical)."""
    if h.is_cuda and rho_min is not None:
        # the product and the tail fused (kernels/rho_fused: equal at fp32
        # rounding; SEAM_RHO_REF=1 is the chain below)
        from seam.kernels import rho_fused
        if rho_fused.usable(h, w_rho, b_rho, rho_min):
            return rho_fused.hashed_rho_clamped(h, w_rho, b_rho, rho_min)
    x = h.float() @ w_rho.float() + b_rho.float()
    if rho_min is None:
        return torch.exp(-torch.nn.functional.softplus(x))
    if x.is_cuda:
        from seam.kernels import stream_ops
        if stream_ops.rho_usable(x):
            return stream_ops.rho_clamped(x, rho_min)
    return torch.exp(-torch.nn.functional.softplus(x)).clamp_min(rho_min)


# --------------------------------------------------------------------------
# sparse-QK attention. Keys and queries are
# SPARSE feature vectors selected by a learned adjacency (sparse-MLP
# selection semantics, score-as-payload); the state is indexed by KEY feature
# (first-write-deduped key ledger = the value-ledger machinery mirrored onto
# keys) and holds exact per-key capped entry lists with chunk-boundary
# eviction. Long-context motivation: inference reads only the query's qk_k
# rows of the state -- O(1) in T -- instead of a matvec against a dense
# state.
# --------------------------------------------------------------------------

def _wide_cumsum(x: torch.Tensor) -> torch.Tensor:
    """cumsum(-1) for FEW-ROWS x LONG arrays. torch's scan runs ~one block
    per row (the short-axis scan pathology, long-axis edition: measured
    1.1 ms for a [8, 2.2M] int32 cumsum = ~25x roofline).
    Two-level blocked scan: a wide-parallel inner cumsum over 4096-chunks
    + a tiny per-chunk offset scan. Integer results exact; float results
    differ from the flat scan only in summation grouping (the usual
    accepted class)."""
    M = x.shape[-1]
    CH = 4096
    if M <= CH or x.shape[:-1].numel() >= 64:
        return x.cumsum(-1)
    lead = x.shape[:-1]
    nch = (M + CH - 1) // CH
    pad = nch * CH - M
    xp = torch.nn.functional.pad(x.reshape(-1, M), (0, pad))
    xc = xp.reshape(-1, nch, CH)
    cs = xc.cumsum(-1)
    off = torch.nn.functional.pad(cs[:, :, -1].cumsum(-1)[:, :-1],
                                  (1, 0))
    cs = cs + off[:, :, None]
    return cs.reshape(-1, nch * CH)[:, :M].reshape(*lead, M)


_INDUCTOR_BREAKS = False   # trace-time flag, set by _kv_boundary_call's retry
                           # ladder (torch 2.11/sm_100 codegen bug, see below)


def _segsum_last(vals: torch.Tensor, is_last: torch.Tensor) -> torch.Tensor:
    """Deterministic segment sums over a SORTED last dim: result at each
    position = the sum of its run (valid everywhere in the run, consumed at
    is_last). NO cummax: torch's with-indices scan measured 2.7 ms per call
    at [8, 2.2M] -- instead run ids come from a plain int32
    cumsum, each run's END index is scattered (unique target per run), and
    the sums are cumsum differences gathered at run ends."""
    lead = vals.shape[:-1]
    M = vals.shape[-1]
    v2 = vals.reshape(-1, M)
    l2 = is_last.reshape(-1, M)
    Bf = v2.shape[0]
    cs = _wide_cumsum(v2)
    is_first = torch.ones_like(l2)
    is_first[:, 1:] = l2[:, :-1]
    rid = _wide_cumsum(is_first.to(torch.int32)).long() - 1
    if _INDUCTOR_BREAKS:
        # torch 2.11 inductor codegen bug (sm_100 observed): the epilogue
        # gathers below load FROM cs, which fuses as a modular-indexed
        # VIEW of the blocked scan -- an indirect load whose index feeds
        # ModularIndexing trips get_block_shape (tensor_dim None,
        # InductorError). A graph break here materializes cs/rid as plain
        # buffers so the gathers index them directly. Enabled only by
        # _kv_boundary_call's retry ladder; a bare graph_break() is a
        # no-op in eager.
        torch._dynamo.graph_break()
    idxs = torch.arange(M, device=vals.device).expand_as(rid)
    run_end = torch.zeros(Bf, M + 1, dtype=torch.int64, device=vals.device)
    run_end.scatter_(-1, torch.where(l2, rid, torch.full_like(rid, M)),
                     idxs)
    end_here = run_end.gather(-1, rid)
    cs_end = cs.gather(-1, end_here)
    prev = run_end.gather(-1, (rid - 1).clamp_min(0))
    cs_prev = torch.where(rid > 0, cs.gather(-1, prev),
                          torch.zeros_like(cs))
    return (cs_end - cs_prev).reshape(*lead, M)


def _rank_in_run(is_first: torch.Tensor) -> torch.Tensor:
    """Position-within-run (0-based) for a run-partitioned sorted last dim,
    cummax-free (same trick as _segsum_last)."""
    B2, M = is_first.shape
    rid = _wide_cumsum(is_first.to(torch.int32)).long() - 1
    idxs = torch.arange(M, device=is_first.device).expand_as(rid)
    start = torch.zeros(B2, M + 1, dtype=torch.int64,
                        device=is_first.device)
    start.scatter_(-1, torch.where(is_first, rid,
                                   torch.full_like(rid, M)), idxs)
    return idxs - start.gather(-1, rid)


def qk_select(in_idx, in_c, adj, g_q, g_k, qk_k):
    """Sparse K/Q selection over the (id, coefficient) input stream (the
    POOL -- the same information source the value write sees): candidates =
    union of the tied adjacency's targets; per side, candidate score = SUM
    over duplicate targets of gain * coeff (gated-MLP selection semantics,
    |.|-AbsTopK, ties id-ascending); payload = the signed sum
    (score-as-payload: the gains' only gradient path, selection detached).
    Key coefficient vectors are unit-normalized per token (a key's magnitude
    multiplies its memory in every future readout); query scale stays free.
    Returns (k_ids, k_c, q_ids, q_c), ids NOT sorted per token.

    Deterministic and torch-optimal (a batch-global primitive): ONE int32 segmented radix
    sort shared by both sides, cumsum-difference segment sums, and the
    AbsTopK via topk on a packed int64 key (fp32 |sum| bits above an
    inverted id, so ties break id-ascending WITHOUT a full stable argsort
    -- the argsort version measured 2x the whole site). Caller should
    checkpoint (the [.., U] intermediates dwarf the outputs)."""
    B, T, K = in_idx.shape
    D = adj.shape[1]
    U = K * D
    il = in_idx.long()
    cand = adj[il].reshape(B, T, U)                    # int32
    acc = torch.float64 if in_c.dtype == torch.float64 else torch.float32
    xrep = in_c.to(acc).repeat_interleave(D, dim=-1)
    cq = g_q[il].reshape(B, T, U).to(acc) * xrep
    ck = g_k[il].reshape(B, T, U).to(acc) * xrep
    cand_s, order = cand.sort(-1)                      # int32 radix
    cq_s = cq.gather(-1, order)
    ck_s = ck.gather(-1, order)
    is_last = torch.ones_like(cand_s, dtype=torch.bool)
    is_last[..., :-1] = cand_s[..., 1:] != cand_s[..., :-1]
    sq = _segsum_last(cq_s, is_last)
    sk = _segsum_last(ck_s, is_last)
    inv_id = ((1 << 25) - 1 - cand_s.long())           # m <= 2^24 < 2^25

    def top(side_sum):
        bits = side_sum.detach().abs().float() \
            .view(torch.int32).to(torch.int64)
        key = torch.where(is_last, (bits << 25) | inv_id,
                          torch.full_like(inv_id, -1))
        o = key.topk(qk_k, dim=-1, sorted=True).indices
        ids = cand_s.gather(-1, o)
        c = side_sum.gather(-1, o)
        return ids, c
    q_ids, q_c = top(sq)
    k_ids, k_c = top(sk)
    k_c = k_c / k_c.norm(dim=-1, keepdim=True).clamp_min(_TINY)
    return k_ids, k_c.to(in_c.dtype), q_ids, q_c.to(in_c.dtype)

def _kv_boundary(S_id, S_c, kslW, colrow, canon, dep_row, dep_val,
                 dep_c, W, R, Nk, Nv, grace_F, Lb):
    """kv_sparse boundary merge + eviction, pure-tensor and static-shape
    (compiled via _kv_boundary_c: this was a ~90-launch tail). Entries and
    deposits are merged per (canonical column, value slot), coalesced,
    ranked by fp32-quantized |coeff| (ties value-ascending via the stable
    sort over (col, val)-sorted order), top R survive; exact-zero sums
    drop; grace_F > 0 protects the top window-new entries. Returns the
    replacement (rep_id, rep_c, wrow) to scatter into the state (dump row
    Nk for non-canonical columns)."""
    B = S_id.shape[0]
    dev = S_id.device
    acc = S_c.dtype
    # carry entries of every column's row; non-canonical columns masked to
    # the pad key so a row is merged exactly once
    PAD = (W + 1) * (Nv + 1)
    if Lb > 0:
        # compact the live carry entries to the STATIC bound Lb (state
        # entries after window i cannot exceed i * deposits-per-window:
        # deposits only add, eviction only removes -- so the bound needs
        # no sync and boundary 0 skips the carry gather entirely). The
        # un-compacted [W * R]-padded merge saved ~16x larger sort
        # tensors for backward -- the 72 GiB / 2x-step regression of the
        # first v3 cut.
        cid = S_id.gather(1, colrow.unsqueeze(-1).expand(-1, -1, R))
        cc = S_c.gather(1, colrow.unsqueeze(-1).expand(-1, -1, R).long())
        live = (canon[:, :, None] & (cid < Nv)).reshape(B, -1)
        key_full = (torch.arange(W, device=dev, dtype=torch.int32)
                    [None, :, None].expand(B, W, R).reshape(B, -1)
                    * (Nv + 1) + cid.reshape(B, -1))
        posc = _wide_cumsum(live.to(torch.int32)).long() - 1
        pos = torch.where(live, posc, torch.full_like(posc, Lb))
        ckey = torch.full((B, Lb + 1), PAD, dtype=torch.int32, device=dev)
        ccc = torch.zeros(B, Lb + 1, dtype=cc.dtype, device=dev)
        ckey.scatter_(1, pos, torch.where(live, key_full,
                                          torch.zeros_like(key_full))
                      .to(torch.int32))
        ccc.scatter_(1, pos, cc.reshape(B, -1) * live.to(cc.dtype))
        ckey, ccc = ckey[:, :Lb], ccc[:, :Lb]
        cpos = pos                    # compaction map (for _KvSparseScanFn)
    else:
        ckey = torch.full((B, 0), PAD, dtype=torch.int32, device=dev)
        ccc = torch.zeros(B, 0, dtype=S_c.dtype, device=dev)
        cpos = torch.zeros(B, 0, dtype=torch.int64, device=dev)
    dkey = (dep_row * (Nv + 1) + dep_val).to(torch.int32)
    allk = torch.cat([ckey, dkey], 1)
    allc = torch.cat([ccc, dep_c], 1)
    allf = torch.cat([torch.zeros_like(ckey, dtype=torch.bool),
                      torch.ones_like(dkey, dtype=torch.bool)], 1)
    # stable=True is LOAD-BEARING: duplicate (row,val) keys carry
    # different payloads, and an unstable sort's duplicate order varies
    # with allocator state -- msum's summation order (and so its low
    # bits) then differs between identical calls, and the bit-quantized
    # rank amplifies one ulp into a flipped eviction (observed as 0.5-
    # magnitude output diffs between IDENTICAL ref-path calls)
    keym_s, om = allk.sort(dim=-1, stable=True)
    mc = allc.gather(-1, om)
    mfresh = allf.gather(-1, om)
    ml = torch.ones_like(keym_s, dtype=torch.bool)
    ml[:, :-1] = keym_s[:, 1:] != keym_s[:, :-1]
    msum = _segsum_last(mc, ml)
    idxs = torch.arange(ml.shape[-1], device=dev,
                        dtype=torch.int32).expand_as(ml)
    rrow = (keym_s.long() // (Nv + 1))
    rval = (keym_s.long() % (Nv + 1))
    live = ml & (keym_s < PAD) & (msum != 0)
    bits = msum.detach().abs().float() \
        .view(torch.int32).to(torch.int64).clamp_min(0)
    inv_b = ((1 << 31) - 1 - bits) >> 1                  # [0, 2^30)
    f = inv_b + (1 << 30)                                # unprotected
    if grace_F > 0:
        n_old = _segsum_last((~mfresh).to(acc), ml)
        run_new = live & (n_old == 0)
        nk_ = torch.where(run_new, rrow * (1 << 33) + inv_b,
                          torch.full_like(rrow, (W + 1) * (1 << 33)))
        srt = nk_.argsort(dim=-1, stable=True)
        row_srt = torch.where(nk_.gather(-1, srt) < (W + 1) * (1 << 33),
                              rrow.gather(-1, srt),
                              torch.full_like(rrow, W))
        first_srt = torch.ones_like(row_srt, dtype=torch.bool)
        first_srt[:, 1:] = row_srt[:, 1:] != row_srt[:, :-1]
        rk_new = _rank_in_run(first_srt)
        prot = torch.zeros_like(live)
        prot.scatter_(-1, srt, ((rk_new < grace_F) & (row_srt < W)))
        f = torch.where(prot, inv_b, f)
    rk = torch.where(live, rrow * (1 << 33) + f,
                     torch.full_like(rrow, (W + 1) * (1 << 33)))
    so = rk.argsort(dim=-1, stable=True)
    row_s = rrow.gather(-1, so)
    live_s = live.gather(-1, so)
    first_s = torch.ones_like(row_s, dtype=torch.bool)
    first_s[:, 1:] = row_s[:, 1:] != row_s[:, :-1]
    rank_s = _rank_in_run(first_s)
    keep = live_s & (rank_s < R) & (row_s < W)
    pos = torch.where(keep, row_s * R + rank_s,
                      torch.full_like(row_s, W * R))
    # int32 ids (slots < Nv + 1): the state's dtype, so the row write reads
    # the buffer in place (no conversion copy)
    rep_id = torch.full((B, W * R + 1), Nv, dtype=torch.int32, device=dev)
    rep_c = torch.zeros(B, W * R + 1, dtype=acc, device=dev)
    rep_id.scatter_(1, pos, rval.gather(-1, so).to(torch.int32))
    rep_c.scatter_(1, pos, msum.gather(-1, so) * keep.to(acc))
    wrow = torch.where(canon, colrow, torch.full_like(colrow, Nk))
    # input -> output-slot map (dest): for every merged input position (in
    # allk/allc order), the flat rep slot its segment survives into, or
    # the W*R sentinel if evicted/dead. rep_c is a segment SUM of merged
    # coefficients, so d(input coeff) = d(rep_c at dest) -- this map is
    # the whole boundary transpose _KvSparseScanFn's backward needs.
    L = ml.shape[-1]
    outslot = torch.full((B, L), W * R, dtype=torch.int64, device=dev)
    outslot.scatter_(-1, so, pos)
    is_first = torch.ones_like(ml)
    is_first[:, 1:] = ml[:, :-1]
    rid = torch.cumsum(is_first.to(torch.int64), -1) - 1
    sls = torch.full((B, L + 1), W * R, dtype=torch.int64, device=dev)
    sls.scatter_(-1, torch.where(ml, rid, torch.full_like(rid, L)),
                 outslot)
    dest_sorted = sls.gather(-1, rid)
    dest = torch.empty_like(dest_sorted)
    dest.scatter_(-1, om, dest_sorted)
    return (rep_id[:, :W * R].reshape(B, W, R),
            rep_c[:, :W * R].reshape(B, W, R), wrow, dest, cpos)


_KV_BOUNDARY_C = {}


def _kv_boundary_call(*args):
    """torch.compile'd _kv_boundary (regional compile -- the boundary was a
    ~90-launch tail); eager fallback on failure or SEAM_NO_COMPILE=1."""
    import os
    if os.environ.get("SEAM_NO_COMPILE") or args[0].dtype == torch.int64 \
            or not args[0].is_cuda or args[1].dtype == torch.float64:
        return _kv_boundary(*args)
    fn = _KV_BOUNDARY_C.get("fn")
    if fn is None:
        try:
            fn = torch.compile(_kv_boundary, dynamic=False)
        except Exception:                               # pragma: no cover
            fn = _kv_boundary
        _KV_BOUNDARY_C["fn"] = fn
    try:
        return fn(*args)
    except Exception:
        # RETRY LADDER (torch 2.11/sm_100): the whole-function
        # compile dies in inductor codegen (get_block_shape tensor_dim
        # None -- an indirect load fused over _wide_cumsum's modular
        # view inside _segsum_last). Retry once with _INDUCTOR_BREAKS,
        # which graph-breaks inside _segsum_last so cs/rid materialize
        # (measured 2x eager per call vs the full eager fallback); only
        # then pin eager. Compiled-vs-eager output divergence is the
        # accepted near-tie-eviction class (SEAM_NO_COMPILE escape).
        global _INDUCTOR_BREAKS
        if not _INDUCTOR_BREAKS:
            _INDUCTOR_BREAKS = True
            try:
                fn2 = torch.compile(_kv_boundary, dynamic=False)
                out = fn2(*args)
                _KV_BOUNDARY_C["fn"] = fn2
                return out
            except Exception:                           # pragma: no cover
                pass
        _KV_BOUNDARY_C["fn"] = _kv_boundary
        return _kv_boundary(*args)


def _kv_sparse_scan(qsid, qc, ksid, kc, vsid, vc, Nk, Nv, kap, nu, rho, C,
                    cap, grace_frac=0.0, inclusive=False):
    """Dispatch: the manual in-place-state Function (_KvSparseScanFn) on
    CUDA fp32/bf16 with T % C == 0 and the kv_carry ext available; the
    autograd reference otherwise (fp64 oracle suites, CPU,
    SEAM_KV_SCAN_REF=1 escape)."""
    T = ksid.shape[1]
    n1v_max = _prefix_width(T, nu, Nv, 1)
    ok = (vc.is_cuda and vc.dtype != torch.float64 and T % C == 0
          and n1v_max * 4 + 512 <= 49152
          and not os.environ.get("SEAM_KV_SCAN_REF"))
    if ok:
        from seam.kernels import kv_carry_cuda, kv_intra_cuda
        ok = kv_carry_cuda.available() and kv_intra_cuda.available()
    if ok:
        B = ksid.shape[0]
        _, rscale, winv, lread, lc = _kv_sparse_decay(
            rho, B, T, C, vc.device, inclusive)
        return _KvSparseScanFn.apply(
            qsid, ksid, vsid, qc, kc, vc, rscale, winv, lread, lc,
            Nk, Nv, kap, nu, cap, int(grace_frac * cap),
            1 if inclusive else 0)
    return _kv_sparse_scan_ref(qsid, qc, ksid, kc, vsid, vc, Nk, Nv, kap,
                               nu, rho, C, cap, grace_frac=grace_frac,
                               inclusive=inclusive)


def _kv_sparse_decay(rho, B, T, C, dev, inclusive):
    """(Pstack, rscale, winv) for _KvSparseScanFn, built with BITWISE the
    same op sequence as _kv_sparse_scan_ref's per-chunk chain (chunk-local
    cumsums, sequential lam products, the same w/lam and r*lam multiplies).
    Bit-equality matters here, unlike a global-frame
    form: the eviction rank is fp32-bit-quantized |coeff|, so a deposit
    that differs from the ref path in its LAST bit can flip a near-tie
    eviction and move a whole entry -- the equivalence suite caught
    exactly that. Differentiable throughout (hashed-rho grads)."""
    acc = torch.float32
    nc = T // C
    if torch.is_tensor(rho):
        # per-chunk SLICED ops (a batched [B, nc, C] cumsum rounds
        # differently from ref's [B, C]-slice cumsum -- enough to flip
        # ranks); nc is small, this loop is negligible
        logr = rho.to(acc).log().clamp_min(-60.0)
        tri = torch.arange(C, device=dev)
        lam = torch.ones(B, 1, dtype=acc, device=dev)
        Ps, rs, wi, lrs, lcs = [], [], [], [], []
        for j in range(nc):
            lr = logr[:, j * C:(j + 1) * C]
            Lc = lr.cumsum(1)
            Lread = Lc if inclusive else Lc - lr
            expo = (Lread[:, :, None] - Lc[:, None, :]).masked_fill(
                tri[:, None] < tri[None, :] if inclusive
                else tri[:, None] <= tri[None, :], float("-inf"))
            Ps.append(expo.exp())
            lrs.append(Lread)
            lcs.append(Lc)
            r = Lread.exp().to(acc)
            w = (Lc[:, -1:] - Lc).exp().to(acc)
            rho_c = Lc[:, -1].exp().to(acc)[:, None]
            rs.append(r * lam)                        # lam_(j-1)
            lam = lam * rho_c
            wi.append(w / lam)                        # lam_j
        return (torch.stack(Ps), torch.cat(rs, 1), torch.cat(wi, 1),
                torch.stack(lrs, 1), torch.stack(lcs, 1))  # [B, nc, C]
    P, r_, w_, rc_ = decay_terms(C, rho, dev, acc, inclusive)
    Pstack = P.expand(nc, 1, C, C)
    lam = torch.ones(1, 1, dtype=acc, device=dev)
    rho_c = torch.full((1, 1), float(rc_), dtype=acc, device=dev)
    rs, wi = [], []
    for j in range(nc):
        rs.append(r_[None, :] * lam)
        lam = lam * rho_c
        wi.append(w_[None, :] / lam)
    lnr = torch.log(torch.as_tensor(float(rho), dtype=acc, device=dev))
    t = torch.arange(C, device=dev, dtype=acc)
    lc_row = (t + 1.0) * lnr
    lread_row = (t + (1.0 if inclusive else 0.0)) * lnr
    return (Pstack, torch.cat(rs, 1), torch.cat(wi, 1),
            lread_row.expand(B, nc, C).contiguous(),
            lc_row.expand(B, nc, C).contiguous())


class _KvSparseScanFn(torch.autograd.Function):
    """Manual-backward twin of _kv_sparse_scan_ref with IN-PLACE state.

    Same motivation as _KvScanFn: the functional S_id/S_c scatters copy
    the full [B, Nk+1, R] state per boundary and autograd retains every
    version plus the boundary's sort-width intermediates (the 58 GiB
    peak; ~41 ms/step of full-state scatter/gather on the profile).

    The eviction boundary is index bookkeeping around one linear map:
    rep_c = segment sums of (compacted live entries ++ deposits), kept
    slots only. _kv_boundary returns that map (`dest`: merged input
    position -> surviving flat rep slot, and `cpos`: the live-compaction
    map), so the backward transpose is two gathers and a scatter_add --
    no differentiating through sorts. Rank decisions replay EXACTLY in
    the backward (same fp32 ops, same order, deterministic kernels).

    Backward passes:
      pass 1 (forward order): replay; A-path grads (posting-gather
        transpose) chunk-local; advance state in place; snapshot the
        (nc-1) post-boundary states (read by later carries) and keep each
        boundary's index maps.
      pass 2 (reverse): state-grad buffer G [B, Nk+1, R]. Fold chunk j's
        carry read via the ext kernel's own backward aimed at the
        snapshot (dsc accumulates straight into G; atomic, gradient-only,
        accepted class); then transpose boundary j-1: gather G at the
        replaced rows -> dest gather -> deposit grads + compaction
        scatter_add back into G (replaced rows zeroed in between).
    Decay (rscale/winv/Pstack) are inputs from _kv_sparse_decay -- the
    hashed-rho gradient rides the normal graph."""

    @staticmethod
    def forward(ctx, qsid, ksid, vsid, qc, kc, vc, rscale, winv,
                lread, lc, Nk, Nv, kap, nu, R, grace_F, lag):
        B, T, _ = ksid.shape
        gd = vc.dtype
        acc = torch.float32
        dev = vc.device
        nc, C = lread.shape[1], lread.shape[2]
        W = C * kap
        from seam.kernels import kv_carry_cuda, kv_intra_cuda
        ext = kv_carry_cuda._load()
        ixt = kv_intra_cuda._load()
        # ---- posting-A for ALL windows in ONE launch (kv_intra.cu):
        # events sorted by key id; work ~ matches, no [B, C, W+1] Kw
        # densify, no [B, C*kap, C] column gather. Dump-row (Nk) keys
        # masked to an unmatched sentinel (ref parity; the model never
        # produces them) ---------------------------------------------
        ksm = ksid.reshape(B, nc, W).int()
        ksm = torch.where(ksm == Nk,
                          torch.full_like(ksm, 2 ** 31 - 1), ksm)
        ev_key, order = ksm.sort(-1)
        ev_tok = (order // kap).int().contiguous()
        ev_kc = kc.reshape(B, nc, W).float().gather(2, order) \
            .contiguous()
        ev_key = ev_key.contiguous()
        qsA = qsid.long().clamp_max(Nk).reshape(B, nc, C, kap)
        qsAi = qsA.int().contiguous()
        qcA = qc.reshape(B, nc, C, kap).float().contiguous()
        A = torch.empty(B, nc, C, C, dtype=acc, device=dev)
        ixt.intra_fwd(qsAi, qcA, ev_key, ev_tok, ev_kc,
                      lread.contiguous(), lc.contiguous(), A, lag)
        S_id = torch.full((B, Nk + 1, R), Nv, dtype=torch.int32,
                          device=dev)
        S_c = torch.zeros(B, Nk + 1, R, dtype=acc, device=dev)
        Z = torch.zeros(B, T, Nv, dtype=gd, device=dev)
        ar = torch.arange(W, device=dev)
        bmaps = []
        for j in range(nc):
            t0, t1 = j * C, (j + 1) * C
            n1v = _prefix_width(t1, nu, Nv, 1)
            vs = vsid[:, t0:t1].long()
            Vw = torch.zeros(B, C, n1v, dtype=gd, device=dev).scatter(
                2, vs, vc[:, t0:t1].to(gd))
            z = torch.bmm(A[:, j].to(gd), Vw).to(acc)
            if j:
                zc = torch.empty(B, C, n1v, dtype=acc, device=dev)
                ext.carry_fwd(S_id, S_c, qsA[:, j].contiguous(),
                              qcA[:, j].contiguous(), zc, n1v, Nv)
                z = z + zc * rscale[:, t0:t1, None]
            Z[:, t0:t1, :n1v] = z.to(gd)
            if j + 1 < nc:            # final state is never read
                ks = ksid[:, t0:t1].reshape(B, W).long()
                inv = torch.full((B, Nk + 1), W, dtype=torch.int64,
                                 device=dev)
                inv.scatter_reduce_(1, ks, ar.expand(B, W),
                                    reduce="amin", include_self=True)
                inv[:, Nk] = W
                ksl = inv.gather(1, ks).reshape(B, C, kap)
                dep = (kc[:, t0:t1].to(acc)
                       * winv[:, t0:t1, None])[:, :, :, None] \
                    * vc[:, t0:t1].to(acc)[:, :, None, :]
                dep_row = ksl[:, :, :, None].expand_as(dep).reshape(B, -1)
                dep_val = vs[:, :, None, :].expand_as(dep).reshape(B, -1)
                dep_c = dep.reshape(B, -1)
                colrow = torch.full((B, W + 1), Nk, dtype=torch.int64,
                                    device=dev)
                colrow.scatter_(1, ksl.reshape(B, -1), ks)
                colrow = colrow[:, :W]
                canon = inv.gather(1, colrow) == ar.expand(B, W)
                Lb = min(W * R, j * (C * kap * nu))
                rep_id, rep_c, wrow, dest, cpos = _kv_boundary_call(
                    S_id, S_c, ks, colrow, canon, dep_row, dep_val,
                    dep_c, W, R, Nk, Nv, grace_F, Lb)
                rows_set(S_id, wrow, rep_id)
                rows_set(S_c, wrow, rep_c)
                S_id[:, Nk] = Nv
                S_c[:, Nk] = 0
                # the eviction DECISIONS are saved as index maps; the
                # backward never re-ranks (a replay through the compiled
                # boundary is not bit-pinned to this call once dynamo's
                # recompile limit kicks in -- a rank flip there corrupts
                # grads; found by the equivalence suite, varying-rho +
                # heavy-eviction case)
                bmaps += [dest, cpos, colrow, wrow]
        ctx.save_for_backward(qsid, ksid, vsid, qc, kc, vc, rscale,
                              winv, lread, lc, ev_key, ev_tok, ev_kc,
                              order, A, *bmaps)
        ctx.meta = (Nk, Nv, kap, nu, R, grace_F, nc, lag)
        return Z

    @staticmethod
    def backward(ctx, dZ):
        # saved_tensors is read ONCE: under non-reentrant activation
        # checkpointing a second read re-triggers the unpack hook and
        # torch raises ("Unpack is being triggered for a tensor that was
        # already unpacked once")
        st = ctx.saved_tensors
        (qsid, ksid, vsid, qc, kc, vc, rscale, winv, lread, lc) = st[:10]
        Nk, Nv, kap, nu, R, grace_F, nc_, lag_ = ctx.meta
        B, T, _ = ksid.shape
        gd = vc.dtype
        acc = torch.float32
        dev = vc.device
        nc, C = lread.shape[1], lread.shape[2]
        W = C * kap
        from seam.kernels import kv_carry_cuda, kv_intra_cuda
        ext = kv_carry_cuda._load()
        ixt = kv_intra_cuda._load()
        need_rs = ctx.needs_input_grad[6]
        need_wi = ctx.needs_input_grad[7]
        need_l = (ctx.needs_input_grad[8] or ctx.needs_input_grad[9])
        dqc = torch.zeros(B, T, kap, dtype=acc, device=dev)
        dvc = torch.zeros(B, T, nu, dtype=acc, device=dev)
        drs = torch.zeros(rscale.shape, dtype=acc, device=dev) \
            if need_rs else None
        dwi = torch.zeros(winv.shape, dtype=acc, device=dev) \
            if need_wi else None
        ar = torch.arange(W, device=dev)
        ev_key, ev_tok, ev_kc, order, A = st[10:15]
        bm = st[15:]
        maps = [tuple(bm[4 * i:4 * i + 4]) for i in range(len(bm) // 4)]
        # ---- A path via kv_intra.cu: A saved from forward (16 MB/layer
        # fp32); collect dA per chunk, one backward launch after the
        # loop ---------------------------------------------------------
        qsA = qsid.long().clamp_max(Nk).reshape(B, nc, C, kap)
        qsAi = qsA.int().contiguous()
        qcA = qc.reshape(B, nc, C, kap).float().contiguous()
        lrc_, lcc_ = lread.contiguous(), lc.contiguous()
        dA = torch.empty(B, nc, C, C, dtype=acc, device=dev)
        # ---- pass 1: forward replay + chunk-local A-path grads ---------
        # State replay uses the SAVED index maps: rep_c is a linear
        # scatter_add of (compacted entries ++ deposits) over `dest`, so
        # no boundary sorting/ranking runs in backward at all (and the
        # forward's eviction decisions are honored exactly).
        S_id = torch.full((B, Nk + 1, R), Nv, dtype=torch.int32,
                          device=dev)
        S_c = torch.zeros(B, Nk + 1, R, dtype=acc, device=dev)
        snaps, bnd = [], []
        for j in range(nc):
            t0, t1 = j * C, (j + 1) * C
            n1v = _prefix_width(t1, nu, Nv, 1)
            vs = vsid[:, t0:t1].long()
            Vw = torch.zeros(B, C, n1v, dtype=gd, device=dev).scatter(
                2, vs, vc[:, t0:t1].to(gd))
            dzg = dZ[:, t0:t1, :n1v].to(gd)
            dA[:, j] = torch.bmm(dzg, Vw.transpose(1, 2))
            dVw = torch.bmm(A[:, j].to(gd).transpose(1, 2), dzg)
            dvc[:, t0:t1] += dVw.gather(2, vs)
            if j + 1 < nc:
                dep = (kc[:, t0:t1].to(acc)
                       * winv[:, t0:t1, None])[:, :, :, None] \
                    * vc[:, t0:t1].to(acc)[:, :, None, :]
                dep_val = vs[:, :, None, :].expand_as(dep).reshape(B, -1)
                dep_c = dep.reshape(B, -1)
                dest, cpos, colrow, wrow = maps[j]
                Lb = min(W * R, j * (C * kap * nu))
                if Lb > 0:
                    # replay ids in the state's dtype (int32): the row
                    # write then reads repi in place
                    cid = rows_get(S_id, colrow).reshape(B, -1)
                    cc = rows_get(S_c, colrow).reshape(B, -1)
                    ccc = torch.zeros(B, Lb + 1, dtype=acc, device=dev)
                    ccc.scatter_(1, cpos, cc)
                    cidp = torch.full((B, Lb + 1), Nv, dtype=S_id.dtype,
                                      device=dev)
                    cidp.scatter_(1, cpos, cid)
                    allc = torch.cat([ccc[:, :Lb], dep_c], 1)
                    allid = torch.cat([cidp[:, :Lb], dep_val.to(S_id.dtype)],
                                      1)
                else:
                    allc, allid = dep_c, dep_val.to(S_id.dtype)
                repc = torch.zeros(B, W * R + 1, dtype=acc, device=dev)
                repc.scatter_add_(1, dest, allc)
                repi = torch.full((B, W * R + 1), Nv, dtype=S_id.dtype,
                                  device=dev)
                repi.scatter_(1, dest, allid)
                rows_set(S_id, wrow, repi[:, :W * R].reshape(B, W, R))
                rows_set(S_c, wrow, repc[:, :W * R].reshape(B, W, R))
                S_id[:, Nk] = Nv
                S_c[:, Nk] = 0
                # the last boundary's state is never written again: keep
                # it rather than copy it (two [B, Nk+1, R] copies)
                snaps.append((S_id, S_c) if j + 2 == nc
                             else (S_id.clone(), S_c.clone()))
                bnd.append((dest, cpos, colrow, wrow, Lb))
        del S_id, S_c
        # ---- A-path transpose: one kv_intra backward launch ------------
        dqcA = torch.empty(B, nc, C, kap, dtype=acc, device=dev)
        dev_kc = torch.zeros(B, nc, W, dtype=acc, device=dev)
        dlr = torch.empty(B, nc, C, dtype=acc, device=dev)
        dlc_ = torch.zeros(B, nc, C, dtype=acc, device=dev)
        ixt.intra_bwd(qsAi, qcA, ev_key, ev_tok, ev_kc, lrc_, lcc_,
                      dA.contiguous(), dqcA, dev_kc, dlr, dlc_, lag_)
        dqc += dqcA.reshape(B, T, kap)
        # event grads back to original (token, feature) order via the
        # sort permutation
        dkc = torch.zeros(B, nc, W, dtype=acc, device=dev)
        dkc.scatter_(2, order, dev_kc)
        dkc = dkc.reshape(B, T, kap)
        # ---- pass 2: reverse state-grad sweep --------------------------
        G = torch.zeros(B, Nk + 1, R, dtype=acc, device=dev)
        arR = torch.arange(R, device=dev)
        zblk = torch.zeros(B, W, R, dtype=acc, device=dev)
        for j in range(nc - 1, 0, -1):
            t0, t1 = j * C, (j + 1) * C
            n1v = _prefix_width(t1, nu, Nv, 1)
            sid_s, sc_s = snaps[j - 1]
            qs = qsid[:, t0:t1].long().clamp_max(Nk).contiguous()
            qcf = qc[:, t0:t1].float().contiguous()
            dzc = dZ[:, t0:t1, :n1v].to(acc)
            dout = (dzc * rscale[:, t0:t1, None]).contiguous()
            dqc_c = torch.empty_like(qcf)
            ext.carry_bwd(sid_s, sc_s, qs, qcf, dout, dqc_c, G, n1v, Nv)
            dqc[:, t0:t1] += dqc_c
            if need_rs:
                # drs = sum_v zc*dz = sum_f qc * (dqc_c / rscale): the
                # scaled carry-backward output already contains the
                # contraction -- no second carry_fwd needed
                dr = (qcf * dqc_c).sum(-1) / rscale[:, t0:t1]
                drs[:, t0:t1] += dr if rscale.shape[0] == B \
                    else dr.sum(0, keepdim=True)
            # boundary j-1 transpose
            dest, cpos, colrow, wrow, Lb = bnd[j - 1]
            p0, p1 = (j - 1) * C, j * C
            Grep = rows_get(G, wrow)
            grf = torch.cat([Grep.reshape(B, W * R),
                             torch.zeros(B, 1, dtype=acc, device=dev)], 1)
            d_all = grf.gather(1, dest)
            ddep = d_all[:, Lb:].reshape(B, C, kap, nu)
            kcs = kc[:, p0:p1].to(acc)
            vcs = vc[:, p0:p1].to(acc)
            wis = winv[:, p0:p1]
            dv_sum = (ddep * vcs[:, :, None, :]).sum(-1)   # [B, C, kap]
            dkc[:, p0:p1] += dv_sum * wis[:, :, None]
            dvc[:, p0:p1] += (ddep * kcs[:, :, :, None]).sum(2) \
                * wis[:, :, None]
            if need_wi:
                dwj = (dv_sum * kcs).sum(-1)               # [B, C]
                dwi[:, p0:p1] += dwj if winv.shape[0] == B \
                    else dwj.sum(0, keepdim=True)
            # replaced rows: their pre-boundary values reach the next
            # state ONLY through the merge -- zero them, then add the
            # compaction-source grads back
            rows_set(G, wrow, zblk)
            if cpos.numel():
                dgrid = torch.cat(
                    [d_all[:, :Lb],
                     torch.zeros(B, 1, dtype=acc, device=dev)],
                    1).gather(1, cpos)                     # [B, W*R]
                idx = (colrow[:, :, None] * R + arR).reshape(B, -1)
                G.view(B, -1).scatter_add_(1, idx, dgrid)
        return (None, None, None, dqc.to(qc.dtype), dkc.to(kc.dtype),
                dvc.to(vc.dtype), drs, dwi,
                dlr if need_l else None, dlc_ if need_l else None,
                None, None, None, None, None, None, None)


def _kv_sparse_scan_ref(qsid, qc, ksid, kc, vsid, vc, Nk, Nv, kap, nu,
                        rho, C, cap, grace_frac=0.0, inclusive=False):
    """kv_sparse chunked scan -> exact score block [B, T, Nv] over the VALUE
    ledger (consumed by _SlotSelect).

    State: per KEY slot, at most `cap` exact (value-slot, coeff) entries
    (+ dump row Nk), stored in the sequence-start frame with a running
    decay multiplier (lazy frame decay -- uniform row decay preserves
    within-row ranking, so stored-frame |coeff| IS decayed ranking; no
    full-state pass per boundary). Within a window (= chunk; config
    asserts C == kv_evict_every) everything is exact and uncapped; entries
    face the cap only at boundaries (the nonlinear eviction recurrence is
    SCHEDULED -- chunk-parallel, full-window evidence accumulation before
    first eviction). v3: syncless canonical event columns;
    the boundary merge is a compiled static-shape helper (_kv_boundary);
    the carry read is the fused kv_carry.cu kernel with the torch
    sort/segsum pipeline as reference fallback."""
    B, T, _ = ksid.shape
    gd = vc.dtype
    acc = torch.float64 if gd == torch.float64 else torch.float32
    dev = vc.device
    varying = torch.is_tensor(rho)
    if varying:
        logr = rho.to(acc).log().clamp_min(-60.0)
    R = cap
    grace_F = int(grace_frac * R)
    S_id = torch.full((B, Nk + 1, R), Nv, dtype=torch.int32, device=dev)
    S_c = torch.zeros(B, Nk + 1, R, dtype=acc, device=dev)
    lam = torch.ones(1, 1, dtype=acc, device=dev)
    use_ext = False
    if acc == torch.float32 and S_c.is_cuda:
        from seam.kernels import kv_carry_cuda
        use_ext = kv_carry_cuda.available()
    out = []
    for t0 in range(0, T, C):
        t1 = min(t0 + C, T)
        c = t1 - t0
        n1v = _prefix_width(t1, nu, Nv, 1)
        W = c * kap
        ks = ksid[:, t0:t1].reshape(B, W).long()
        vs = vsid[:, t0:t1].long()
        qs = qsid[:, t0:t1].long().clamp_max(Nk)
        inv = torch.full((B, Nk + 1), W, dtype=torch.int64, device=dev)
        inv.scatter_reduce_(1, ks,
                            torch.arange(W, device=dev).expand(B, W),
                            reduce="amin", include_self=True)
        inv[:, Nk] = W
        ksl = inv.gather(1, ks).reshape(B, c, kap)
        qsl = inv.gather(1, qs.reshape(B, -1)).reshape(B, c, kap)
        Kw = torch.zeros(B, c, W + 1, dtype=gd, device=dev).scatter(
            2, ksl, kc[:, t0:t1].to(gd))
        Vw = torch.zeros(B, c, n1v, dtype=gd, device=dev).scatter(
            2, vs, vc[:, t0:t1].to(gd))
        if varying:
            lr = logr[:, t0:t1]
            Lc = lr.cumsum(1)
            Lp = Lc - lr
            Lread = Lc if inclusive else Lp
            tri = torch.arange(c, device=dev)
            expo = (Lread[:, :, None] - Lc[:, None, :]).masked_fill(
                tri[:, None] < tri[None, :] if inclusive
                else tri[:, None] <= tri[None, :], float("-inf"))
            P = expo.exp()
            r = Lread.exp().to(acc)                          # [B, c]
            w = (Lc[:, -1:] - Lc).exp().to(acc)              # [B, c]
            rho_c = Lc[:, -1].exp().to(acc)[:, None]
        else:
            P, r_, w_, rc_ = decay_terms(c, rho, dev, acc, inclusive)
            r = r_.to(acc)[None, :].expand(B, c)
            w = w_.to(acc)[None, :].expand(B, c)
            rho_c = torch.full((1, 1), float(rc_), dtype=acc, device=dev)
        # posting-gather A: exact, 32/W-density-aware
        Kt = Kw.transpose(1, 2)                              # [B, W+1, c]
        gath = Kt.gather(1, qsl.reshape(B, -1, 1).expand(-1, -1, c)) \
            .reshape(B, c, kap, c)
        A_raw = torch.einsum("bikj,bik->bij", gath.to(acc),
                             qc[:, t0:t1].to(acc))
        A = (A_raw * P).to(gd)
        z = torch.bmm(A, Vw).to(acc)                         # [B, c, n1v]
        if t0:
            scale = (r * lam.to(acc))[:, :, None]            # [B|1, c, 1]
            if use_ext and n1v * 4 + 512 <= 49152:
                from seam.kernels.kv_carry_cuda import KvCarryFn
                zc = KvCarryFn.apply(S_id, S_c, qs.contiguous(),
                                     qc[:, t0:t1].float().contiguous(),
                                     n1v, Nv)
                z = z + zc * scale
            else:
                qsr = qs.reshape(B, c * kap)
                eid = S_id.gather(
                    1, qsr.unsqueeze(-1).expand(-1, -1, R).long())
                ec = S_c.gather(
                    1, qsr.unsqueeze(-1).expand(-1, -1, R).long())
                wqc = qc[:, t0:t1].to(acc).reshape(B, c * kap, 1)
                contrib = (ec * wqc).reshape(B, c, kap * R)
                es16, order = eid.reshape(B, c, kap * R) \
                    .to(torch.int16).sort(-1)
                es = es16.to(torch.int64) & 0xFFFF
                cs_ = contrib.gather(-1, order)
                is_last = torch.ones_like(es, dtype=torch.bool)
                is_last[..., :-1] = es[..., 1:] != es[..., :-1]
                sums = _segsum_last(cs_, is_last)
                tgt = torch.where(is_last & (es < n1v), es,
                                  torch.full_like(es, n1v))
                zcf = torch.zeros(B, c, n1v + 1, dtype=acc, device=dev)
                zcf.scatter_(2, tgt, sums)
                z = z + zcf[:, :, :n1v] * scale
        out.append(torch.cat(
            [z.to(gd), torch.zeros(B, c, Nv - n1v, dtype=gd, device=dev)],
            dim=2))
        if t1 >= T:
            # the state after the LAST chunk is never read -- the final
            # boundary (merge sort + eviction + full-state scatters) is
            # dead work; at the recipe C=512 this is HALF the boundaries
            break

        # ---- boundary (lazy frame): deposits in the stored frame --------
        lam = lam * rho_c                                    # [B|1, 1]
        dep = (kc[:, t0:t1].to(acc) * (w / lam)[:, :, None])[:, :, :, None] \
            * vc[:, t0:t1].to(acc)[:, :, None, :]            # [B,c,kap,nu]
        dep_row = ksl[:, :, :, None].expand_as(dep).reshape(B, -1)
        dep_val = vs[:, :, None, :].expand_as(dep).reshape(B, -1)
        dep_c = dep.reshape(B, -1)
        colrow = torch.full((B, W + 1), Nk, dtype=torch.int64, device=dev)
        colrow.scatter_(1, ksl.reshape(B, -1), ks)
        colrow = colrow[:, :W]
        canon = inv.gather(1, colrow) == torch.arange(
            W, device=dev).expand(B, W)
        E_dep = c * kap * nu
        Lb = min(W * R, (t0 // C) * E_dep)
        rep_id, rep_c, wrow, _, _ = _kv_boundary_call(
            S_id, S_c, ks, colrow, canon, dep_row, dep_val, dep_c,
            W, R, Nk, Nv, grace_F, Lb)
        widx = wrow.unsqueeze(-1).expand(-1, -1, R)
        S_id = S_id.scatter(1, widx, rep_id.to(torch.int32))
        S_c = S_c.scatter(1, widx.long(), rep_c)
        S_id[:, Nk] = Nv
        S_c = torch.cat([S_c[:, :Nk],
                         torch.zeros_like(S_c[:, :1])], 1)
    return torch.cat(out, dim=1)


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def _qk_selection(qi, qc_in, adj_qk, g_q, g_k, cfg_, qk_ev, step, val):
    """K/Q ids + coefficients from the pool. Fused CUDA selection when
    available (qk_fwd.cu: no [.., U] intermediates, no checkpoint recompute
    -- the exact membership backward replaces it); the torch fallback stays
    checkpointed. `adj_qk` a tuple = cfg.qk_tied=False: one pass per side,
    each against its own adjacency (the K pass's q outputs and vice versa
    are unused -- their upstream grads are zero, so evidence/gain grads stay
    side-pure; ~2x selection cost, ~0.5% of a step)."""
    from seam.kernels import qk_cuda
    U = qi.shape[-1] * cfg_.qk_delta
    fused_ok = (qi.is_cuda and val.dtype != torch.float64
                and cfg_.qk_k <= 128 and U in (128, 256, 512, 1024, 2048, 4096)
                and qk_cuda.available())
    ckpt = torch.is_grad_enabled() and val.requires_grad

    def one(adj, ev, keep):
        if fused_ok:
            out = qk_cuda.QKSelectFn.apply(qi, qc_in, adj, g_q.float(),
                                           g_k.float(), cfg_.qk_k, cfg_.r,
                                           ev, step)
        elif ckpt:
            from torch.utils.checkpoint import checkpoint
            out = checkpoint(qk_select, qi, qc_in, adj, g_q, g_k, cfg_.qk_k,
                             use_reentrant=False)
        else:
            out = qk_select(qi, qc_in, adj, g_q, g_k, cfg_.qk_k)
        return out[keep[0]:keep[1]]

    if isinstance(adj_qk, tuple):
        adj_k_, adj_q_ = adj_qk
        evk, evq = qk_ev if qk_ev is not None else (None, None)
        k_ids, k_c = one(adj_k_, evk, (0, 2))
        q_ids, q_c = one(adj_q_, evq, (2, 4))
        return k_ids, k_c, q_ids, q_c
    return one(adj_qk, qk_ev, (0, 4))


def attention(idx, val, gain, gamma, table, cfg: SeamConfig,
              w_v=None, w_rho=None, b_rho=None, adj_qk=None,
              g_q=None, g_k=None, qk_ev=None, step=0):
    """One attention branch: stream (idx, val) -> (idx2, val2, alive).

    `gain` [m] = the RMSNorm gain; `gamma` = the residual scale; `table` =
    the parity code table (float rows or packed int32). `w_v` None = identity
    value role map; `w_rho`/`b_rho` None = fixed cfg.rho decay (the fp64
    suites use both defaults; the model always passes all three). `adj_qk`
    is [m, qk_delta] int32 (or an (adj_k, adj_q) tuple when the sides are
    untied), `g_q`/`g_k` [m, qk_delta] the selection gains; `qk_ev` = the
    re-wiring evidence buffers (qk_rewire.py) the fused kernel accumulates
    into at `step`.

    Front-end (pool, W_V value selection, decay head) runs un-checkpointed:
    the value ids feed the ledger, which the decode needs. The state scan is
    the checkpointed region when cfg.checkpoint_attention."""
    cfg_ = cfg
    pool_idx, pool_c = pool_selection(idx, val, gain, cfg_.pool, cfg_.norm_eps)
    h = densify(pool_idx, pool_c, table)
    sv = _Score.apply(pool_idx, h if w_v is None else h @ w_v.t(), table,
                      code_width(table) ** -0.5)
    # zero-valued stream entries (fill_dead, sequence-start offsets) are
    # absent features: the value write never picks one (its W_V score is
    # not zero)
    sv = sv * (pool_c != 0).to(sv.dtype)
    v_ids, v_c = value_selection(pool_idx, sv, cfg_.nu)
    rho_t = None if w_rho is None else \
        hashed_rho(h, w_rho, b_rho).clamp_min(cfg_.kv_rho_min)
    # ^ kv_rho_min: sequence-frame overflow floor (config.py docstring)
    if rho_t is not None and os.environ.get("SEAM_RHO_STAT"):
        # floor-saturation telemetry (throttled): if the learned head keeps
        # pushing against kv_rho_min, an exact chunk-frame refactor is
        # worth its cost -- this is the observable that decides it
        global _RHO_STAT_N
        _RHO_STAT_N = globals().get("_RHO_STAT_N", 0) + 1
        if _RHO_STAT_N % 2400 == 1:      # ~once per 100 steps at L=24
            sat = (rho_t <= cfg_.kv_rho_min * 1.0001).float().mean().item()
            print(f"[rho-stat] floor-saturated frac {sat:.4f} "
                  f"min {rho_t.min().item():.4f} "
                  f"mean {rho_t.mean().item():.4f}", flush=True)

    k_ids, k_c, q_ids, q_c = _qk_selection(pool_idx, pool_c, adj_qk, g_q,
                                           g_k, cfg_, qk_ev, step, val)

    # key ledger + slots, value ledger + slots, scan, decode, merge
    T = idx.shape[1]
    Nk = T * cfg_.qk_k
    cand_k, tau_k = build_ledger(k_ids, Nk, cfg_.T, cfg_.m)
    ksid, qsid = _slot_ids_pair(cand_k, tau_k, k_ids, q_ids, cfg_.m, cfg_.T)
    cand_v, tau_v = build_ledger(v_ids, cfg_.n_cand_eff, cfg_.T, cfg_.m)
    vsid = _slot_ids(cand_v, tau_v, v_ids, cfg_.m, cfg_.T)
    sargs = (qsid, q_c, ksid, k_c, vsid, v_c, Nk, cfg_.n_cand_eff,
             cfg_.qk_k, cfg_.nu, cfg_.rho if rho_t is None else rho_t,
             cfg_.C_chunk, cfg_.kv_cap, cfg_.kv_grace_frac)
    if (cfg_.checkpoint_attention and torch.is_grad_enabled()
            and val.requires_grad):
        from torch.utils.checkpoint import checkpoint
        scores = checkpoint(_kv_sparse_scan, *sargs, use_reentrant=False)
    else:
        scores = _kv_sparse_scan(*sargs)
    win_idx, win_val, alive = _SlotSelect.apply(
        scores, cand_v, tau_v, cfg_.K_out, cfg_.gate_mode, cfg_.gate_c,
        1, 0.0, cfg_.C_score, cfg_.nu, cfg_.cand_cap, 0)
    idx2, val2 = merge_attention(idx, val, gamma, win_idx, win_val, alive,
                                 cfg_.m, cfg_.K)
    return idx2, val2, alive



# --------------------------------------------------------------------------
# Test oracle: one token at a time, dict state, fp64. Mirrors attention()'s
# semantics EXACTLY, including the eviction rules (chunk-boundary cap,
# fp32-quantized rank magnitudes, ties value-id ascending, grace protection,
# exact-zero entries dropped at boundaries).
# --------------------------------------------------------------------------


def _oracle_qk_select_token(idx_t, xh_t, adj, g_q, g_k, qk_k):
    """Dense-m selection for one token (fp64): gate = scatter-add of
    gain * x_hat over the adjacency targets; AbsTopK ties id-ascending."""
    m = adj.shape[0]
    acc = torch.float64
    gq = torch.zeros(m, dtype=acc)
    gk = torch.zeros(m, dtype=acc)
    for i, x in zip(idx_t.tolist(), xh_t.tolist()):
        for s in range(adj.shape[1]):
            j = int(adj[i, s])
            gq[j] += float(g_q[i, s]) * x
            gk[j] += float(g_k[i, s]) * x

    import struct

    def q32(x):
        return struct.unpack("<i", struct.pack("<f", abs(x)))[0]

    def top(g):
        # SEMANTIC rank rule shared with qk_select: fp32-quantized |sum|
        # descending, ties id-ascending
        order = sorted(range(m), key=lambda j: (-q32(float(g[j])), j))[:qk_k]
        ids = torch.tensor(order, dtype=torch.int32)
        return ids, g[ids]
    q_ids, q_c = top(gq)
    k_ids, k_c = top(gk)
    k_c = k_c / k_c.norm().clamp_min(_TINY)
    return k_ids, k_c, q_ids, q_c


def sequential_oracle_kv(idx, val, gain, gamma, table, cfg: SeamConfig,
                         w_v=None, adj_qk=None, g_q=None, g_k=None,
                         w_rho=None, b_rho=None):
    """Small shapes only. Returns (idx2, val2, alive) like attention()."""
    import struct
    B, T, K = idx.shape
    m = cfg.m
    acc = torch.float64
    pool_idx, pool_c = pool_selection(idx, val, gain, cfg.pool, cfg.norm_eps)
    phi = table.to(acc)
    d = code_width(table)
    h = torch.einsum("btk,btkd->btd", pool_c.to(acc),
                     (phi * d ** -0.5)[pool_idx.long()])
    y = h if w_v is None else h @ w_v.to(acc).t()
    sv = torch.einsum("btkd,btd->btk",
                      (phi * d ** -0.5)[pool_idx.long()], y)
    sv = sv * (pool_c != 0).to(sv.dtype)          # mirrors attention()
    v_ids, v_c = value_selection(pool_idx, sv, cfg.nu)
    rho_t = None
    if w_rho is not None:
        rho_t = torch.exp(-torch.nn.functional.softplus(
            h @ w_rho.to(acc) + b_rho.to(acc))) \
            .clamp_min(cfg.kv_rho_min)   # mirror attention()'s floor

    E = cfg.kv_evict_every
    R = cfg.kv_cap
    F = int(cfg.kv_grace_frac * R)
    win_idx = torch.zeros(B, T, cfg.K_out, dtype=torch.int32)
    win_val = torch.zeros(B, T, cfg.K_out, dtype=acc)
    alive = torch.zeros(B, T, cfg.K_out, dtype=torch.bool)

    def rank_key(item):
        v, a = item
        bits = struct.unpack("<i", struct.pack("<f", abs(float(a))))[0]
        return (-bits, v)

    for b in range(B):
        state: dict = {}          # key feature f -> {value feature v: coeff}
        born: dict = {}           # (f, v) -> True if first written this chunk
        first_write: dict = {}    # value feature -> first write time
        for t in range(T):
            sel_i, sel_c = pool_idx[b, t], pool_c[b, t].to(acc)
            if isinstance(adj_qk, tuple):        # cfg.qk_tied=False
                adj_k_, adj_q_ = adj_qk
                k_ids, k_c, _, _ = _oracle_qk_select_token(
                    sel_i, sel_c, adj_k_, g_q.to(acc), g_k.to(acc),
                    cfg.qk_k)
                _, _, q_ids, q_c = _oracle_qk_select_token(
                    sel_i, sel_c, adj_q_, g_q.to(acc), g_k.to(acc),
                    cfg.qk_k)
            else:
                k_ids, k_c, q_ids, q_c = _oracle_qk_select_token(
                    sel_i, sel_c, adj_qk, g_q.to(acc), g_k.to(acc),
                    cfg.qk_k)
            # ---- read (strictly causal: state excludes token t's write) ----
            scores: dict = {}
            for f, qc_ in zip(q_ids.tolist(), q_c.tolist()):
                row = state.get(f)
                if row is None:
                    continue
                for v, a in row.items():
                    scores[v] = scores.get(v, 0.0) + qc_ * a
            legal = [v for v, ft in first_write.items() if ft < t]
            s_le = torch.tensor([scores.get(v, 0.0) for v in legal],
                                dtype=acc)
            if len(legal):
                if cfg.gate_mode == "rms":
                    thr = cfg.gate_c * (s_le.pow(2).mean()).sqrt()
                else:
                    thr = torch.tensor(0.0, dtype=acc)
                # ties: ledger (first-write) position
                order = sorted(
                    range(len(legal)),
                    key=lambda i: (-abs(float(s_le[i])), first_write[legal[i]]))
                kept = [i for i in order if abs(float(s_le[i])) > float(thr)
                        ][:cfg.K_out]
                for slot, i in enumerate(kept):
                    win_idx[b, t, slot] = legal[i]
                    win_val[b, t, slot] = s_le[i]
                    alive[b, t, slot] = True
            # ---- decay + write ----
            rho = float(rho_t[b, t]) if rho_t is not None else cfg.rho
            for f in state:
                for v in state[f]:
                    state[f][v] *= rho
            for v in v_ids[b, t].tolist():
                first_write.setdefault(v, t)
            for f, kc_ in zip(k_ids.tolist(), k_c.tolist()):
                row = state.setdefault(f, {})
                for v, c in zip(v_ids[b, t].tolist(), v_c[b, t].tolist()):
                    if (f, v) not in born and v not in row:
                        born[(f, v)] = True
                    row[v] = row.get(v, 0.0) + float(kc_) * float(c)
            # ---- chunk-boundary eviction ----
            if (t + 1) % E == 0:
                for f, row in state.items():
                    items = [(v, a) for v, a in row.items() if a != 0.0]
                    prot = []
                    if F > 0:
                        new = [it for it in items if born.get((f, it[0]))]
                        prot = sorted(new, key=rank_key)[:F]
                    rest = [it for it in items if it not in prot]
                    keep = prot + sorted(rest, key=rank_key)
                    state[f] = dict(keep[:R])
                born.clear()
    idx2, val2 = merge_attention(idx, val.to(acc), gamma.to(acc),
                                 win_idx, win_val, alive, m, cfg.K)
    return idx2, val2, alive
