"""Head-labelled attention (cfg.attn_heads > 0; docs/ARCHITECTURE.md
section 4, "Attention").

The stream has two channels with their own top-K budgets: K_core slots of
CORE features (ids [0, m_core)) followed by K_attn slots of ATTENTION
features. An attention feature is a pair (i, h) -- core feature i < m_head,
written by head h -- packed as the id m_core + h * m_head + i, so every
core id is below every attention id and the concatenated row stays
ascending. Heads label only the first m_head core ids (the embedded ids
come first; m_head = m_core labels all). A "channel" c in [0, G), G =
n_h + 1, is 0 for core and h + 1 for head h (chan_of / core_of / pack).

One attention layer:

  1. positional: P_t = top-pos_k core features of x_hat_t. Head h proposes
       u(i, h) = sum_{s=1..S} W_pos[h, s] P_{t-s}(i)
     (offsets summed per feature), the top pos_out by |u| merge into the
     attention slots.
  2. pool = keys = query sources, from the stream after step 1: the top
     (pool - key_attn) core and top key_attn attention features, unit-
     normalized. No key map: a position's keys are its strongest features.
  3. values: the top-nu CORE pool features by the W_V score (as the
     single-channel attention).
  4. queries: pool entry (i, g) proposes (j, g') with weight
       W_Q[i, s] * A[g', g] * c_(i,g)  for j = wq_adj[i, s] and every g',
     W_Q shared by all channels (rows are core features; slot 0 is i
     itself). Kept: the top qk_k, at least q_floor per key channel.
     A query (j, g') reads the keys (j, g') written earlier.
  5. state + read: the single-channel sparse memory with rows indexed by
     the packed key id; the read is split by the query's key channel:
       z_t(v, g') = sum_j q_t(j, g') S_{t-1}(j, g'; v)
  6. output: the top out_kv values by sum_g' |z|, then the top out_kc of
     each channel among them, spread to heads,
       o(v, h) = sum_g' W_out[h, g'] z(v, g'),
     the top K_attn by |o| merge into the attention slots.
  Both proposal sets are scaled to unit RMS per token before their
  learned scales gamma_pos / gamma_attn (unit_rms).

Selections are detached (mask semantics); every value, coefficient and
mixing weight carries gradient through the selected entries.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

from seam.attention import (_Score, _kv_sparse_decay, _kv_sparse_scan_ref,
                            _prefix_width, _slot_ids, _slot_ids_pair,
                            build_ledger, densify, code_width, hashed_rho,
                            value_selection)
from seam.sparse import rms_normalize
from seam.kernels import decode_mix as _dmf
from seam.kernels import pos_heads as _pf
from seam.kernels import q_heads as _qf
from seam.kernels import row_topk as _rtk
from seam.kernels.kv_decay import chan_decay
from seam.kernels import replay as _replay
from seam.kernels import stream_ops as _so

_TINY = 1e-30


# --------------------------------------------------------------------------
# id packing
# --------------------------------------------------------------------------

def chan_of(ids, mc: int, mh: int):
    """Channel of packed ids: 0 for core, h + 1 for head h."""
    return torch.where(ids < mc, torch.zeros_like(ids),
                       (ids - mc).clamp_min(0) // mh + 1)


def core_of(ids, mc: int, mh: int):
    """Core feature of packed ids."""
    return torch.where(ids < mc, ids, (ids - mc).clamp_min(0) % mh)


def pack(ch, i, mc: int, mh: int):
    """Packed id of core feature i in channel ch (i < mh unless ch = 0)."""
    return torch.where(ch == 0, i, mc + (ch - 1) * mh + i)


# --------------------------------------------------------------------------
# the value map (cfg.head_vmap)
# --------------------------------------------------------------------------

def build_vmap(m_core: int, m_head: int, n_h: int, mode: str,
               seed: int = 0x5EA3) -> torch.Tensor:
    """[n_h, m_core] int32 value map: sigma_h(i), the slot in [0, m_head)
    at which head h writes core feature i (attention id m_core + h *
    m_head + sigma_h(i)), or -1: no attention feature.

    "hash" (every core id hashed, tokens and categories
    included): per head, the core ids in a random order fill the slots
    round-robin, so every slot holds floor or ceil(m_core / m_head) ids
    (2 at the recipe's 131,072 / 65,536), and two ids sharing a slot in
    one head share it in another only by chance (each head draws its own
    order: a pair collides in all 8 heads with probability ~(1/65,536)^7).
    A fixed CPU generator: every rank builds the same map.
    "drop": sigma_h(i) = i below m_head, -1 above: the model without a
    map, through the map's code path (the equivalence configuration).

    Collisions: two features of one slot are two candidates under one id
    (positional: per feature after the window's offsets are summed;
    decode: per value); when both win, the merge sums them, as it sums
    any equal ids."""
    sig = torch.empty(n_h, m_core, dtype=torch.int64)
    if mode == "drop":
        i = torch.arange(m_core)
        sig[:] = torch.where(i < m_head, i, torch.full_like(i, -1))
    elif mode == "hash":
        for h in range(n_h):
            g = torch.Generator().manual_seed(seed * 1009 + h)
            order = torch.randperm(m_core, generator=g)
            sig[h, order] = torch.arange(m_core) % m_head
    else:
        raise ValueError(f"head_vmap {mode!r}")
    return sig.to(torch.int32)


def vmap_of_cfg(cfg):
    """The config's value map (build_vmap) or None (head_vmap "off")."""
    if not cfg.attn_heads or cfg.head_vmap == "off":
        return None
    return build_vmap(cfg.m_core, cfg.m_head, cfg.attn_heads, cfg.head_vmap)


def vmap_slots(vmap, ids):
    """sigma_h(ids) for every head: ids [...] -> [..., n_h] int64."""
    return vmap.long()[:, ids.long()].movedim(0, -1)


def vmap_inverse(vmap, m_head: int, ids_of_core):
    """[n_h, m_head, R] int64: per head and slot, the values ids_of_core
    [m_core] takes on the core ids the slot holds (only values >= 0),
    ascending core id, -1-padded (R the largest count, >= 1). The tables
    of the readouts that name a slot by what it holds (the copy readout's
    tokens, the category evidence's metas)."""
    n_h, m_c = vmap.shape
    dev = vmap.device
    ok = (ids_of_core >= 0)[None].expand(n_h, -1) & (vmap >= 0)
    h_, c_ = ok.nonzero(as_tuple=True)                 # row-major: c asc
    key = h_ * m_head + vmap.long()[h_, c_]
    key, o = key.sort(stable=True)
    val = ids_of_core.long()[c_[o]]
    cnt = torch.bincount(key, minlength=n_h * m_head)
    R = max(1, int(cnt.max()) if key.numel() else 1)
    start = cnt.cumsum(0) - cnt
    r = torch.arange(key.numel(), device=dev) - start[key]
    out = torch.full((n_h * m_head, R), -1, dtype=torch.int64, device=dev)
    out[key, r] = val
    return out.view(n_h, m_head, R)


def vmap_rep(vmap, m_head: int):
    """[n_h, m_head] int64: per head and slot the lowest core id the slot
    holds, the slot itself where it holds none: the gate's init target of
    an attention feature (the core feature it carries)."""
    n_h, m_c = vmap.shape
    inv = vmap_inverse(vmap, m_head, torch.arange(m_c, device=vmap.device))
    first = inv[..., 0]
    s = torch.arange(m_head, device=vmap.device).expand(n_h, -1)
    return torch.where(first >= 0, first, s)


# --------------------------------------------------------------------------
# sparse helpers
# --------------------------------------------------------------------------

def dedupe_sum(ids: torch.Tensor, vals: torch.Tensor, fill: int):
    """Sum the values of equal ids along the last axis. Returns (uid, uval)
    of the same width: each distinct id once (ascending, at the front),
    unused positions (fill, 0). Differentiable in `vals`."""
    ids = ids.long()
    sid, order = ids.sort(-1)
    sv = vals.gather(-1, order)
    first = torch.ones_like(sid, dtype=torch.bool)
    first[..., 1:] = sid[..., 1:] != sid[..., :-1]
    run = first.long().cumsum(-1) - 1
    uval = torch.zeros_like(sv).scatter_add(-1, run, sv)
    uid = torch.full_like(sid, fill).scatter(-1, run, sid)
    return uid, uval


def _top_idx(key, k):
    """Indices of the k largest entries along the last axis (detached
    keys): value order for rows <= 256 wide, index order for wider ones. Rows up to 256 wide take a full sort, which is
    faster there than torch.topk (H200: [147k, 64] k=16 0.35-0.41 vs 0.57
    ms; [16k, 128] k=64 0.08 vs 0.15 ms); wider rows (up to 8192) take
    kernels/row_topk (one CTA per row; H200, [16k, W] k=64: W = 8192 0.28
    vs torch.topk 1.77 ms, 4608 0.21 vs 1.17, 4096 0.19 vs 1.08, 512 0.14
    vs 0.43), else torch.topk. Ties may resolve differently between them
    (row_topk: lowest index)."""
    if key.shape[-1] <= 256:
        # inside the compiled stage (as a graph break, torch.sort here was
        # slower: 938 -> 959 ms per 24-layer micro-batch)
        return key.sort(-1, descending=True).indices[..., :k]
    if _rtk.usable(key, k):
        return torch.ops.seam.row_topk(key.contiguous(), k)
    # index order, as row_topk: the selected entries are summed in the same
    # order whichever path ran
    return key.topk(k, dim=-1).indices.sort(-1).values


@torch.compiler.disable
def _sort_ids(t):
    """torch.sort outside the compiled stage (a graph break): for 512-wide
    int32 rows the compiled stage's own fused sort was slower than torch's
    sort kernel."""
    return t.sort(-1)


def _pos_attn() -> bool:
    """Attention's selections rank by max(x, 0), not |x| (cfg.pos_sel
    "attn", kernels/selmode.py)."""
    from seam.kernels import selmode
    return selmode.on("attn")


def topk_abs(ids, vals, k, valid=None, key16=False, clamp=False):
    """Top-k entries by |val| (selection detached), returned id-ascending.
    key16: select on bf16 keys (cfg.sel_bf16; ~35% faster at 4-8k wide,
    near-ties within bf16 rounding resolve arbitrarily). clamp (the
    stream merge under pos_sel "attn"): the key is max(val, 0), and a
    selected entry that is not positive comes out an exact zero with no
    gradient. The proposal stages (positional, decode) keep |val|: a
    proposal is an update, and a negative one can lower the value its id
    already holds; only what the merge writes is non-negative. (Ranking
    the proposals by max(val, 0) too was tried first: with fewer positive
    candidates than slots, negative proposals fill the rest in tie order,
    which differs between implementations and changes the result.)"""
    pos = clamp and _pos_attn()
    key = vals.detach().clamp_min(0) if pos else vals.detach().abs()
    key = key.to(torch.bfloat16) if key16 else key.float()
    if valid is not None:
        key = torch.where(valid, key, torch.full_like(key, -1.0))
    sel = _top_idx(key, k)
    i = ids.gather(-1, sel)
    v = vals.gather(-1, sel)
    if pos:
        v = torch.where(v > 0, v, torch.zeros_like(v))   # +0, not -0
    i, o = i.sort(-1)
    return i, v.gather(-1, o)


def scale_out(v, mode: str):
    """Scale a token's retrieved outputs before gamma_attn. "rms": unit RMS
    (unit_rms). "l1": unit mean |v|. "median": unit median of the nonzero
    |v|. The RMS is dominated by the largest entry, so one large read sets
    the scale of every other; the mean and the median are less (median: not
    at all) sensitive to it."""
    if mode == "rms":
        return unit_rms(v)
    vf = v.float()
    a = vf.abs()
    if mode == "l1":
        r = a.mean(-1, keepdim=True)
    elif mode == "median":
        r = torch.where(a > 0, a, torch.full_like(a, float("nan"))) \
            .nanmedian(-1, keepdim=True).values.nan_to_num(0.0)
    else:
        raise ValueError(f"out_norm {mode!r}")
    return (vf / r.clamp_min(1e-12)).to(v.dtype)


def unit_rms(v):
    """Scale a token's proposal values to unit RMS over its entries (fp32
    stats). Positional and content proposals live on very different scales
    (a read is a product of three unit-normalized coefficients, ~1e-2; a
    positional proposal is an x_hat, ~1): unnormalized, retrieved features
    never win a slot against the positional ones, and a feature that never
    enters the stream gets no gradient. gamma_pos / gamma_attn set the
    scales."""
    vf = v.float()
    r = vf.pow(2).mean(-1, keepdim=True).clamp_min(1e-24).rsqrt()
    return (vf * r).to(v.dtype)


def merge_channel(inc_idx, inc_val, prop_idx, prop_val, force=None):
    """Top-k of (incumbents + proposals) by |value|, k = the incumbents'
    width, id-ascending. Equal ids sum. The incumbents are k distinct ids,
    so the union always holds k distinct ids (zero-valued ones are absent
    features and lose to any nonzero entry). `force` [.., n_prop] bool:
    those proposals win a slot whatever their magnitude (at most k)."""
    k = inc_idx.shape[-1]
    ids = torch.cat([inc_idx.long(), prop_idx.long()], -1)
    vals = torch.cat([inc_val.float(), prop_val.float()], -1)
    big = torch.iinfo(torch.int64).max
    uid, uv = dedupe_sum(ids, vals, big)
    if force is None:
        i, v = topk_abs(uid, uv, k, valid=uid != big, clamp=True)
        return i.to(inc_idx.dtype), v.to(inc_val.dtype)
    f = torch.cat([torch.zeros_like(inc_val, dtype=torch.float32),
                   force.float()], -1)
    _, uf = dedupe_sum(ids, f, big)
    pos = _pos_attn()
    key = (uv.detach().clamp_min(0) if pos else uv.detach().abs()) \
        + (uf > 0).float() * 1e30
    key = torch.where(uid != big, key, torch.full_like(key, -1.0))
    sel = _top_idx(key, k)
    i = uid.gather(-1, sel)
    v = uv.gather(-1, sel)
    if pos:
        v = torch.where(v > 0, v, torch.zeros_like(v))   # +0, not -0
    i, o = i.sort(-1)
    return i.to(inc_idx.dtype), v.gather(-1, o).to(inc_val.dtype)


def merge_stream_ref(idx, val, pid, pval, gamma, Kc: int, compiled=True):
    """The torch chain kernels/stream_ops.merge_stream replaces (the
    reference; CPU, fp64, wide rows and the SEAM_STREAM_REF escape): the
    proposals at unit RMS times gamma merge into the stream's attention
    slots [Kc, K); the core slots pass through. -> (idx', val')."""
    mc = _c(merge_channel) if compiled else merge_channel
    a_idx, a_val = mc(idx[..., Kc:], val[..., Kc:], pid,
                      gamma.to(pval.dtype) * unit_rms(pval))
    return (torch.cat([idx[..., :Kc], a_idx], -1),
            torch.cat([val[..., :Kc], a_val.to(val.dtype)], -1))


# --------------------------------------------------------------------------
# 1. positional component
# --------------------------------------------------------------------------

def positional(core_idx, xh_core, w_pos, m_core, pos_k, k_out, m_head=None,
               key16=False, dedupe=True, vmap=None):
    """[B, T, Kc] core stream (ids, x_hat) -> top-k_out proposals (packed
    attention ids, values) of u(i, h) = sum_s W_pos[h, s] P_{t-s}(i), for
    i < m_head; with a value map (build_vmap) under the id m_core + h *
    m_head + sigma_h(i), for every i with sigma_h(i) >= 0."""
    mh = m_core if m_head is None else m_head
    B, T, Kc = core_idx.shape
    n_h, S = w_pos.shape
    sel = _top_idx(xh_core.detach().abs().float(), min(pos_k, Kc))
    pid = core_idx.gather(-1, sel).long()                 # [B, T, Kp]
    pv = xh_core.gather(-1, sel)
    Kp = pid.shape[-1]
    # window rows t-1 .. t-S; positions before the sequence start are
    # zero-valued copies of position 0's ids
    pid_p = torch.cat([pid[:, :1].expand(B, S, Kp), pid], 1)
    pv_p = torch.cat([torch.zeros_like(pv[:, :1]).expand(B, S, Kp), pv], 1)
    wid = pid_p.unfold(1, S, 1)[:, :T].flip(-1)            # [B, T, Kp, S]
    wv = pv_p.unfold(1, S, 1)[:, :T].flip(-1)              # offset s -> s-1
    if not dedupe:
        # every (feature, offset, head) occurrence is its own candidate,
        # u = v_(k,s) W_pos[h, s]; a feature repeated in the window is
        # summed only over its selected occurrences (the merge sums equal
        # ids). No per-token sort, gather or scatter over the window.
        hh = torch.arange(n_h, device=wid.device)
        u = wv.unsqueeze(-1) * w_pos.t().to(wv.dtype)        # [B,T,Kp,S,n_h]
        widl = wid.long().unsqueeze(-1)
        if vmap is None:
            pk = m_core + hh * mh + widl % mh
            valid = (widl < mh).expand_as(pk)
        else:
            sl = vmap_slots(vmap, widl.squeeze(-1))         # [B,T,Kp,S,n_h]
            valid = sl >= 0
            pk = m_core + hh * mh + torch.where(valid, sl, widl % mh)
        u = u * valid.to(u.dtype)
        n = Kp * S * n_h
        return topk_abs(pk.reshape(B, T, n), u.reshape(B, T, n), k_out,
                        valid.reshape(B, T, n), key16)
    wid = wid.reshape(B, T, Kp * S).to(torch.int32)          # int32 keys
    sid, order = wid.sort(-1)
    first = torch.ones_like(sid, dtype=torch.bool)
    first[..., 1:] = sid[..., 1:] != sid[..., :-1]
    run = first.long().cumsum(-1) - 1
    # contribution of entry (k, s) to head h: v_(k,s) * W_pos[h, s], formed
    # by broadcasting BEFORE the sort (a per-entry gather of W_pos has a
    # contended index_put backward: 1000x slower), then permuted
    contrib = (wv.unsqueeze(-1) * w_pos.t().to(wv.dtype)) \
        .reshape(B, T, Kp * S, n_h)
    contrib = contrib.gather(2, order.unsqueeze(-1).expand(-1, -1, -1, n_h))
    L = sid.shape[-1]
    u = torch.zeros(B, T, L, n_h, dtype=contrib.dtype, device=sid.device)
    u = u.scatter_add(2, run.unsqueeze(-1).expand(-1, -1, -1, n_h), contrib)
    uid = torch.zeros_like(sid).scatter(-1, run, sid).long()  # core id/run
    used = torch.zeros_like(first).scatter(-1, run, torch.ones_like(first))
    hh = torch.arange(n_h, device=sid.device)
    if vmap is None:
        pk = m_core + hh[None, None, None, :] * mh + (uid % mh).unsqueeze(-1)
        valid = (used & (uid < mh)).unsqueeze(-1).expand(-1, -1, -1, n_h)
    else:
        sl = vmap_slots(vmap, uid)                            # [B,T,L,n_h]
        valid = used.unsqueeze(-1) & (sl >= 0)
        pk = m_core + hh[None, None, None, :] * mh \
            + torch.where(sl >= 0, sl, (uid % mh).unsqueeze(-1))
    # an invalid entry is picked only when fewer than k_out are valid: it
    # must come out zero-valued (an unused run already is; a feature at
    # i >= m_head has no attention id, the modulo only keeps it in range)
    u = u * valid.to(u.dtype)
    return topk_abs(pk.reshape(B, T, L * n_h), u.reshape(B, T, L * n_h),
                    k_out, valid.reshape(B, T, L * n_h), key16)


def _pos_window_inputs(core_idx, xh_core, pos_k):
    """Each position's top-pos_k core entries by |x_hat| (ids, values): the
    window inputs of the fused positional kernel."""
    sel = _top_idx(xh_core.detach().abs().float(),
                   min(pos_k, xh_core.shape[-1]))
    return core_idx.gather(-1, sel).int(), xh_core.gather(-1, sel)


# --------------------------------------------------------------------------
# 2. pool / keys
# --------------------------------------------------------------------------

def head_pool(idx, xh, Kc, n_core, n_attn, split=False):
    """Top n_core core + top n_attn attention entries of the normalized
    stream, id-ascending, coefficients unit-normalized (split: each part
    to norm 1/sqrt(2), so neither channel's scale dwarfs the other's)."""
    sc = _top_idx(xh[..., :Kc].detach().abs().float(), n_core)
    sa = _top_idx(xh[..., Kc:].detach().abs().float(), n_attn) + Kc
    if split:
        cc = xh.gather(-1, sc).float()
        ca = xh.gather(-1, sa).float()
        cc = cc / (cc.pow(2).sum(-1, keepdim=True).clamp_min(_TINY).sqrt()
                   * math.sqrt(2))
        ca = ca / (ca.pow(2).sum(-1, keepdim=True).clamp_min(_TINY).sqrt()
                   * math.sqrt(2))
        sel = torch.cat([sc, sa], -1)
        c = torch.cat([cc, ca], -1)
        sel, o = sel.sort(-1)
        return idx.gather(-1, sel).contiguous(), \
            c.gather(-1, o).to(xh.dtype)
    sel = torch.cat([sc, sa], -1).sort(-1).values
    ids = idx.gather(-1, sel)
    c = xh.gather(-1, sel).float()
    n = c.pow(2).sum(-1, keepdim=True).clamp_min(_TINY).sqrt()
    return ids.contiguous(), (c / n).to(xh.dtype)


# --------------------------------------------------------------------------
# 4. queries
# --------------------------------------------------------------------------

def head_queries(pool_id, pool_c, wq_adj, wq_g, A, m_core, Q, floor,
                 m_head=None, key16=False, dedupe=True, vmap=None):
    """(q_ids packed (g', j), q_c, q_ch) [B, T, Q]. A target (j, g' > 0)
    exists only for j < m_head. With a value map (build_vmap) the target
    (j, g' > 0) reads the keys at slot sigma_{g'-1}(j) of channel g' (it
    exists where that slot does), and a fourth output carries the targets
    unmapped, packed with m_head = m_core (the W_Q evidence matches them
    against W_Q's core-id targets)."""
    mh = m_core if m_head is None else m_head
    B, T, P = pool_id.shape
    D = wq_adj.shape[1]
    G = A.shape[0]
    pid = pool_id.long()
    row = core_of(pid, m_core, mh)
    g_in = chan_of(pid, m_core, mh)
    tgt = wq_adj[row].reshape(B, T, P * D)                   # int32
    dt = torch.float64 if pool_c.dtype == torch.float64 else torch.float32
    # index_select (backward: index_add) instead of wq_g[row], and the
    # channel factor A[:, g] by a one-hot matmul per pool entry: per-entry
    # advanced-index gathers of small tables have a contended backward
    wg = wq_g.index_select(0, row.reshape(-1)).reshape(B, T, P, D).to(dt)
    w = (wg * pool_c.to(dt).unsqueeze(-1)).reshape(B, T, P * D)
    arow = F.one_hot(g_in, G).to(dt) @ A.t().to(dt)          # [B,T,P,G]
    L = P * D
    if dedupe:
        sid, order = _sort_ids(tgt)                          # int32 keys
        sw = w.gather(-1, order)
        sa = arow.gather(2, (order // D).unsqueeze(-1)
                         .expand(-1, -1, -1, G))
        contrib = (sw.unsqueeze(-1) * sa).transpose(2, 3)   # [B,T,G,L]
        first = torch.ones_like(sid, dtype=torch.bool)
        first[..., 1:] = sid[..., 1:] != sid[..., :-1]
        run = first.long().cumsum(-1) - 1
        q = torch.zeros(B, T, G, L, dtype=contrib.dtype, device=sid.device)
        q = q.scatter_add(3, run.unsqueeze(2).expand(-1, -1, G, -1), contrib)
        uid = torch.zeros_like(sid).scatter(-1, run, sid).long()
        used = torch.zeros_like(first).scatter(-1, run,
                                                torch.ones_like(first))
    else:
        # every (pool entry, W_Q slot) pair is its own candidate; a target
        # reached twice may be selected twice, which reads the same as one
        # query with the summed coefficient (the read is linear in q)
        q = (w.reshape(B, T, P, D, 1) * arow.unsqueeze(3)) \
            .reshape(B, T, L, G).transpose(2, 3)            # [B,T,G,L]
        uid = tgt.long()
        used = torch.ones_like(uid, dtype=torch.bool)
    key = q.detach().abs()
    gg = torch.arange(G, device=q.device)
    if vmap is None:
        ok_t = used.unsqueeze(2) & ((gg[None, None, :, None] == 0)
                                    | (uid.unsqueeze(2) < mh))
    else:
        # the targets' slots per head channel; channel 0 keeps j
        sl = torch.cat([uid.unsqueeze(2), vmap_slots(vmap, uid)
                        .transpose(2, 3)], 2)                 # [B,T,G,L]
        ok_t = used.unsqueeze(2) & ((gg[None, None, :, None] == 0)
                                    | (sl >= 0))
    key = torch.where(ok_t, key, torch.full_like(key, -1.0))
    if floor:
        # the per-channel floor by repeated argmax: torch.topk with a tiny
        # k over [N, G, L] took 2 ms per layer (8 layers' worth of the
        # decode's whole selection)
        mark = torch.zeros_like(key, dtype=torch.bool)
        kk = key
        for _ in range(floor):
            am = kk.argmax(-1, keepdim=True)
            mark.scatter_(-1, am, True)
            kk = kk.masked_fill(mark, -2.0)
        key = torch.where(mark & (key > 0), key + 1e30, key)
    if key16:
        key = key.to(torch.bfloat16)
    sel = _top_idx(key.reshape(B, T, G * L), Q)
    g4, u4 = gg[None, None, :, None], uid.unsqueeze(2)
    # (j >= m_head, g' > 0) has no id: masked above (key -1, q_c 0); the
    # modulo only keeps its placeholder id in range
    if vmap is None:
        pk = pack(g4, torch.where(g4 == 0, u4, u4 % mh), m_core, mh)
    else:
        pk = pack(g4, torch.where(g4 == 0, u4, torch.where(
            sl >= 0, sl, u4 % mh)), m_core, mh)                # [B,T,G,L]
    q_ids = pk.reshape(B, T, G * L).gather(-1, sel)
    q_c = q.reshape(B, T, G * L).gather(-1, sel)
    ok = key.reshape(B, T, G * L).gather(-1, sel) >= 0
    q_c = q_c * ok
    q_ch = chan_of(q_ids, m_core, mh).to(torch.int32)
    if vmap is None:
        return q_ids, q_c, q_ch
    # unmapped targets (an absent one keeps the placeholder j % m_head,
    # the target the evidence sees without a map)
    raw = pack(g4, torch.where((g4 == 0) | (sl >= 0), u4, u4 % mh),
               m_core, m_core)
    return q_ids, q_c, q_ch, raw.reshape(B, T, G * L).gather(-1, sel)


# --------------------------------------------------------------------------
# 5. the channel-split scan
# --------------------------------------------------------------------------

def _chan_scan_ref(qsid, qc, qch, ksid, kc, vsid, vc, Nk, Nv, kq, kk, nu,
                   rho, C, cap, grace_frac, G):
    """Reference: one single-channel scan per key channel, queries of the
    other channels zeroed. Keys padded to the query width (the reference
    scan takes one width for both)."""
    B, T, _ = ksid.shape
    if kk < kq:
        pad = kq - kk
        ksid = torch.cat([ksid, torch.full((B, T, pad), Nk, dtype=ksid.dtype,
                                           device=ksid.device)], -1)
        kc = torch.cat([kc, torch.zeros(B, T, pad, dtype=kc.dtype,
                                        device=kc.device)], -1)
    elif kq < kk:
        pad = kk - kq
        qsid = torch.cat([qsid, torch.full((B, T, pad), Nk, dtype=qsid.dtype,
                                           device=qsid.device)], -1)
        qc = torch.cat([qc, torch.zeros(B, T, pad, dtype=qc.dtype,
                                        device=qc.device)], -1)
        qch = torch.cat([qch, torch.zeros(B, T, pad, dtype=qch.dtype,
                                          device=qch.device)], -1)
    k = max(kq, kk)
    out = []
    for g in range(G):
        qg = qc * (qch == g).to(qc.dtype)
        out.append(_kv_sparse_scan_ref(qsid, qg, ksid, kc, vsid, vc, Nk, Nv,
                                       k, nu, rho, C, cap,
                                       grace_frac=grace_frac))
    return torch.stack(out, 2)                               # [B, T, G, Nv]


def _decay_terms(rho, B, T, C):
    """The channel scan's decay inputs (rscale, winv, lread, lc) from the
    per-token decay rho [B, T]: _kv_sparse_decay without its unused
    within-chunk matrix."""
    _, rscale, winv, lread, lc = _kv_sparse_decay(rho, B, T, C, rho.device,
                                                  False)
    return rscale, winv, lread, lc


def chan_scan(qsid, qc, qch, ksid, kc, vsid, vc, Nk, Nv, kq, kk, nu, rho, C,
              cap, grace_frac, G):
    """[B, T, G, Nv] score block over the value ledger, split by the
    query's key channel. Fused CUDA Function when available."""
    T = ksid.shape[1]
    n1v_max = _prefix_width(T, nu, Nv, 1)
    ok = (vc.is_cuda and vc.dtype != torch.float64 and T % C == 0
          and n1v_max * 4 + 512 <= 49152
          and not os.environ.get("SEAM_KV_SCAN_REF"))
    if ok:
        from seam.kernels import kv_chan_cuda
        ok = kv_chan_cuda.available()
    if ok:
        from seam.kernels.kv_chan_cuda import KvChanScanFn
        B = ksid.shape[0]
        # the decay factors as one Function (kernels/kv_decay: 4 launches
        # against ~100 forward + backward; bit-identical forward)
        rscale, winv, lread, lc = chan_decay(rho, B, T, C, vc.device)
        ten = (qsid, qch, ksid, vsid, qc, kc, vc, rscale, winv, lread, lc)
        con = (Nk, Nv, kq, kk, nu, cap, int(grace_frac * cap), 0, G)
        if os.environ.get("SEAM_REPLAY_SCAN"):
            # PROBE (opt-in): the scan's forward and backward each replayed
            # from one recording (kernels/replay.py apply)
            return _replay.apply(KvChanScanFn, ten, con)
        return KvChanScanFn.apply(*ten, *con)
    return _chan_scan_ref(qsid, qc, qch, ksid, kc, vsid, vc, Nk, Nv, kq, kk,
                          nu, rho, C, cap, grace_frac, G)



def chan_scan_sel(qsid, qc, qch, ksid, kc, vsid, vc, Nk, Nv, kq, kk, nu, rho,
                  C, cap, grace_frac, G, kv):
    """(vsel [B, T, kv], zz [B, T, G, kv]) for out_sel abs_sum without the
    dense Z (seam/kernels/kv_chan_sel.py), or None: the dense channel scan
    then serves. OPT-IN (SEAM_HEADS_SEL_FAST=1): at 24 layers, B = 16 it
    is slower than the dense path (1125 vs 1084 ms per micro-batch; the
    per-token match of ~10k candidate entries against the selection costs
    more than the dense read's tensor-core bmm and coalesced writes), and
    its backward is the dense one. Kept as the correct, tested starting
    point for a sparse backward."""
    T = ksid.shape[1]
    if (not os.environ.get("SEAM_HEADS_SEL_FAST")
            or os.environ.get("SEAM_HEADS_SEL_REF") or not vc.is_cuda
            or vc.dtype == torch.float64 or T % C or kv & (kv - 1)
            or cap & (cap - 1) or kv > _prefix_width(C, nu, Nv, 1)
            or _prefix_width(T, nu, Nv, 1) * 4 + 512 > 49152
            or os.environ.get("SEAM_KV_SCAN_REF")):
        return None
    from seam.kernels import kv_chan_cuda
    if not kv_chan_cuda.available():
        return None
    from seam.kernels.kv_chan_sel import KvChanSelFn
    B = ksid.shape[0]
    rscale, winv, lread, lc = chan_decay(rho, B, T, C, vc.device)
    return KvChanSelFn.apply(qsid, qch, ksid, vsid, qc, kc, vc, rscale, winv,
                             lread, lc, Nk, Nv, kq, kk, nu, cap,
                             int(grace_frac * cap), 0, G, kv)

def chan_scan_out(qsid, qc, qch, ksid, kc, vsid, vc, Nk, Nv, kq, kk, nu, rho,
                  C, cap, grace_frac, G, kv, mode, k16):
    """(vsel [B, T, kv], zz [B, T, G, kv]): the dense channel scan with the
    decode's value selection inside the Function
    (kv_chan_cuda.KvChanScanOutFn), or None (the dense scan + head_outputs
    then serve; SEAM_SCAN_OUT_REF=1 forces that). The same vsel and zz as
    that path, bit for bit; the backward takes the gradient of the selected
    scores and never builds the dense [B, T, G, Nv] gradient."""
    T = ksid.shape[1]
    if (os.environ.get("SEAM_SCAN_OUT_REF") or not vc.is_cuda
            or vc.dtype == torch.float64 or T % C or kv > Nv
            or not torch.is_tensor(rho)
            or _prefix_width(T, nu, Nv, 1) * 4 + 512 > 49152
            or os.environ.get("SEAM_KV_SCAN_REF")
            or os.environ.get("SEAM_REPLAY_SCAN")):
        return None
    from seam.kernels import kv_chan_cuda
    if not kv_chan_cuda.available():
        return None
    B = ksid.shape[0]
    rscale, winv, lread, lc = chan_decay(rho, B, T, C, vc.device)
    ten = (qsid, qch, ksid, vsid, qc, kc, vc, rscale, winv, lread, lc)
    con = (Nk, Nv, kq, kk, nu, cap, int(grace_frac * cap), 0, G, int(kv),
           str(mode), bool(k16))
    if os.environ.get("SEAM_SCAN_REPLAY"):
        # PROBE (opt-in), NEGATIVE: the scan's forward and
        # its backward each replayed from one recording (kernels/replay.py
        # apply), bit-identical to eager (SEAM_REPLAY_CHECK in test_model
        # and test_heads). One rank, 8 x 8, same load: 1,859-1,904 ms
        # per step against 1,836-1,884 eager. The forward's host time did
        # not move (892 vs 885 ms per step): 11 inputs are copied in and 2
        # outputs + 32 saved tensors cloned out, as many host calls as the
        # ~45 launches they replace; the backward's host time fell 24 ms
        # per step but its total rose 17 (the saved tensors copied back
        # in). It would need the saved tensors packed into a few buffers.
        return _replay.apply(kv_chan_cuda.KvChanScanOutFn, ten, con)
    return kv_chan_cuda.KvChanScanOutFn.apply(*ten, *con)


# --------------------------------------------------------------------------
# 6. decode + output mix
# --------------------------------------------------------------------------

def head_outputs(Z, cand_v, w_out, m_core, out_kv, out_kc, k_out,
                 m_head=None, tot=None, key16=False, vmap=None):
    """Z [B, T, G, Nv] -> top-k_out (packed (h, v) ids, o values).

    Value-first: the top out_kv values by sum_g' |z(v, g')| (one selection
    over the value ledger, the single-channel decode's width), then the
    top out_kc of each channel among them, spread to heads by W_out
    (decode_mix). tot: the selection key when the caller has it
    (abs_sum_channels, or |sum_g' z| under out_sel abs_sum)."""
    B, T, G, Nv = Z.shape
    kv = min(out_kv, Nv)
    if tot is None:
        tot = Z.detach().abs().sum(2, dtype=torch.float32)  # [B,T,Nv]
    vsel = _top_idx(tot, kv)                                 # [B,T,kv]
    zz = Z.gather(-1, vsel.unsqueeze(2).expand(B, T, G, kv))  # [B,T,G,kv]
    return decode_mix(zz, vsel, cand_v, w_out, m_core, out_kc, k_out,
                      m_head, key16, vmap)


def decode_mix(zz, vsel, cand_v, w_out, m_core, out_kc, k_out, m_head=None,
               key16=False, vmap=None):
    """zz [B, T, G, kv]: the per-channel scores of the kv selected value
    slots vsel [B, T, kv] -> top-k_out (packed (h, v) ids, o values): per
    channel the top out_kc of the kv, spread to heads by W_out. With a
    value map (build_vmap) value v goes out of head h as m_core + h *
    m_head + sigma_h(v); two values sharing a slot are two candidates."""
    mh = m_core if m_head is None else m_head
    B, T, G, kv = zz.shape
    n_h = w_out.shape[0]
    dt = torch.float64 if zz.dtype == torch.float64 else torch.float32
    kc = min(out_kc, kv)
    # per channel, keep the top kc of the kv values; the kv values are
    # distinct, so the head mix is a matmul over channels (no dedupe)
    sel2 = _top_idx(zz.detach().abs().float(), kc)           # [B,T,G,kc]
    keep = torch.zeros_like(zz, dtype=torch.bool).scatter(-1, sel2, True)
    zk = (zz.to(dt) * keep).transpose(2, 3)                  # [B,T,kv,G]
    o = zk @ w_out.t().to(dt)                                # [B,T,kv,n_h]
    vid = cand_v.long().gather(1, vsel.reshape(B, -1)).reshape(B, T, kv)
    hh = torch.arange(n_h, device=zz.device)
    if vmap is None:
        pk = m_core + hh[None, None, None, :] * mh \
            + (vid % mh).unsqueeze(-1)
        alive = keep.any(2) & (zz.detach() != 0).any(2) & (vid < mh)
        valid = alive.unsqueeze(-1).expand(-1, -1, -1, n_h)
    else:
        sl = vmap_slots(vmap, vid)                            # [B,T,kv,n_h]
        pk = m_core + hh[None, None, None, :] * mh \
            + torch.where(sl >= 0, sl, (vid % mh).unsqueeze(-1))
        alive = keep.any(2) & (zz.detach() != 0).any(2)
        valid = alive.unsqueeze(-1) & (sl >= 0)
    o = o * valid.to(o.dtype)      # picked only when short: zero-valued
    return topk_abs(pk.reshape(B, T, kv * n_h), o.reshape(B, T, kv * n_h),
                    k_out, valid.reshape(B, T, kv * n_h), key16)


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _abs_sum_ch(z_ptr, out_ptr, Nv, G: tl.constexpr, BV: tl.constexpr):
        """out[r, v] = sum_g |z[r, g, v]| (fp32), g in order 0..G-1."""
        r = tl.program_id(0).to(tl.int64)
        v = tl.program_id(1) * BV + tl.arange(0, BV)
        ok = v < Nv
        acc = tl.zeros([BV], dtype=tl.float32)
        for g in tl.static_range(G):
            acc += tl.abs(tl.load(z_ptr + (r * G + g) * Nv + v, mask=ok,
                                  other=0.0).to(tl.float32))
        tl.store(out_ptr + r * Nv + v, acc.to(out_ptr.dtype.element_ty),
                 mask=ok)
except ImportError:                                     # pragma: no cover
    _abs_sum_ch = None


def abs_sum_channels(Z, key16=False):
    """sum_g' |z(v, g')| [B, T, Nv] fp32 for the decode's value selection,
    Z [B, T, G, Nv] detached. A streaming kernel (contiguous value blocks,
    a loop over the G channels): the compiled stage's reduction over the
    middle axis read Z at ~1 TB/s (1.28 ms per layer at B = 16, Z = 1.2
    GB; this runs at ~0.35 ms). Sums in channel order; the compiled
    reduction's order may differ at fp32 rounding."""
    B, T, G, Nv = Z.shape
    if _abs_sum_ch is None or not Z.is_cuda or Z.dtype == torch.float64:
        return Z.detach().abs().sum(2, dtype=torch.float32)
    Zc = Z.detach().contiguous()
    out = torch.empty(B, T, Nv, device=Z.device,
                      dtype=torch.bfloat16 if key16 else torch.float32)
    BV = 1024
    _abs_sum_ch[(B * T, triton.cdiv(Nv, BV))](Zc, out, Nv, G=G, BV=BV,
                                              num_warps=4)
    return out

# --------------------------------------------------------------------------
# value map readouts
# --------------------------------------------------------------------------

VMAP_STATS = ("pos_hi", "pos_coll", "pos_coll_tok", "dec_hi", "dec_coll",
              "dec_coll_tok")


def _hi_coll(ids, vals, m_c, mh, vmap):
    """Unrestricted proposals (packed with m_head = m_core: id m_c + h m_c
    + i for every core feature i) -> (share of the nonzero ones with i >=
    m_head; share of the nonzero ones whose (head, sigma_h(i)) another
    nonzero one of the same token also holds; share of tokens with such a
    collision). vmap None: slot i = i (no collision)."""
    ids = ids.long()
    live = vals != 0
    i = (ids - m_c).clamp_min(0) % m_c
    h = (ids - m_c).clamp_min(0) // m_c
    slot = i if vmap is None else vmap.long()[h, i]
    W = ids.shape[-1]
    key = torch.where(live & (slot >= 0), h * mh + slot,
                      -1 - torch.arange(W, device=ids.device))
    sk = key.sort(-1).values
    dup = torch.zeros_like(sk, dtype=torch.bool)
    eq = sk[..., 1:] == sk[..., :-1]
    dup[..., 1:] |= eq
    dup[..., :-1] |= eq
    dup &= sk >= 0
    n = live.sum().clamp_min(1).float()
    tok = live.any(-1).sum().clamp_min(1).float()
    return ((live & (i >= mh)).sum() / n, dup.sum() / n,
            dup.any(-1).sum() / tok)


@torch.no_grad()
def vmap_readout(core_idx, xh_core, w_pos, zz, vsel, cand_v, w_out, cfg,
                 vmap, n_seq: int = 2):
    """[6] fp32 readouts (VMAP_STATS) of the value map on the first n_seq
    sequences, positional then decode: share of the nonzero proposals
    from core ids >= m_head, share of them in a collision (their (head,
    slot) held by another proposal of the same token), share of tokens
    with a collision. Taken over the UNRESTRICTED selection (every core
    feature labelled as itself, m_head = m_core; eager torch), which is
    the model's own selection up to the collisions' sums. Without a map
    the first share is what the model drops."""
    m_c, mh = cfg.m_core, cfg.m_head
    n = min(n_seq, core_idx.shape[0])
    pid, pv = positional(core_idx[:n], xh_core[:n].float(),
                         w_pos.detach().float(), m_c, cfg.pos_k,
                         cfg.pos_out, m_c, False, True)
    oi, ov = decode_mix(zz[:n].float(), vsel[:n], cand_v[:n],
                        w_out.detach().float(), m_c, cfg.out_kc, cfg.K_attn,
                        m_c, False)
    return torch.stack([*_hi_coll(pid, pv, m_c, mh, vmap),
                        *_hi_coll(oi, ov, m_c, mh, vmap)]).float()


# --------------------------------------------------------------------------
# the attention half of a layer
# --------------------------------------------------------------------------

_COMPILED = {}
_ON_CUDA = [False]


def _c(fn):
    """torch.compile'd stage (on CUDA; SEAM_HEADS_NO_COMPILE=1 escape): the
    stages are
    chains of small elementwise / gather / scatter ops around batch-global
    sorts and top-ks, launch-bound at these shapes. Compiled and eager
    stages compute the same thing up to fp32 summation order AND THE ORDER
    OF EQUAL SORT KEYS (measured): inductor lowers a sort of a
    row <= 512 wide to a bitonic network without a tie rule
    (triton_helpers.sort_with_index, stable=False), torch.sort keeps equal
    keys in index order. A top-k cut through equal keys (bf16 values: ~2%
    of tokens in a merge) therefore keeps different entries compiled and
    eager; kernels/stream_ops.bitonic_desc reproduces the network. Past
    dynamo's recompile limit (8 input shapes per function) a stage runs
    eager without notice, tie order included."""
    if os.environ.get("SEAM_HEADS_NO_COMPILE") or not _ON_CUDA[0]:
        return fn
    c = _COMPILED.get(fn)
    if c is None:
        if os.environ.get("SEAM_HEADS_CUDAGRAPHS"):
            # PROBE (opt-in): the compiled kernels of a stage replayed
            # from CUDA graphs by torch's own "reduce-overhead" mode
            # (cudagraph trees: one recording per call site along the
            # step's call sequence, outputs kept alive in the tree)
            c = torch.compile(fn, dynamic=False, mode="reduce-overhead")
        else:
            c = torch.compile(fn, dynamic=False)
        _COMPILED[fn] = c
    return c

def _ledgers(pool_id, q_ids, v_ids, Nk, Nv, T, m):
    """The scan's bookkeeping (integers, no gradient): the key ledger of
    the pool ids and the value ledger of the value ids, both deduplicated
    in first-write order, and every write's / query's slot in them.
    -> (ksid [B, T, P], qsid [B, T, Q], vsid [B, T, nu], cand_v [B, Nv]).
    Fixed shapes, no host sync, no data-dependent allocation: recordable
    (kernels/replay.py)."""
    cand_k, tau_k = build_ledger(pool_id, Nk, T, m)
    ksid, qsid = _slot_ids_pair(cand_k, tau_k, pool_id, q_ids, m, T)
    cand_v, tau_v = build_ledger(v_ids, Nv, T, m)
    vsid = _slot_ids(cand_v, tau_v, v_ids, m, T)
    return ksid, qsid, vsid, cand_v


class _NoRegion:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NO_REGION = _NoRegion()


def _no_region(_name):
    return _NO_REGION


def values_and_decay(blk, cfg, pool_id, pool_c, table, m_c):
    """Step 3 of head attention: the nu values a position writes (ids,
    coefficients normalized to length 1) and its decay rho_t [B, T] fp32.

    The defaults (value_sel="wv", rho_mode="hashed") read both from the
    pool hash h = sum_j c_j phi_j [B, T, d]: scores <phi_j, W_V h>, decay
    exp(-softplus(<w_rho, h> + b_rho)).

    The hash-free variants (MODEL CHANGES, not speedups):
      value_sel="top":  score = the pool coefficient c_j (no parameters;
                        what "wv" is at init without the code crosstalk);
      value_sel="diag": score = (1 + value_diag_scale * v_diag[j]) * c_j;
      rho_mode="layer": rho = exp(-softplus(b_rho)), one per layer.
    5e8 results (seed 1338, the defaults 3.8949): layer decay 3.9081;
    + top 3.9210; + diag 3.9061 / 3.8961 / 3.9058 at scale 1 / 5 / 20;
    128-wide hashed decay (--d 128) + diag at scale 5 3.8905, the
    setting the recipe uses (value_sel="diag", value_diag_scale 5, d 128).
    Candidates are the pool's core features with a nonzero coefficient in
    every mode. h is not built when nothing reads it, and a block only
    has the parameters its mode reads (w_v for "wv", v_diag for "diag",
    w_rho for "hashed")."""
    need_h = cfg.value_sel == "wv" or cfg.rho_mode == "hashed"
    h = densify(pool_id, pool_c, table) if need_h else None
    ok = (pool_c != 0) & (pool_id < m_c)
    if cfg.value_sel == "wv":
        sv = _Score.apply(pool_id, h @ blk.w_v.t(), table,
                          code_width(table) ** -0.5)
        if _so.vmask_usable(sv, pool_c, pool_id):
            sv = _so.value_mask(sv, pool_c, pool_id, m_c)
        else:
            sv = sv * ok.to(sv.dtype)
    else:
        sv = pool_c
        if cfg.value_sel == "diag":
            # index_select, not v_diag[...]: advanced indexing's backward
            # (index_put with accumulate) took 40 ms per call on a B200 at
            # [16, 1024, 32] against 0.8 ms and doubled the step time
            # (4.8 s vs 2.6 s per step in 5e8-token runs)
            vd = blk.v_diag.index_select(
                0, pool_id.long().clamp_max(m_c - 1).reshape(-1)
            ).view(pool_id.shape)
            sv = sv * (1.0 + cfg.value_diag_scale * vd.to(sv.dtype))
        sv = sv * ok.to(sv.dtype)
    if _pos_attn():
        # no negative value coefficient is written (and |score| below then
        # ranks by the signed score)
        sv = sv.clamp_min(0)
    v_ids, v_c = value_selection(pool_id, sv, cfg.nu)
    if cfg.rho_mode == "hashed":
        rho_t = hashed_rho(h, blk.w_rho, blk.b_rho, cfg.kv_rho_min)
    else:
        x = blk.b_rho.float()
        rho = torch.exp(-torch.nn.functional.softplus(x)).clamp_min(
            cfg.kv_rho_min)
        rho_t = rho.expand(pool_id.shape[:2]).contiguous()
    return v_ids, v_c, rho_t


def head_attention(blk, idx, val, table, cfg, step=0):
    """(idx, val) [B, T, K] two-channel stream -> (idx2, val2, stats)."""
    Kc, m_c, m_h = cfg.K_core, cfg.m_core, cfg.m_head
    G = cfg.attn_heads + 1
    B, T, K = idx.shape
    gain = blk.gain_attn
    # region labels for the profiling benches; without a profiler each
    # record_function block is ~4 us of host time, 7 per layer
    rf = torch.profiler.record_function \
        if torch.autograd._profiler_enabled() else _no_region
    _ON_CUDA[0] = idx.is_cuda
    # the value map (cfg.head_vmap, build_vmap); None: slot i is core id
    # i. With a map the fused positional, query and decode kernels take
    # the map (one int32 lookup where they form an attention id);
    # SEAM_VMAP_REF=1 runs those three stages' torch paths instead (the
    # reference the kernels are tested against, tests/test_head_vmap.py).
    vmap = getattr(blk, "head_vmap", None)
    fz = vmap is None or not os.environ.get("SEAM_VMAP_REF")
    diag = bool(blk.__dict__.get("_vmap_diag")) and m_h < m_c
    if idx.is_cuda and not _rtk._ok and _rtk._err is None:
        _rtk.available()       # eager build/load; the stages read the flag
    k16 = bool(cfg.sel_bf16)
    # ---- 1. positional ----
    kp = min(cfg.pos_k, Kc)
    with rf("heads.positional"):
        if (cfg.pos_dedupe and idx.is_cuda and fz
                and _pf.usable(idx, blk.w_pos, cfg.pos_out, kp)):
            # the dedupe path fused per token (kernels/pos_heads)
            if _so.rms_top_usable(idx, val, gain, Kc, kp):
                # the stream's RMSNorm and the window inputs in one launch
                # (kernels/stream_ops; bit-identical to the two below)
                pid, pv = _so.rms_top(idx, val, gain, cfg.norm_eps, Kc, kp)
            else:
                xh = rms_normalize(idx, val, gain, cfg.norm_eps)
                pid, pv = _c(_pos_window_inputs)(idx[..., :Kc],
                                                 xh[..., :Kc], cfg.pos_k)
            p_ids, p_val = _pf.positional_fused(
                pid, pv, blk.w_pos, m_c, m_c if m_h is None else m_h,
                cfg.pos_out, k16, vmap)
        else:
            xh = rms_normalize(idx, val, gain, cfg.norm_eps)
            p_ids, p_val = _c(positional)(idx[..., :Kc], xh[..., :Kc],
                                          blk.w_pos, m_c, cfg.pos_k,
                                          cfg.pos_out, m_h, k16,
                                          cfg.pos_dedupe, vmap)
    _tap = blk.__dict__.get("meta_tap")
    if _tap is not None:
        # layer 0's positional proposals and their gradient: the window
        # co-activity evidence of seam/meta_rewire.py
        _tap(p_ids, p_val)
    with rf("heads.merge_pos"):
        if _so.merge_usable(idx, val, p_ids, p_val, Kc):
            # unit_rms, the gamma scale, the merge and the cat back into
            # the stream as one Function (kernels/stream_ops; the forward
            # bit-identical to the chain below)
            idx1, val1, _ = _so.merge_stream(idx, val, p_ids, p_val,
                                             blk.gamma_pos, Kc)
        else:
            idx1, val1 = merge_stream_ref(idx, val, p_ids, p_val,
                                          blk.gamma_pos, Kc)
    # ---- 2. pool / keys ----
    xh1 = rms_normalize(idx1, val1, gain, cfg.norm_eps)
    n_attn = cfg.key_attn
    pool_id, pool_c = _c(head_pool)(idx1, xh1, Kc, cfg.pool - n_attn, n_attn,
                                split=cfg.pool_split)
    # ---- 3. values + decay ----
    v_ids, v_c, rho_t = values_and_decay(blk, cfg, pool_id, pool_c, table,
                                         m_c)
    # ---- 4. queries ----
    with rf("heads.queries"):
        q_raw = None
        if (cfg.q_dedupe and pool_id.is_cuda and fz
                and _qf.usable(pool_id, pool_id.shape[-1],
                               blk.wq_adj.shape[1], G, cfg.qk_k,
                               cfg.q_floor)):
            # the dedupe path fused per token (kernels/q_heads)
            qo = _qf.head_queries_fused(
                pool_id, pool_c, blk.wq_adj, blk.wq_g, blk.head_A, m_c,
                m_c if m_h is None else m_h, cfg.qk_k, cfg.q_floor, k16,
                out_dtype=val.dtype, vmap=vmap)
            q_ids, q_c, q_ch = qo[:3]
            if vmap is not None:
                q_raw = qo[3]
        elif vmap is None:
            q_ids, q_c, q_ch = _c(head_queries)(
                pool_id, pool_c, blk.wq_adj, blk.wq_g, blk.head_A, m_c,
                cfg.qk_k, cfg.q_floor, m_h, k16, cfg.q_dedupe)
        else:
            q_ids, q_c, q_ch, q_raw = _c(head_queries)(
                pool_id, pool_c, blk.wq_adj, blk.wq_g, blk.head_A, m_c,
                cfg.qk_k, cfg.q_floor, m_h, k16, cfg.q_dedupe, vmap)
    if (getattr(blk, "qk_ev_q", None) is not None and blk.training
            and torch.is_grad_enabled() and q_c.requires_grad):
        if q_raw is None:
            ctx = (blk, pool_id.detach(), pool_c.detach(), q_ids.detach(),
                   blk.head_A.detach().float(), m_c, step, m_h,
                   cfg.wq_ev_norm == "row")
        else:
            # the evidence in core-id space: targets unmapped, the pool's
            # attention entries as (slot, channel), both packed with
            # m_head = m_core (W_Q's row for an attention input is its
            # slot's, as without a map)
            pd = pool_id.detach().long()
            praw = pack(chan_of(pd, m_c, m_h), core_of(pd, m_c, m_h),
                        m_c, m_c)
            ctx = (blk, praw, pool_c.detach(), q_raw.detach(),
                   blk.head_A.detach().float(), m_c, step, m_c,
                   cfg.wq_ev_norm == "row")
        q_c.register_hook(lambda g, ctx=ctx: _wq_evidence(g, *ctx))
    # ---- 5. ledgers + scan ----
    P = pool_id.shape[-1]
    Nk = T * P
    Nv = cfg.n_cand_eff
    with rf("heads.ledgers"):
        # one recording for every layer (kernels/replay.py): the stage is
        # ~100 small integer kernels on fixed shapes (80 launches and ~0.6
        # ms of host time per layer when issued eagerly, 0.05 ms replayed;
        # SEAM_NO_REPLAY=1 is the eager reference)
        ksid, qsid, vsid, cand_v = _replay.call(
            _ledgers, (pool_id, q_ids.to(torch.int32), v_ids),
            (Nk, Nv, cfg.T, cfg.m))
    sargs = (qsid, q_c.to(val.dtype), q_ch, ksid, pool_c, vsid, v_c, Nk, Nv,
             cfg.qk_k, P, cfg.nu, rho_t, cfg.C_chunk, cfg.kv_cap,
             cfg.kv_grace_frac, G)
    ckpt = (cfg.checkpoint_attention and torch.is_grad_enabled()
            and val.requires_grad)
    sel = None
    if cfg.out_sel == "abs_sum" and not ckpt:
        # the read for the selected values only (no dense Z); None where
        # only the dense scan applies (and under checkpointing)
        with rf("heads.scan"):
            sel = chan_scan_sel(*sargs, cfg.out_kv)
    if sel is None and not ckpt:
        # the dense scan with the value selection inside its Function: the
        # same selected scores, and a backward that takes their gradient
        # directly (no dense [B, T, G, Nv] gradient block)
        with rf("heads.scan"):
            sel = chan_scan_out(*sargs, min(cfg.out_kv, Nv), cfg.out_sel,
                                k16)
    if sel is None:
        if ckpt:
            from torch.utils.checkpoint import checkpoint
            Z = checkpoint(chan_scan, *sargs, use_reentrant=False)
        else:
            with rf("heads.scan"):
                Z = chan_scan(*sargs)
    # ---- 6. outputs + merge ----
    with rf("heads.outputs"):
        if sel is not None:
            vsel, zz = sel
            if fz and _dmf.usable(zz, blk.w_out, cfg.out_kc, cfg.K_attn):
                # one launch each way (kernels/decode_mix: the compiled
                # stage's outputs bit for bit; SEAM_DECODE_MIX_REF=1)
                o_ids, o_val = _dmf.decode_mix_fused(
                    zz, vsel, cand_v, blk.w_out, m_c, cfg.out_kc,
                    cfg.K_attn, m_h, k16, vmap)
            else:
                o_ids, o_val = _c(decode_mix)(zz, vsel, cand_v, blk.w_out,
                                              m_c, cfg.out_kc, cfg.K_attn,
                                              m_h, k16, vmap)
        else:
            if cfg.out_sel == "abs_sum":
                # select on the single-channel read's magnitude |sum_g' z|
                tot = Z.detach().sum(2, dtype=torch.float32).abs()
                if k16:
                    tot = tot.to(torch.bfloat16)
            else:
                tot = abs_sum_channels(Z, k16)
            o_ids, o_val = _c(head_outputs)(Z, cand_v, blk.w_out, m_c,
                                            cfg.out_kv, cfg.out_kc,
                                            cfg.K_attn, m_h, tot, k16, vmap)
    if diag:
        with torch.no_grad():
            if sel is not None:
                d_vsel, d_zz = sel
            else:
                d_tot = (Z.detach().sum(2, dtype=torch.float32).abs()
                         if cfg.out_sel == "abs_sum"
                         else abs_sum_channels(Z, False))
                d_vsel = _top_idx(d_tot, min(cfg.out_kv, Nv))
                d_zz = Z.detach().gather(-1, d_vsel.unsqueeze(2).expand(
                    -1, -1, G, -1))
            xh0 = rms_normalize(idx, val, gain, cfg.norm_eps)
            blk.__dict__["_vmap_stats"] = vmap_readout(
                idx[..., :Kc], xh0[..., :Kc], blk.w_pos, d_zz, d_vsel,
                cand_v, blk.w_out, cfg, vmap)
    if (cfg.out_norm == "rms" and not cfg.attn_reserve
            and _so.merge_usable(idx1, val1, o_ids, o_val, Kc)):
        with rf("heads.merge_out"):
            idx2, val2, live = _so.merge_stream(idx1, val1, o_ids, o_val,
                                                blk.gamma_attn, Kc)
            # share of the attention slots held by this layer's retrieved
            # (content) features (logged as gate_fill under attn_heads)
            stats = live.float().mean() / (idx2.shape[-1] - Kc)
        return idx2, val2, stats
    a_idx, a_val = idx1[..., Kc:], val1[..., Kc:]
    with rf("heads.merge_out"):
        o_s = blk.gamma_attn.to(o_val.dtype) * scale_out(o_val, cfg.out_norm)
        force = None
        if cfg.attn_reserve:
            # the strongest attn_reserve retrieved outputs always enter the
            # stream (a floor, like q_floor for queries): a retrieved feature
            # that never enters gets no gradient
            r = min(cfg.attn_reserve, o_val.shape[-1])
            ab = o_val.detach().abs().float()
            thr = ab.topk(r, -1).values[..., -1:]
            force = (ab >= thr) & (ab > 0)
        a2_idx, a2_val = _c(merge_channel)(a_idx, a_val, o_ids, o_s, force)
    idx2 = torch.cat([idx[..., :Kc], a2_idx], -1).contiguous()
    val2 = torch.cat([val[..., :Kc], a2_val.to(val.dtype)], -1).contiguous()
    with torch.no_grad():
        # share of the attention slots held by this layer's retrieved
        # (content) features (logged as gate_fill under attn_heads)
        pos = torch.searchsorted(a2_idx.contiguous(),
                                 o_ids.to(a2_idx.dtype).contiguous())
        hit = a2_idx.gather(-1, pos.clamp(max=a2_idx.shape[-1] - 1)) \
            == o_ids.to(a2_idx.dtype)
        live = (o_val != 0) & hit
        stats = live.float().sum(-1).mean() / a2_idx.shape[-1]
    return idx2, val2, stats


if _abs_sum_ch is not None:
    @triton.jit
    def _ev_chan(idx_ptr, val_ptr, ch_ptr, adj_ptr, oi_ptr, ddg_ptr, ev_ptr,
                 ev2_ptr, K: tl.constexpr, D: tl.constexpr, KO: tl.constexpr,
                 G: tl.constexpr, ROW: tl.constexpr):
        """One token's W_Q evidence over all input channels at once: the
        gate evidence kernel (kernels/nominate._bwd_gate, gain 1,
        eps 0) run per channel g on the pool masked to channel g with
        target gradients ddg[..., g], folded into one pass. Each lane
        takes its own channel's unit-RMS factor (the masked row's sum of
        squares, the same elements summed in the same order) and its own
        channel's ddg column; a lane outside channel g contributed exactly
        zero to that channel's call. ROW: one unit-RMS factor for the whole
        row instead (_wq_evidence row_norm).

        NEGATIVE (a step-23 real-text
        capture): masking the atomics to the found slots (the others add
        +-0, which changes no value) is no faster: 0.39 / 0.33 / 0.25 ms
        per call at layers 23 / 12 / 0 against 0.39 / 0.30 / 0.13
        unmasked. The atomics ARE the cost (0.06 with them cut), but only
        ~137 of the 2,048 slots per token
        are found (57 at layer 0): compacting the found contributions
        into a per-token scratch (cumsum) and adding them densely gave
        0.20 / 0.20 / 0.17, so contention on popular rows, not the atomic
        count, sets it. A sort-based segmented sum is the remaining idea
        (it would also make ev deterministic)."""
        n = tl.program_id(0).to(tl.int64)
        kk = tl.arange(0, K)
        v = tl.load(val_ptr + n * K + kk).to(tl.float32)
        ch = tl.load(ch_ptr + n * K + kk)
        if ROW:
            ssq = tl.zeros([K], dtype=tl.float32) + tl.sum(v * v)
        else:
            same = ch[:, None] == ch[None, :]
            ssq = tl.sum(tl.where(same, (v * v)[None, :], 0.0), 1)
        r = 1.0 / tl.sqrt(tl.maximum(ssq / K, 1e-30))
        xi = v * r
        i = tl.load(idx_ptr + n * K + kk).to(tl.int64)
        ss = tl.arange(0, D)
        off = i[:, None] * D + ss[None, :]
        c = tl.load(adj_ptr + off)
        lo = tl.zeros([K, D], dtype=tl.int32)
        width = KO
        while width > 1:
            half = width // 2
            mid = lo + half
            pv = tl.load(oi_ptr + n * KO + mid.to(tl.int64))
            lo = tl.where(pv <= c, mid, lo)
            width = width - half
        found = tl.load(oi_ptr + n * KO + lo.to(tl.int64)) == c
        dg = tl.where(found, tl.load(ddg_ptr + (n * KO + lo.to(tl.int64)) * G
                                     + ch[:, None].to(tl.int64)), 0.0)
        contrib = dg * (xi[:, None] + tl.zeros([K, D], dtype=tl.float32))
        tl.atomic_add(ev_ptr + off, contrib)
        tl.atomic_add(ev2_ptr + off, contrib * contrib)
else:                                                   # pragma: no cover
    _ev_chan = None


_evg_ext = None
_evg_err: Exception | None = None


def _evg_load():
    """cuda/ev_group.cu (the evidence with tokens grouped per block)."""
    global _evg_ext, _evg_err
    if _evg_ext is not None or _evg_err is not None:
        return _evg_ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "kernels", "cuda")
        bdir = os.path.join(d, ".torch_ext_build")
        os.makedirs(bdir, exist_ok=True)
        _evg_ext = load(name="seam_ev_group",
                        sources=[os.path.join(d, "ev_group.cu")],
                        extra_cuda_cflags=["-O3"], verbose=False,
                        build_directory=bdir)
    except Exception as e:  # missing nvcc, arch mismatch, ...
        _evg_err = e
    return _evg_ext


def _ev_group_call(rows, c, gin, tr, uid, acc, ev, ev2, row_norm=False):
    """_ev_chan's evidence with 8 consecutive tokens per block, their
    contributions combined per evidence address in shared memory first
    (cuda/ev_group.cu): the evidence of popular (row, slot) addresses no
    longer serializes on global atomics (one address took 58,783 adds per
    call at layer 23 of the step-23 capture). ms per call there, layers 23 /
    12 / 0: _ev_chan 0.31 / 0.30 / 0.13 -> 0.18 / 0.19 / 0.17 (tokens per
    block 4: 0.17 / 0.18 / 0.16, 16: 0.19 / 0.20 / 0.18, 32: 0.39 / 0.40 /
    0.34). The sums run in another order: against an fp64 sum the
    increments' largest error relative to the largest increment is 0.8-2.5e-4
    here and 1e-4 - 4.5e-3 for _ev_chan's sequential atomics (the long
    chains of adds on the hot addresses). SEAM_EV_CHAN_TRITON=1: _ev_chan.
    """
    _evg_load().ev_group(rows.contiguous(), c.float().contiguous(),
                         gin.to(torch.int32).contiguous(), tr,
                         uid.contiguous(), acc.float().contiguous(), ev, ev2,
                         bool(row_norm), 8)


def _ev_group_usable(rows, uid, ev, ev2) -> bool:
    return (rows.is_cuda and not os.environ.get("SEAM_EV_CHAN_TRITON")
            and rows.shape[1] <= 64 and uid.shape[1] <= 128
            and ev.dtype == torch.float32 and ev2.dtype == torch.float32
            and ev.is_contiguous() and ev2.is_contiguous()
            and _evg_load() is not None)


def _ev_chan_call(rows, c, gin, tr, uid, acc, ev, ev2, row_norm=False):
    """W_Q evidence of every channel in one launch (_ev_chan). The
    per-channel loop of gate_evidence calls it replaces cost 9 passes over
    every pool entry at 8 heads (~2 ms per layer at B = 16)."""
    N, K = rows.shape
    KO, G = acc.shape[1], acc.shape[2]
    _ev_chan[(N,)](rows.contiguous(), c.float().contiguous(),
                   gin.to(torch.int32).contiguous(), tr, uid.contiguous(),
                   acc.float().contiguous(), ev, ev2,
                   K=K, D=tr.shape[1], KO=KO, G=G, ROW=bool(row_norm),
                   num_warps=4)


def _ev_rows_ref(rows, c, gin, tr, uid, acc, ev, ev2):
    """Torch reference of _ev_chan with ROW (CPU / non-power-of-two
    shapes): every lane at the whole row's unit-RMS factor, its own
    channel's ddg column, accumulated onto the tracked slots of its row."""
    N, K = rows.shape
    KO, G = acc.shape[1], acc.shape[2]
    D = tr.shape[1]
    r = (c.pow(2).sum(1, keepdim=True) / K).clamp_min(1e-30).rsqrt()
    x = c * r                                                   # [N, K]
    tgt = tr[rows.long()]                                       # [N, K, D]
    pos = torch.searchsorted(uid.long().contiguous(),
                             tgt.long().reshape(N, -1)).reshape(N, K, D)
    pos = pos.clamp(max=KO - 1)
    found = uid.long().gather(1, pos.reshape(N, -1)).reshape(N, K, D) \
        == tgt.long()
    dsel = acc.gather(1, pos.reshape(N, -1, 1).expand(-1, -1, G)) \
        .reshape(N, K, D, G)
    dg = dsel.gather(3, gin.long()[:, :, None, None].expand(-1, -1, D, 1))
    contrib = torch.where(found, dg.squeeze(-1), torch.zeros(())) \
        * x[:, :, None]
    off = (rows.long()[:, :, None] * D
           + torch.arange(D, device=rows.device)).reshape(-1)
    ev.view(-1).index_add_(0, off, contrib.reshape(-1).to(ev.dtype))
    ev2.view(-1).index_add_(0, off, (contrib * contrib).reshape(-1)
                            .to(ev2.dtype))


if _abs_sum_ch is not None:
    @triton.jit
    def _seg_add(f1, v1, f2, v2):
        """Segmented-sum combine: a run start (f2) restarts the sum."""
        return f1 | f2, tl.where(f2 != 0, v2, v1 + v2)

    @triton.jit
    def _wq_prep_kernel(pid_ptr, pc_ptr, qid_ptr, dq_ptr, a_ptr, rows_ptr,
                        gin_ptr, c_ptr, acc_ptr, uid_ptr, mc, mh,
                        P: tl.constexpr, Q: tl.constexpr, G: tl.constexpr,
                        GP: tl.constexpr):
        """_wq_ev_prep for one token (see _wq_ev_prep_call)."""
        n = tl.program_id(0).to(tl.int64)
        pp = tl.arange(0, P)
        pid = tl.load(pid_ptr + n * P + pp).to(tl.int64)
        rest = tl.maximum(pid - mc, 0)
        tl.store(rows_ptr + n * P + pp,
                 tl.where(pid < mc, pid, rest % mh).to(tl.int32))
        tl.store(gin_ptr + n * P + pp,
                 tl.where(pid < mc, 0, rest // mh + 1).to(tl.int32))
        tl.store(c_ptr + n * P + pp,
                 tl.load(pc_ptr + n * P + pp).to(tl.float32))
        qq = tl.arange(0, Q)
        qi = tl.load(qid_ptr + n * Q + qq).to(tl.int64)
        j = tl.where(qi < mc, qi, tl.maximum(qi - mc, 0) % mh).to(tl.int32)
        # (target, entry) pairs sorted: runs of equal targets, each run's
        # entries ascending
        sk = tl.sort(j * Q + qq)
        sj = sk // Q
        sq = sk % Q
        prev = tl.gather(sj, tl.maximum(qq - 1, 0), 0)
        nxt = tl.gather(sj, tl.minimum(qq + 1, Q - 1), 0)
        first = (qq == 0) | (sj != prev)
        last = (qq == Q - 1) | (sj != nxt)
        run = tl.cumsum(first.to(tl.int32), 0) - 1
        nd = tl.sum(first.to(tl.int32), 0)
        # the sorted entries' factors dq * A[g_q, g], summed per run by a
        # segmented scan (a fixed tree: deterministic)
        qs = tl.load(qid_ptr + n * Q + sq).to(tl.int64)
        gs = tl.where(qs < mc, 0, tl.maximum(qs - mc, 0) // mh + 1) \
            .to(tl.int32)
        ds = tl.load(dq_ptr + n * Q + sq).to(tl.float32)
        gg = tl.arange(0, GP)
        gm = gg[None, :] < G
        dd = ds[:, None] * tl.load(a_ptr + gs[:, None] * G + gg[None, :],
                                   mask=gm, other=0.0)
        fl = first.to(tl.int32)[:, None] + tl.zeros([Q, GP], dtype=tl.int32)
        _, seg = tl.associative_scan((fl, dd), 0, _seg_add)
        # a run's total sits at its last entry; output slot = its run
        tl.store(acc_ptr + (n * Q + run[:, None]) * G + gg[None, :], seg,
                 mask=last[:, None] & gm)
        tl.store(uid_ptr + n * Q + run, sj, mask=first)
        pad = qq >= nd
        tl.store(uid_ptr + n * Q + qq, tl.zeros([Q], dtype=tl.int32) + mc,
                 mask=pad)
        tl.store(acc_ptr + (n * Q + qq[:, None]) * G + gg[None, :],
                 tl.zeros([Q, GP], dtype=tl.float32), mask=pad[:, None] & gm)
else:                                                   # pragma: no cover
    _wq_prep_kernel = None


def _wq_ev_prep_call(dq, pool_id, pool_c, q_ids, A, m_c: int, m_h: int):
    """_wq_ev_prep in one launch, one program per token (the compiled
    torch stage was ~9 launches, 1.29 ms per micro-batch at 24 layers).
    Ids, rows, channels, coefficients and the deduplicated targets are
    the torch chain's exactly; a target's summed factors are its entries'
    dq * A in a fixed tree order. The torch chain summed them with
    scatter_add_ (float atomics), so its sums were never reproducible to
    the bit and there is no bitwise reference: equal at fp32 rounding,
    and now deterministic (each run summed by the scan's fixed tree).
    SEAM_WQ_PREP_REF=1: the torch chain.

    GPU time per call on a step-23 capture (8,192 tokens, pool 32, 64
    targets, 9 channels; torch.profiler): 0.022 ms at 1 warp (2: 0.027,
    4: 0.038); the compiled chain took 0.054 in training (1.29 ms per
    24-layer micro-batch; eager: 0.220). The targets are deduplicated by
    a sort of (target, entry) pairs and summed by a segmented scan.
    NEGATIVES: deduplicating with [Q, Q] comparison matrices (0.02) and
    summing by a 0/1 matrix product (tl.dot, input_precision ieee) took
    0.137 at 2 warps, by a masked [Q, Q] reduction per channel 0.20."""
    G = A.shape[0]
    P = pool_id.shape[-1]
    Q = q_ids.shape[-1]
    N = pool_id.numel() // P
    dev = pool_id.device
    rows = torch.empty(N, P, dtype=torch.int32, device=dev)
    gin = torch.empty(N, P, dtype=torch.int32, device=dev)
    c = torch.empty(N, P, dtype=torch.float32, device=dev)
    acc = torch.empty(N, Q, G, dtype=torch.float32, device=dev)
    uid = torch.empty(N, Q, dtype=torch.int32, device=dev)
    _wq_prep_kernel[(N,)](pool_id.contiguous(), pool_c.contiguous(),
                          q_ids.contiguous(), dq.contiguous(),
                          A.float().contiguous(), rows, gin, c, acc, uid,
                          int(m_c), int(m_h), P=P, Q=Q, G=G,
                          GP=max(16, triton.next_power_of_2(G)),
                          num_warps=1)
    return rows, gin, c, acc, uid


def _wq_prep_usable(pool_id, q_ids, A, m: int) -> bool:
    """m: the largest core id + 1 (max(m_c, m_h)); the kernel sorts
    id * Q + entry as int32."""
    P, Q = pool_id.shape[-1], q_ids.shape[-1]
    return (_wq_prep_kernel is not None and pool_id.is_cuda
            and not os.environ.get("SEAM_WQ_PREP_REF")
            and P & (P - 1) == 0 and Q & (Q - 1) == 0 and 16 <= Q <= 128
            and A.shape[0] <= 64 and m * Q < 2 ** 31)


def _wq_ev_prep(dq, pool_id, pool_c, q_ids, A, m_c: int, m_h: int):
    """_wq_evidence's inputs: the pool rows / channels / coefficients and,
    per token, the distinct query targets j (ascending, padded with m_c)
    with their summed per-input-channel factors sum_g' A[g', g] dL/dq."""
    G = A.shape[0]
    P = pool_id.shape[-1]
    Q = q_ids.shape[-1]
    pid = pool_id.reshape(-1, P).long()
    rows = core_of(pid, m_c, m_h).to(torch.int32).contiguous()
    gin = chan_of(pid, m_c, m_h)
    c = pool_c.reshape(-1, P).float()
    qi = q_ids.reshape(-1, Q).long()
    j = core_of(qi, m_c, m_h)
    gq = chan_of(qi, m_c, m_h)
    d = dq.reshape(-1, Q).float()
    dd = d.unsqueeze(-1) * A[gq]                             # [N, Q, G(g)]
    sj, order = j.sort(-1)
    sd = dd.gather(1, order.unsqueeze(-1).expand(-1, -1, G))
    first = torch.ones_like(sj, dtype=torch.bool)
    first[:, 1:] = sj[:, 1:] != sj[:, :-1]
    run = first.long().cumsum(-1) - 1
    acc = torch.zeros_like(sd).scatter_add_(
        1, run.unsqueeze(-1).expand(-1, -1, G), sd)
    uid = torch.full_like(sj, m_c).scatter(1, run, sj)
    return rows, gin, c, acc.contiguous(), uid.to(torch.int32).contiguous()


@torch.no_grad()
def _wq_evidence(dq, blk, pool_id, pool_c, q_ids, A, m_c, step, m_h=None,
                 row_norm=False):
    """W_Q rewiring evidence (seam/qk_rewire.py, side "wq"): for a pool
    entry (i, g) and a selected query target j, the edge i -> j's gradient
    is c_(i,g) * sum_g' A[g', g] dL/dq(j, g'). Accumulated onto row i's
    tracked slots by the gate's evidence kernel, once per input channel g
    (the factor A[., g] depends on it; on CUDA all channels in one pass,
    _ev_chan), and fed to the row's reservoir. The input coefficient
    enters at unit RMS: over its own channel's entries of the pool row
    (row_norm False), so an entry alone in its channel enters as
    +-sqrt(pool) whatever its size, or over the whole pool row (row_norm
    True: proportional to the true edge gradient, the recipe's scale)."""
    from seam.kernels.nominate import gate_evidence, nominate
    G = A.shape[0]
    P = pool_id.shape[-1]
    m_h = m_c if m_h is None else m_h
    # the inputs' preparation: one kernel per token (_wq_ev_prep_call); the
    # compiled torch stage is the reference (as ~20 eager ops it cost twice
    # the evidence kernel)
    if _wq_prep_usable(pool_id, q_ids, A, max(m_c, m_h)):
        rows, gin, c, acc, uid = _wq_ev_prep_call(dq, pool_id, pool_c, q_ids,
                                                  A, m_c, m_h)
    else:
        rows, gin, c, acc, uid = _c(_wq_ev_prep)(dq, pool_id, pool_c, q_ids,
                                                 A, m_c, m_h)
    ones = blk._qk_ones
    tr, ev, ev2, res = blk.qk_adj_track_q, blk.qk_ev_q, blk.qk_ev2_q, \
        blk.qk_res_q
    pow2 = all(x & (x - 1) == 0 for x in (P, uid.shape[1], tr.shape[1]))
    if pow2 and c.is_cuda and _ev_group_usable(rows, uid, ev, ev2):
        _ev_group_call(rows, c, gin, tr, uid, acc, ev, ev2, row_norm)
    elif _ev_chan is not None and c.is_cuda and pow2:
        _ev_chan_call(rows, c, gin, tr, uid, acc, ev, ev2, row_norm)
    elif row_norm:
        _ev_rows_ref(rows, c, gin, tr, uid, acc, ev, ev2)
    else:
        for g in range(G):
            cg = c * (gin == g)
            ddg = acc[..., g].contiguous()
            gate_evidence(rows, cg.contiguous(), ones, tr, uid, ddg, ev, ev2)
    from seam import rw_race
    if rw_race._MICRO % 4 == 0:
        # nomination (a sample of candidates, not a gradient): one call
        # with the channel-mean target factor, on 2 of 8 micro-batches
        nominate(rows, c.contiguous(), ones, uid,
                 acc.mean(-1).contiguous(), res,
                 seed=step * 64 + rw_race._MICRO)


# --------------------------------------------------------------------------
# initializers
# --------------------------------------------------------------------------

def derangement(n: int, g: torch.Generator) -> torch.Tensor:
    while True:
        p = torch.randperm(n, generator=g)
        if n == 1 or not (p == torch.arange(n)).any():
            return p


def init_head_params(cfg, seed: int):
    """(A [G, G], W_out [n_h, G], W_pos [n_h, S]) per docs/ARCHITECTURE.md
    section 4.6. A = I + alpha (1 - I). W_out: key channel h+1 feeds head
    pi(h) != h, the core channel a random head; beta elsewhere. W_pos:
    heads 0..2 on offsets 1..3, the rest decaying kernels of different
    lengths, all with a small tail on every offset."""
    n_h, S = cfg.attn_heads, cfg.pos_window
    G = n_h + 1
    g = torch.Generator().manual_seed(seed)
    A = torch.full((G, G), float(cfg.head_alpha))
    A.fill_diagonal_(1.0)
    A[:, 1:] *= float(cfg.head_attn_in)
    if cfg.head_attn_off >= 0:
        # cross-channel entries of attention-input columns: the positional
        # channels are time shifts of each other, so (x, h_2) -> (x, h_1)
        # queries match the previous position at every token
        off = ~torch.eye(G, dtype=torch.bool)
        off[:, 0] = False
        A[off] = float(cfg.head_alpha) * float(cfg.head_attn_off)
    W = torch.full((n_h, G), float(cfg.head_beta))
    pi = derangement(n_h, g)
    for h in range(n_h):
        W[pi[h], h + 1] = 1.0
    W[int(torch.randint(0, n_h, (1,), generator=g)), 0] = 1.0
    P = torch.full((n_h, S), 0.05)
    s = torch.arange(S, dtype=torch.float32)
    for h in range(n_h):
        if h < 3 and h < S:
            P[h, h] = 1.0
        else:
            tau = 2.0 ** (1 + (h - 3) % 5)
            P[h] = torch.maximum(P[h], 0.25 * torch.exp(-s / tau))
    return A, W, P


def tok_of_core(supports: torch.Tensor, m_core: int) -> torch.Tensor:
    """[m_core] vocab id whose own embedding event is core id i (slot 0 of
    its support row), -1 elsewhere."""
    t = torch.full((m_core,), -1, dtype=torch.int64)
    own = supports[:, 0].long()
    t[own] = torch.arange(supports.shape[0])
    return t


def init_head_gate(cfg, g, layer, gadj0):
    """MLP gate wiring over the two-channel dictionary: every row (core or
    attention) targets CORE ids only (the MLP writes core). Row (i, h)
    gets its own power-law draw with slot 0 = core i, a plain small edge
    (the core rows' slot 0 is the identity at weight 1)."""
    import dataclasses
    from seam import init
    ccfg = dataclasses.replace(cfg, attn_heads=0, m=cfg.m_core)
    adj = torch.cat([init.init_adj(ccfg, g, layer=layer, seed_salt=0x3C1 * c)
                     [:cfg.m_head if c else cfg.m_core]
                     for c in range(cfg.attn_heads + 1)], 0)
    gadj = gadj0.clone()
    mc = cfg.m_core
    vm = vmap_of_cfg(cfg)
    if vm is not None:
        # under a value map slot s of head h carries sigma_h's preimages:
        # the row's identity edge goes to one of them (vmap_rep), swapped
        # with any other slot of the row already holding it (a row's
        # targets stay distinct). "drop": the slot itself, as without.
        mh = cfg.m_head
        rep_ = vmap_rep(vm, mh).to(adj.dtype)                 # [n_h, mh]
        for h in range(cfg.attn_heads):
            rows = adj[mc + h * mh: mc + (h + 1) * mh]
            old0 = rows[:, 0].clone()
            r = rep_[h]
            hit = rows[:, 1:] == r[:, None]
            rows[:, 1:] = torch.where(hit, old0[:, None], rows[:, 1:])
            rows[:, 0] = r
    gadj[mc:, 0] = torch.randn(gadj.shape[0] - mc, generator=g) \
        * cfg.gate_init_std
    if "gate" in cfg.pos_sel_sites and cfg.gate_init_pos:
        gadj[mc:, 0] = gadj[mc:, 0].abs()     # init.init_gate
    return adj.contiguous(), gadj
