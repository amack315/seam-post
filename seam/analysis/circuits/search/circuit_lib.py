"""Circuit search in trained SEAM checkpoints (analysis only; adapts the
node-mask method of "Weight-sparse transformers have interpretable
circuits", arXiv 2511.13653).

NODES (each with a mask in [0, 1]; a pruned node is MEAN-ABLATED at every
position, its mean taken over the pretraining distribution):

  C[l]  core stream features entering layer l (l = 0..L-1) and the readout
        (l = L): id i at a position where it is present (value != 0). C[0]
        is the embedding (the token's own feature and its categories);
        C[l >= 1] is what MLP l-1 wrote (with what it kept). Applied at the
        INPUT of the attention of layer l, so attention l, MLP l and every
        later layer see the ablated value.
  A[l]  attention features (core id, head) in the stream after attention l
        (what attention l wrote or carried): applied at attention l's
        output, so MLP l and later see the ablated value; the readout reads
        A[L-1].
  N[l]  MLP neurons of layer l (sm_nh_eff of them): the activation h_n
        after the gelu and the neuron cap, BEFORE the read table / the
        push table, so an ablated neuron's reads or pushes change.

  Ablation of a stream node: value -> m * value + (1 - m) * mu(l, id), only
  where the id is present (a feature absent at a position stays absent:
  the stream holds at most 128 features, so the mean cannot be inserted
  everywhere). mu = the mean value over calibration positions with absent
  counted as 0, so a rare feature ablates to ~0 (= removed). Neuron:
  h -> m * h + (1 - m) * mean(h) at every position.

  Candidates: stream nodes = the (layer, id) present at some prompt
  position of the task in the unmodified model; other ids that appear only
  under ablation are mean-ablated (they are outside the circuit). Neurons:
  all.

PUSH MLP (cfg.mlp_out == "push", seam/push_mlp.py). z_j = sum of push_w[n,
s] h_n over push_b[n, s] = j, computed for every id as a sparse [m_write,
nh] x [nh, N] product of the (mean-ablated) h; static beta 0: the gate's
selection, y = res + p (gamma_p + gamma_mlp z); learned beta: the oracle's
exact selection (key p + beta z_push over the gate's candidates, beta z
over pushed-only ids; reference/gated_sparse_mlp.py), y gains beta z.
The fused site's beta selection is an approximation of that rule
(push_mlp.py "select_general"): the recomputation follows the ORACLE, and
the share of rows whose selected ids equal the fused site's is reported
(sanity_site_match).

LINEAR WORKSPACE (cfg.ws_rank; seam/workspace.py): z_j += <R_j, q>, q =
A_l c, c a dense code of the whole site input stream. Treatments
(Circ.ws_mode): "a" the workspace reads the (masked) stream, so a pruned
stream node is mean-ablated as a workspace input too (the 128-dim q is not
a node of its own); "b" <R_j, q> replaced everywhere by its calibration
mean per (layer, output id j) over the calibration positions where j was
selected (dense computation removed; the full model under "b" is a
different model, reported); "c" q taken from the UNMASKED forward of the
same batch (the workspace's computation is outside the circuit, given for
free); "e" (stage 2, after a node circuit is fixed) the workspace as the
implied dense edge table M_l = R A_l E^T between features: the term for
output o is R_o A_l c(x_base) + sum_k m[o, k] (x_k - x_k^mean) s_k
M_l[o, core(k)] over the KEPT inputs k (kept C[l] and A[l] ids at the MLP
site) and kept outputs o (kept C[l+1] ids), where x^mean is x_hat with the
input's calibration mean value (same row rms) and x_base = x^mean on kept
inputs, x_hat elsewhere. All m = 1 reproduces "a" exactly (linear in
x_hat); a pruned edge carries the input's mean along that edge only, the
node rule applied per edge. M is never formed: P_l = A_l E^T [r, m_core]
and a [Kout, r] x [r, K] product per position.

ABLATION MODES (Circ.ablate). What happens to a pruned stream node (C[l]
or A[l]; neurons are dense per position and keep the mean ablation above
in every mode). The circuit search uses "zero" with frozen normalisation
(frozen_norm.py); "present" and "const" are the alternatives the checks
(circuit_ablate_check.py, check_frozen_norm.py) compare it with:

  "present" (the default, above): mean where present, absent stays absent.
  The pruned feature's PRESENCE pattern still reaches every reader (a
  feature that marks string positions still marks them, at its mean
  value), which a dense model's mean ablation (one constant at every
  position, Gao et al. 2025) does not allow.

  "zero": the pruned feature is REMOVED (value 0 where it was present: a
  zero is an absent feature everywhere in the model; its id keeps its slot
  as an absent entry). Nothing replaces it.

  "const": removed as in "zero", and its mean c = mu (calibration mean,
  absent counted as 0) is PRESENT AT EVERY POSITION as a VIRTUAL entry
  (id, c) next to the stream: outside the K slots (it displaces nothing),
  seen by every reader of the node, written nowhere. Every position sees
  the same entry whether or not the feature was there. The readers:
    C[l]: attention l and MLP l (the core slots pass through attention);
    A[l]: MLP l, attention l+1's first normalisation and its positional
          merge (as an incumbent: the carry), the readout if l = L-1;
    C[L]: the readout.
  How each reader takes the virtual set V (exact = what the model computes
  on the stream plus V's entries as extra entries, with the definition of
  the normalisation below; "approx" = a stated deviation):
    RMS normalisations (attention twice, MLP, readout): mean square =
      (sum_k v_k^2 + sum_{F in V} c_F^2) / K, K = the stream's slot count
      (V's entries occupy no slot); x_hat_F = c_F r_t gain[F], so a
      virtual entry varies with the position only through the row's
      normalisation r_t (as a dense model's constant channel goes through
      LayerNorm). DEFINITION.
    MLP gate (dense over the candidate ids, _mlp_const): each F in V votes
      r_t c_F gain[F] gadj[F, s] for adj[F, s]; those targets are
      candidates at EVERY position (with the constant vote, plus the row's
      own votes); the residual of a candidate F in V is c_F (the residual
      reads the raw value, matched by id). Selection: the model's key and
      tie rule (score desc, id asc), learned-beta form included. EXACT
      (fp32 summation order differs from the sparse segment sums).
    MLP drive: u_n += r_t sum_F c_F gain[F] g1[F, s] over a1s[F, s] = n;
      a neuron V drives counts as driven for the neuron cap. EXACT.
    Workspace code: c += r_t code(V) (linear); under ws_mode "e" V is part
      of the base (constant inputs have no edges). EXACT.
    Readout: z += r_t K^-1/2 sum_F c_F gain[F] table[F]; the copy readout
      adds r_t beta_h |c_F gain[F]| to the token of each attention entry
      in V that is a token's own event. EXACT.
    Attention (head_attention_virtual): the attention reads the stream
      only through selections (positional window inputs = top pos_k core
      entries by |x_hat|; the pool = top core and top attention entries
      by |x_hat|; the merges = top K_attn by value) and the normalisation;
      keys, values, decay and queries are formed from the pool. V's core
      entries take part in the window and pool selections (with x_hat_F
      above); since every virtual x_hat shares the factor r_t > 0, the
      order among them is the same at every position, so only V's top
      max(pos_k, pool core width) by |c gain| can ever be selected and
      the selection over (row + truncated V) is EXACT up to ties between
      equal |x_hat| (the real stream has no rule for those: it has no
      such entries). V's attention entries (pruned A[l-1]) are incumbents
      of the positional merge: a proposal to the same id sums with c, the
      others compete with c; top K_attn by the merge key over (row + V's
      top K_attn + pos_out + proposals), V's other entries folded into
      the proposals they meet: EXACT up to ties. After that merge a
      virtual A[l-1] entry either holds a slot (it is then an A[l] entry,
      under A[l]'s mask) or is gone, as a carried incumbent is; the pool's
      attention part and later readers see only real entries. A selection
      may thus put a pruned feature's constant into a slot at some
      positions and not others (where it wins against the row's own
      entries): that is the model's own computation on "the stream plus
      a constant entry", not a leak of where the feature was.
    The same holds for the MLP's residual: a pruned C[l] feature selected
    by the gate (by its constant vote) re-enters C[l + 1] with value c_F +
    its write, where it wins; C[l + 1]'s mask then applies.
  Candidates only: non-candidate ids (never present on the task's prompts
  in the unmodified model) add no constant (their mean over the task's
  positions is 0); if one appears under ablation it is removed (mask 0).
  Masks: stream value m v, virtual value (1 - m) mu (STE: m in {0, 1}
  forward), so a kept node's gradient also sees its constant path in the
  MLP and the readout (the attention's selections drop V entries with c =
  0: no gradient there for kept nodes). All masks 1: V is empty and the
  original code paths run (the unmodified model, bitwise as "present").

MASKS: m = H(tau) forward, d sigmoid(tau) backward (straight-through).
The MLP site is recomputed in torch with autograd (checked equal to the
fused site: sanity_site_match), the attention runs on the fused kernels
(their backward gives the stream gradients the training uses).

Task loss: binary cross-entropy over the two answer tokens = softplus(-(d)),
d = logit(right) - logit(wrong) at the last prompt position.

SPEED (the default fast path; SEAM_CIRC_REF=1 runs the reference path it
is checked against). Under frozen normalisation each batch's tape is
recorded once and cached, per batch and per prompt (logit_diff: after the
first full-train pass a step's new batch is assembled from its prompts'
tapes, nothing is recorded); the group step of circuit_run.py /
edge_stage.py runs its chunks' forwards once with the gradient instead of
a no-gradient pass plus a gradient pass; the MLP recomputation works on
row chunks of SEAM_CIRC_ROWS (8192) rows, forms the drive, the push term
and the workspace terms (R_o . q, R_o . P_k) with circ_kernels.py's
Triton kernels (no [N, K * sm_delta], [N, m_write] or [N, Kout, ws_rank]
intermediates), looks the stream masks up with index_select, and skips
the fused site's forward in the gradient passes (only its output shapes
are used there); the edge stage's workspace-edge masks are read with
index_select too, its drive masks are compact tables (RowMap). On one
H200 (the code model, a 79-prompt batch per step in chunks of 32) this
makes a node-search step ~7x faster (4.4 s -> 0.58 s) with the same
logged trajectories. Logit differences match the reference within its
own run-to-run spread; mask gradients within the fast path's own spread
(assembled per-prompt tapes differ from a batch's own recording by
rounding, which flips near-ties in the selections; SEAM_CIRC_PTAPE=0
records per batch only); tests/test_circ_kernels.py checks the kernels
against fp64.
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", ".."))  # the tree root (seam/)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def token_set(path, n, T=1024, random_offsets=False, seed=0):
    """[n, T + 1] int64 calibration windows of a uint16 token file: the
    first n disjoint windows, or n windows at seeded random offsets."""
    import numpy as np
    d = np.memmap(path, dtype=np.uint16, mode="r")
    if random_offsets:
        rng = np.random.default_rng(seed)
        offs = np.sort(rng.integers(0, len(d) - T - 1, n))
    else:
        offs = np.arange(n) * (T + 1)
    return torch.from_numpy(np.stack([d[o:o + T + 1] for o in offs])
                            .astype(np.int64))


class RowMap:
    """A compact drive-edge mask for Circ.driveM[l]: rows of a [n + 1, D]
    mask table looked up by stream id (row n = all ones, for ids with no
    candidate edge). edge_stage.py builds them."""

    def __init__(self, rowmap, table):
        self.rowmap, self.table = rowmap, table

    def __getitem__(self, ii):
        return self.table[self.rowmap[ii]]


def ste(tau, temp=1.0):
    """H(tau) forward, d sigmoid(tau / temp) backward.

    The forward is h + (s - s.detach()), not h + s - s.detach(): left to
    right, (h + s) - s rounds in fp32 (a kept node's mask would read
    0.99999994, a removed one's ~1e-8), and under the "const" rule every
    nonzero entry takes part in SEAM's selections. s - s.detach() is
    exactly 0, so the mask is exactly 0 or 1."""
    s = torch.sigmoid(tau / temp)
    return (tau > 0).to(s.dtype) + (s - s.detach())


def rms_virtual(idx, val, gain, eps, S2):
    """(x_hat, r) of a stream row plus virtual entries whose squares sum to
    S2 (a 0-dim tensor): r = rsqrt((sum_k v_k^2 + S2) / K + eps), K the
    row's slot count, x_hat = v r gain[idx] in val's dtype (fp32 stats,
    the clamp of seam.sparse.rms_normalize_ref); r [..., 1] fp32."""
    v = val.float()
    K = v.shape[-1]
    ms = (v.pow(2).sum(-1, keepdim=True) + S2.float()) / K
    r = torch.rsqrt(ms.clamp_min(1e-24) + eps)
    g = gain.float().index_select(0, idx.reshape(-1).long()).view(idx.shape)
    return (v * r * g).to(val.dtype), r


def head_attention_virtual(blk, idx, val, table, cfg, V):
    """seam/heads.head_attention with the virtual constants V of
    Circ._attn_virtual (module docstring, "const"): the normalisations
    count V's squares; the positional window inputs and the pool's core
    part select over the row plus V's core entries; V's attention entries
    are incumbents of the positional merge. Stages 3-6 (values, decay,
    queries, ledgers, scan, outputs, output merge) are the model's own
    functions on the pool. Eager torch where the model runs a compiled
    stage (equal up to the order of equal keys, heads._c). No training
    hooks (W_Q evidence, meta taps, value-map readouts)."""
    import seam.heads as H
    from seam.kernels import stream_ops as _so
    Kc, m_c, m_h = cfg.K_core, cfg.m_core, cfg.m_head
    G = cfg.attn_heads + 1
    B, T, K = idx.shape
    Ka = K - Kc
    gain = blk.gain_attn
    vmap = getattr(blk, "head_vmap", None)
    fz = vmap is None or not os.environ.get("SEAM_VMAP_REF")
    k16 = bool(cfg.sel_bf16)
    eps = cfg.norm_eps
    H._ON_CUDA[0] = idx.is_cuda
    cid, cxg = V["core_ids"], V["core_xg"]
    nv = len(cid)

    def core_aug(i_, xh_, r_, n):
        ii = torch.cat([i_[..., :Kc].long(),
                        cid[:n].expand(B, T, -1)], -1)
        xx = torch.cat([xh_[..., :Kc],
                        (r_ * cxg[:n]).to(xh_.dtype)], -1)
        # a pruned feature's own (zero-valued, removed) slot never
        # competes with its virtual entry
        ok = torch.cat([~V["inV"][i_[..., :Kc].long()],
                        torch.ones(B, T, n, dtype=torch.bool,
                                   device=idx.device)], -1)
        return ii, xx, ok
    # ---- 1. positional ----
    xh, r = rms_virtual(idx, val, gain, eps, V["S2a"])
    kp = min(cfg.pos_k, Kc)
    full = V.get("notrunc", False)
    ci, cx, ok = core_aug(idx, xh, r, nv if full else min(nv, kp))
    key = torch.where(ok, cx.detach().abs().float(),
                      torch.full_like(cx, -1.0, dtype=torch.float32))
    sel = H._top_idx(key, kp)
    pid = ci.gather(-1, sel).int()
    pv = cx.gather(-1, sel)
    if (cfg.pos_dedupe and idx.is_cuda and fz
            and H._pf.usable(idx, blk.w_pos, cfg.pos_out, kp)):
        p_ids, p_val = H._pf.positional_fused(
            pid, pv, blk.w_pos, m_c, m_c if m_h is None else m_h,
            cfg.pos_out, k16, vmap)
    else:
        # positional() re-selects its top pos_k of what it is given:
        # exactly the kp window inputs above
        p_ids, p_val = H.positional(pid, pv, blk.w_pos, m_c, kp,
                                    cfg.pos_out, m_h, k16, cfg.pos_dedupe,
                                    vmap)
    # ---- positional merge (V's attention entries as incumbents) ----
    if len(V["attn_ids"]) or bool((V["fold"] != 0).any()):
        ps = blk.gamma_pos.to(p_val.dtype) * H.unit_rms(p_val)
        ps = ps.float() + V["fold"][p_ids.long()]
        na = len(V["attn_ids"])
        ids = torch.cat([idx[..., Kc:].long(),
                         V["attn_ids"].expand(B, T, na),
                         p_ids.long()], -1)
        vals = torch.cat([val[..., Kc:].float(),
                          V["attn_c"].float().expand(B, T, na), ps], -1)
        big = torch.iinfo(torch.int64).max
        uid, uv = H.dedupe_sum(ids, vals, big)
        a_i, a_v = H.topk_abs(uid, uv, Ka, valid=uid != big, clamp=True)
        idx1 = torch.cat([idx[..., :Kc], a_i.to(idx.dtype)], -1)
        val1 = torch.cat([val[..., :Kc], a_v.to(val.dtype)], -1)
    elif _so.merge_usable(idx, val, p_ids, p_val, Kc):
        idx1, val1, _ = _so.merge_stream(idx, val, p_ids, p_val,
                                         blk.gamma_pos, Kc)
    else:
        idx1, val1 = H.merge_stream_ref(idx, val, p_ids, p_val,
                                        blk.gamma_pos, Kc, compiled=False)
    # ---- 2. pool / keys: core part over the row + V's core entries ----
    xh1, r1 = rms_virtual(idx1, val1, gain, eps, V["S2b"])
    n_attn = cfg.key_attn
    n_core = cfg.pool - n_attn
    ci, cx, ok = core_aug(idx1, xh1, r1, nv if full else min(nv, n_core))
    kc_ = torch.where(ok, cx.detach().abs().float(),
                      torch.full_like(cx, -1.0, dtype=torch.float32))
    sc = H._top_idx(kc_, n_core)
    sa = H._top_idx(xh1[..., Kc:].detach().abs().float(), n_attn)
    c_ids, cc = ci.gather(-1, sc), cx.gather(-1, sc).float()
    a_ids = idx1[..., Kc:].long().gather(-1, sa)
    ca = xh1[..., Kc:].gather(-1, sa).float()
    if cfg.pool_split:
        cc = cc / (cc.pow(2).sum(-1, keepdim=True).clamp_min(H._TINY).sqrt()
                   * math.sqrt(2))
        ca = ca / (ca.pow(2).sum(-1, keepdim=True).clamp_min(H._TINY).sqrt()
                   * math.sqrt(2))
        pc = torch.cat([cc, ca], -1)
    else:
        pc = torch.cat([cc, ca], -1)
        pc = pc / pc.pow(2).sum(-1, keepdim=True).clamp_min(H._TINY).sqrt()
    pi = torch.cat([c_ids, a_ids], -1)
    pi, o = pi.sort(-1)                       # id-ascending, as head_pool
    pool_id = pi.to(idx.dtype).contiguous()
    pool_c = pc.gather(-1, o).to(xh1.dtype)
    # ---- 3-6: the model's own stages on the pool ----
    v_ids, v_c, rho_t = H.values_and_decay(blk, cfg, pool_id, pool_c, table,
                                           m_c)
    if (cfg.q_dedupe and pool_id.is_cuda and fz
            and H._qf.usable(pool_id, pool_id.shape[-1],
                             blk.wq_adj.shape[1], G, cfg.qk_k,
                             cfg.q_floor)):
        qo = H._qf.head_queries_fused(
            pool_id, pool_c, blk.wq_adj, blk.wq_g, blk.head_A, m_c,
            m_c if m_h is None else m_h, cfg.qk_k, cfg.q_floor, k16,
            out_dtype=val.dtype, vmap=vmap)
        q_ids, q_c, q_ch = qo[:3]
    else:
        qo = H.head_queries(pool_id, pool_c, blk.wq_adj, blk.wq_g,
                            blk.head_A, m_c, cfg.qk_k, cfg.q_floor, m_h,
                            k16, cfg.q_dedupe, vmap)
        q_ids, q_c, q_ch = qo[:3]
    P = pool_id.shape[-1]
    Nk = T * P
    Nv = cfg.n_cand_eff
    ksid, qsid, vsid, cand_v = H._replay.call(
        H._ledgers, (pool_id, q_ids.to(torch.int32), v_ids),
        (Nk, Nv, cfg.T, cfg.m))
    sargs = (qsid, q_c.to(val.dtype), q_ch, ksid, pool_c, vsid, v_c, Nk, Nv,
             cfg.qk_k, P, cfg.nu, rho_t, cfg.C_chunk, cfg.kv_cap,
             cfg.kv_grace_frac, G)
    sel = None
    if cfg.out_sel == "abs_sum":
        sel = H.chan_scan_sel(*sargs, cfg.out_kv)
    if sel is None:
        sel = H.chan_scan_out(*sargs, min(cfg.out_kv, Nv), cfg.out_sel, k16)
    if sel is not None:
        vsel, zz = sel
        if fz and H._dmf.usable(zz, blk.w_out, cfg.out_kc, cfg.K_attn):
            o_ids, o_val = H._dmf.decode_mix_fused(
                zz, vsel, cand_v, blk.w_out, m_c, cfg.out_kc, cfg.K_attn,
                m_h, k16, vmap)
        else:
            o_ids, o_val = H.decode_mix(zz, vsel, cand_v, blk.w_out, m_c,
                                        cfg.out_kc, cfg.K_attn, m_h, k16,
                                        vmap)
    else:
        Z = H.chan_scan(*sargs)
        if cfg.out_sel == "abs_sum":
            tot = Z.detach().sum(2, dtype=torch.float32).abs()
            if k16:
                tot = tot.to(torch.bfloat16)
        else:
            tot = H.abs_sum_channels(Z, k16)
        o_ids, o_val = H.head_outputs(Z, cand_v, blk.w_out, m_c, cfg.out_kv,
                                      cfg.out_kc, cfg.K_attn, m_h, tot, k16,
                                      vmap)
    if (cfg.out_norm == "rms" and not cfg.attn_reserve
            and _so.merge_usable(idx1, val1, o_ids, o_val, Kc)):
        idx2, val2, _ = _so.merge_stream(idx1, val1, o_ids, o_val,
                                         blk.gamma_attn, Kc)
        return idx2, val2, None
    a_idx, a_val = idx1[..., Kc:], val1[..., Kc:]
    o_s = blk.gamma_attn.to(o_val.dtype) * H.scale_out(o_val, cfg.out_norm)
    force = None
    if cfg.attn_reserve:
        rr = min(cfg.attn_reserve, o_val.shape[-1])
        ab = o_val.detach().abs().float()
        thr = ab.topk(rr, -1).values[..., -1:]
        force = (ab >= thr) & (ab > 0)
    a2_idx, a2_val = H.merge_channel(a_idx, a_val, o_ids, o_s, force)
    idx2 = torch.cat([idx[..., :Kc], a2_idx], -1).contiguous()
    val2 = torch.cat([val[..., :Kc], a2_val.to(val.dtype)], -1).contiguous()
    return idx2, val2, None


class Circ:
    """Hooks + masks. mode: plain (fused model untouched) | record
    (accumulate means on calibration text) | collect (mark candidate ids on
    task prompts) | qrec (fused model, record the workspace's q per layer:
    ws_mode "c") | mask (apply masks)."""

    def __init__(self, model, ws_mode="a", chunk=1024, ablate="present"):
        self.model = model
        if ablate not in ("present", "const", "zero"):
            raise ValueError(f"ablate={ablate!r}")
        self.ablate = ablate
        # frozen_norm.py: every normalisation at the full model's factor
        # (set by circuit_run.py --freeze-norm; meant for ablate "zero")
        self.freeze_norm = False
        # edge_stage.py: per layer a [m, sm_delta] mask over the drive table
        # (absent layer: every drive edge kept)
        self.driveM = {}
        self.gateM = {}     # per layer [m, D] gate-edge masks (edge_stage)
        # per layer [m_write, D] push-edge masks on _push_in's (n_in, w_in)
        # layout (edge_stage.py --kinds push; the fast push path only)
        self.pushM = {}
        self._V = None                # per-forward virtual constants
        cfg = self.cfg = model.cfg
        self.L, self.m, self.Kc = cfg.L, cfg.m, cfg.K_core
        self.nh = cfg.sm_nh_eff
        self.push = getattr(cfg, "mlp_out", "") == "push"
        self.beta_learn = bool(getattr(cfg, "push_beta_learn", False)) or (
            self.push and float(getattr(cfg, "push_beta_init", 0.0)) != 0.0)
        if self.push and getattr(cfg, "push_switch", False):
            raise NotImplementedError("switched push MLP")
        self.has_ws = bool(getattr(cfg, "ws_rank", 0))
        self.mw = int(cfg.m_write)
        self.ws_mode = ws_mode
        self.chunk = chunk
        self._pushW = {}
        dev = self.dev = next(model.parameters()).device
        L, m, nh = self.L, self.m, self.nh
        self.mode = "plain"
        self.Csum = torch.zeros(L + 1, m, dtype=torch.float64, device=dev)
        self.Asum = torch.zeros(L, m, dtype=torch.float64, device=dev)
        self.hsum = torch.zeros(L, nh, dtype=torch.float64, device=dev)
        self.nmass = torch.zeros(L, nh, dtype=torch.float64, device=dev)
        self.wsum = torch.zeros(L, self.mw, dtype=torch.float64, device=dev)
        self.wcnt = torch.zeros(L, self.mw, dtype=torch.float64, device=dev)
        self.muW = None
        self.qcache = [None] * L
        self.npos = 0
        self.Ccand = torch.zeros(L + 1, m, dtype=torch.bool, device=dev)
        self.Acand = torch.zeros(L, m, dtype=torch.bool, device=dev)
        self.valid = None             # [B, T] bool: real (unpadded) positions
        self.muC = self.muA = self.muN = None
        # masks: either tau (trained, STE) or fixed float masks
        self.tauC = self.tauA = self.tauN = None
        self.fixC = self.fixA = self.fixN = None
        self.match = [0, 0]
        # stage 2 (ws_mode "e"): per layer {"out_col", "in_col" [m] long
        # (-1: not kept), "m" [n_out, n_in] current edge mask, "act" bool
        # pairs seen with a nonzero edge term (filled when collect_e)}
        self.wsE = None
        self.collect_e = False
        self._P = {}
        self._site_out = {}   # per layer the fused site's (Kout, dtypes)
        self._install()

    # ----------------------------------------------------------- masks
    def masks(self):
        """(mC [L+1, m], mA [L, m], mN [L, nh]) for this forward."""
        if self.fixC is not None:
            return self.fixC, self.fixA, self.fixN
        tC, tA = ste(self.tauC), ste(self.tauA)
        mC = torch.where(self.Ccand, tC, torch.zeros_like(tC))
        mA = torch.where(self.Acand, tA, torch.zeros_like(tA))
        return mC, mA, ste(self.tauN)

    def count(self, cur):
        """Number of kept candidate nodes (STE)."""
        return cur[0].sum() + cur[1].sum() + cur[2].sum()

    def _abl(self, idx, val, mvec, mu):
        il = idx.long()
        if _circ_ref():
            mk = mvec[il].to(val.dtype)
        else:
            # index_select: its backward is an index_add into the mask
            # vector; advanced indexing's (a sorted index_put) was ~0.65
            # ms per hook, 6% of a step's GPU time)
            mk = mvec.index_select(0, il.reshape(-1)).view(il.shape).to(
                val.dtype)
        if self.ablate != "present":
            # removed (zero) / removed + virtual constant (const, _virtual)
            return mk * val
        mean = mu[il].to(val.dtype)
        nv = mk * val + (1 - mk) * mean
        return torch.where(val != 0, nv, val)

    def core_hook(self, li, idx, val):
        Kc = self.Kc
        if self.mode == "record":
            ci, cv = idx[..., :Kc].reshape(-1).long(), val[..., :Kc].reshape(-1)
            self.Csum[li].index_add_(0, ci, cv.double())
            if li == 0:
                self.npos += idx.shape[0] * idx.shape[1]
            return val
        if self.mode == "collect":
            ok = (val[..., :Kc] != 0) & self.valid[..., None]
            self.Ccand[li, idx[..., :Kc][ok].long()] = True
            return val
        if self.mode == "mask":
            mC = self._cur[0]
            if li == 0 and self.ablate == "const":
                # a new forward: the virtual constants of these masks
                self._V = self._virtual(self._cur)
            v = self._abl(idx[..., :Kc], val[..., :Kc], mC[li], self.muC[li])
            return torch.cat([v, val[..., Kc:]], -1).contiguous()
        return val

    def attn_hook(self, li, idx, val):
        Kc = self.Kc
        if self.mode == "record":
            ai, av = idx[..., Kc:].reshape(-1).long(), val[..., Kc:].reshape(-1)
            self.Asum[li].index_add_(0, ai, av.double())
            return val
        if self.mode == "collect":
            ok = (val[..., Kc:] != 0) & self.valid[..., None]
            self.Acand[li, idx[..., Kc:][ok].long()] = True
            return val
        if self.mode == "mask":
            mA = self._cur[1]
            v = self._abl(idx[..., Kc:], val[..., Kc:], mA[li], self.muA[li])
            return torch.cat([val[..., :Kc], v], -1).contiguous()
        return val

    # ------------------------------------------------------------ hooks
    def _install(self):
        import seam.heads as H
        model = self.model
        circ = self
        layer_of = {id(b): li for li, b in enumerate(model.blocks)}
        if not hasattr(H, "_circ_orig_ha"):
            H._circ_orig_ha = H.head_attention
        orig_ha = H._circ_orig_ha

        def ha(blk, idx, val, table, cfg, step=0):
            li = layer_of.get(id(blk))
            if li is None or circ.mode == "plain":
                return orig_ha(blk, idx, val, table, cfg, step)
            val = circ.core_hook(li, idx, val)
            V = circ._attn_virtual(li, blk) if (
                circ.mode == "mask" and circ.ablate == "const") else None
            if V is None:
                idx2, val2, st = orig_ha(blk, idx, val, table, cfg, step)
            else:
                idx2, val2, st = head_attention_virtual(
                    blk, idx, val, table, cfg, V)
            val2 = circ.attn_hook(li, idx2, val2)
            return idx2, val2, st
        H.head_attention = ha

        for li, b in enumerate(model.blocks):
            orig = b._mlp_sparse

            def wrapped(idx2, val2, ev, step, k_out=None, b=b, li=li,
                        orig=orig):
                if circ.mode in ("plain", "collect"):
                    return orig(idx2, val2, ev, step, k_out)
                if circ.mode == "qrec":
                    K = idx2.shape[-1]
                    circ.qcache[li] = circ._ws_q(
                        b, idx2.reshape(-1, K).long(),
                        val2.reshape(-1, K).float())
                    return orig(idx2, val2, ev, step, k_out)
                shp = circ._site_out.get((li, k_out))
                if (shp is not None and torch.is_grad_enabled()
                        and not _circ_ref()):
                    # the fused site's output only gives the shapes (and
                    # the site-match count, kept on the no-gradient
                    # passes): skipped in the gradient passes
                    (kout, di, dv) = shp
                    s_ = idx2.shape[:-1] + (kout,)
                    ic = torch.empty(s_, dtype=di, device=idx2.device)
                    vc = torch.empty(s_, dtype=dv, device=idx2.device)
                else:
                    with torch.no_grad():
                        ic, vc = orig(idx2, val2, ev, step, k_out)
                    circ._site_out[(li, k_out)] = (ic.shape[-1], ic.dtype,
                                                   vc.dtype)
                return circ.mlp(b, li, idx2, val2, ic, vc)
            b.__dict__["_mlp_sparse"] = wrapped

        orig_un = model._unembed

        def unembed(idx, val, sl=None, z_hook=None):
            if circ.mode != "plain":
                val = circ.core_hook(circ.L, idx, val)
            if circ.mode == "mask" and circ.ablate == "const":
                return circ._unembed_virtual(idx, val, sl)
            return orig_un(idx, val, sl, z_hook)
        model.__dict__["_unembed"] = unembed

    # ------------------------------------------- "const" virtual entries
    def _virtual(self, cur):
        """Per forward: the virtual constants of masks `cur` (module
        docstring, "const"): cC [L+1, m] = (1 - m) mu on the C
        candidates, cA [L, m] likewise on the A candidates; per-reader
        derived tables are cached in `cache` for this forward."""
        mC, mA = cur[0], cur[1]
        cC = torch.where(self.Ccand, (1 - mC) * self.muC,
                         torch.zeros_like(self.muC))
        cA = torch.where(self.Acand, (1 - mA) * self.muA,
                         torch.zeros_like(self.muA))
        return {"cC": cC, "cA": cA, "cache": {}}

    def _vset(self, rows):
        """(ids [n], c [n]) of the candidates of the given (table, layer)
        rows (disjoint id ranges: C rows hold core ids, A rows attention
        ids), c differentiable in the masks."""
        V = self._V
        ids, cs = [], []
        for t, l in rows:
            cand = (self.Ccand if t == "C" else self.Acand)[l]
            i = cand.nonzero()[:, 0]
            ids.append(i)
            cs.append((V["cC"] if t == "C" else V["cA"])[l][i])
        return torch.cat(ids), torch.cat(cs)

    def _attn_virtual(self, li, blk):
        """Attention l's view of V (head_attention_virtual), or None when V
        holds nothing for it (the original attention runs)."""
        V = self._V
        key = ("attn", li)
        if key in V["cache"]:
            return V["cache"][key]
        cfg = self.cfg
        gain = blk.gain_attn.detach().float()
        idc, cc = self._vset([("C", li)])
        rows_a = [("A", li - 1)] if li > 0 else []
        ida, ca = self._vset(rows_a) if rows_a else (idc[:0], cc[:0])
        S2b = cc.pow(2).sum()
        S2a = S2b + ca.pow(2).sum()
        out = None
        nzc, nza = cc.detach() != 0, ca.detach() != 0
        if bool(nzc.any()) or bool(nza.any()):
            idc, cc = idc[nzc], cc[nzc]
            ida, ca = ida[nza], ca[nza]
            n_core = cfg.pool - cfg.key_attn
            # notrunc (CIRC_VIRT_NOTRUNC=1; circuit_ablate_check): every
            # virtual entry enters the selections (no truncation, no fold)
            notrunc = bool(os.environ.get("CIRC_VIRT_NOTRUNC"))
            nC = len(idc) if notrunc else min(len(idc),
                                              max(cfg.pos_k, n_core))
            xg = cc * gain[idc]
            o = torch.argsort(-xg.detach().abs(), stable=True)[:nC]
            idc, xg = idc[o], xg[o]
            from seam.heads import _pos_attn
            ka = (ca.detach().clamp_min(0) if _pos_attn()
                  else ca.detach().abs())
            nA = len(ida) if notrunc else min(len(ida),
                                              cfg.K_attn + cfg.pos_out)
            o = torch.argsort(-ka, stable=True)
            fold = torch.zeros(self.m, device=self.dev)
            rest = o[nA:]
            fold = fold.index_put((ida[rest],), ca[rest])
            o = o[:nA]
            inV = V["cC"][li].detach() != 0
            out = {"S2a": S2a, "S2b": S2b, "core_ids": idc, "core_xg": xg,
                   "notrunc": notrunc,
                   "attn_ids": ida[o], "attn_c": ca[o], "fold": fold,
                   "inV": inV}
        V["cache"][key] = out
        return out

    def _mlp_const(self, li, b):
        """MLP l's view of V = C[l] + A[l] (module docstring): S2, the
        constant gate votes CG [M] and their targets, the constant residual
        cres [M], the constant drive CD [nh] and its neurons, the workspace
        code CW [r] (all per unit r_t), or None when V is empty."""
        V = self._V
        key = ("mlp", li)
        if key in V["cache"]:
            return V["cache"][key]
        ids, c = self._vset([("C", li), ("A", li)])
        out = None
        if bool((c.detach() != 0).any()):
            M = self._gate_width(b)
            live = c.detach() != 0
            xg = c * b.gain_mlp.detach().float()[ids]
            adj = b.adj[ids].long()
            gw = b.gadj.detach().float()[ids]
            CG = torch.zeros(M, device=self.dev).index_add(
                0, adj.reshape(-1), (gw * xg[:, None]).reshape(-1))
            CGm = torch.zeros(M, dtype=torch.bool, device=self.dev)
            CGm[adj[live].reshape(-1)] = True
            a1 = b.a1s[ids].long()
            g1 = b.g1s.detach().float()[ids]
            CD = torch.zeros(self.nh, device=self.dev).index_add(
                0, a1.reshape(-1), (g1 * xg[:, None]).reshape(-1))
            CDm = torch.zeros(self.nh, dtype=torch.bool, device=self.dev)
            CDm[a1[live].reshape(-1)] = True
            cres = V["cC"][li][:M]
            CW = None
            if self.has_ws:
                from seam import workspace as _ws
                cfg = self.cfg
                er = b.__dict__["ws_ref"]
                s_ = getattr(er, "ws_s", None)
                CW = _ws.code(ids[None], xg[None], er.ws_E.detach(),
                              None if s_ is None else s_.detach(),
                              cfg.m_write if cfg.attn_heads else cfg.m,
                              cfg.m_head if cfg.attn_heads else 0)[0]
            out = {"S2": c.pow(2).sum(), "CG": CG, "CGm": CGm, "CD": CD,
                   "CDm": CDm, "cres": cres, "CW": CW}
        V["cache"][key] = out
        return out

    def _gate_width(self, b):
        """Dense width of the gate's candidate ids (every adj target, and
        every id the push table writes, is below it)."""
        if not hasattr(self, "_M"):
            M = max(int(bb.adj.max()) + 1 for bb in self.model.blocks)
            self._M = max(M, self.mw)
        return self._M

    def _unembed_virtual(self, idx, val, sl=None):
        """The readout under "const" (model._unembed with V = C[L] +
        A[L-1] added: normalisation, densify, copy readout)."""
        model, cfg = self.model, self.cfg
        L = self.L
        ids, c = self._vset([("C", L), ("A", L - 1)])
        S2 = c.pow(2).sum()
        gain = model.final_gain
        xh, r = rms_virtual(idx, val, gain, cfg.norm_eps, S2)
        from seam.attention import _Densify
        K = idx.shape[-1]
        z = _Densify.apply(idx, xh, model.sign_table, K ** -0.5)
        key = ("readout",)
        if key not in self._V["cache"]:
            xg = c * gain.detach().float()[ids]
            W = 128
            n = -(-len(ids) // W) * W
            pi = torch.zeros(n, dtype=idx.dtype, device=self.dev)
            pv = torch.zeros(n, dtype=xh.dtype, device=self.dev)
            # padding: id ids[0] with value 0 (adds nothing)
            pi[:] = ids[0] if len(ids) else 0
            pi[:len(ids)] = ids.to(idx.dtype)
            pv = pv.index_put((torch.arange(len(ids), device=self.dev),),
                              xg.to(xh.dtype))
            Zc = _Densify.apply(pi.view(1, -1, W), pv.view(1, -1, W),
                                model.sign_table, K ** -0.5).sum(1)[0]
            cp = None
            if getattr(model, "copy_beta", None) is not None:
                if getattr(model.blocks[0], "head_vmap", None) is not None:
                    raise NotImplementedError("const ablation, value map")
                from seam.heads import chan_of, core_of
                mc = cfg.m_core
                at = ids >= mc
                ai = ids[at]
                h = (chan_of(ai, mc, cfg.m_head) - 1).clamp_min(0)
                tok = model.tok_of_core[core_of(ai, mc, cfg.m_head)]
                w = model.copy_beta.float()[h] * xg[at].abs()
                ok = tok >= 0
                cp = torch.zeros(cfg.vocab_size_padded, device=self.dev
                                 ).index_add(0, tok[ok].long(), w[ok])
            self._V["cache"][key] = (Zc, cp)
        Zc, cp = self._V["cache"][key]
        z = z + (r * Zc.to(z.dtype))
        if cfg.evict_dump and model._evict_E is not None:
            E = model._evict_E
            z = z + (E if sl is None else E[:, sl]).to(z.dtype)
        # the model's readout multiplies in w_u's dtype (bf16 on a trained
        # checkpoint); x_hat and the constants above are fp32
        lg = z.to(model.w_u.dtype) @ model.w_u.t()
        if cp is not None:
            lg = self._copy_readout(lg, idx, xh)
            lg = lg + (r * cp.to(lg.dtype))[..., :lg.shape[-1]]
        return lg

    def _copy_readout(self, lg, idx, xh):
        """model._copy_readout on a given x_hat (no value map)."""
        model, cfg = self.model, self.cfg
        from seam.heads import chan_of, core_of
        Kc, mc = cfg.K_core, cfg.m_core
        ai = idx[..., Kc:].long()
        h = (chan_of(ai, mc, cfg.m_head) - 1).clamp_min(0)
        tok = model.tok_of_core[core_of(ai, mc, cfg.m_head)]
        bh = F.one_hot(h, cfg.attn_heads).to(xh.dtype) \
            @ model.copy_beta.to(xh.dtype)
        w = bh * xh[..., Kc:].abs()
        ok = tok >= 0
        wt = torch.where(ok, w, torch.zeros_like(w)).to(lg.dtype)
        return lg.scatter_add(-1, tok.clamp_min(0), wt)

    # ------------------------------------------------- push / workspace
    def _push_mats(self, li, b):
        """Per layer, the push table as sparse matrices, built once:
        W^T [m_write, nh] (z^T = W^T h^T) and |W| [nh, m_write]; row n of W
        holds push_w[n, s] at column push_b[n, s] (repeated targets add,
        as in the oracle's dense Wf)."""
        if li not in self._pushW:
            nh, C = b.push_b.shape
            mw = self.mw
            r = torch.arange(nh, device=self.dev).repeat_interleave(C)
            c = b.push_b.long().reshape(-1)
            assert int(c.max()) < mw and int(c.min()) >= 0
            w = b.push_w.detach().float().reshape(-1)
            Wt = torch.sparse_coo_tensor(torch.stack([c, r]), w,
                                         (mw, nh)).coalesce()
            Wa = torch.sparse_coo_tensor(torch.stack([r, c]), w.abs(),
                                         (nh, mw)).coalesce()
            self._pushW[li] = (Wt, Wa)
        return self._pushW[li]

    def _push_in(self, li, b):
        """Per layer, the push table by TARGET, built once: (n_in [m_write,
        D] int32, w_in [m_write, D] fp32), the neurons pushing onto each id
        and their weights, padded with (0, 0.0) to the largest in-degree
        rounded up to a power of two, D (circ_kernels.PushFn); a neuron
        pushing twice onto one id appears twice (repeated targets add, as
        in _push_mats). z_j = sum_d w_in[j, d] h[n_in[j,
        d]] = push_z's column j."""
        key = ("in", li)
        if key not in self._pushW:
            nh, C = b.push_b.shape
            mw = self.mw
            c = b.push_b.long().reshape(-1)
            r = torch.arange(nh, device=self.dev).repeat_interleave(C)
            w = b.push_w.detach().float().reshape(-1)
            o = torch.argsort(c, stable=True)
            c, r, w = c[o], r[o], w[o]
            deg = torch.bincount(c, minlength=mw)
            D = 1 << max(0, int(deg.max()) - 1).bit_length()  # power of 2
            start = torch.cumsum(deg, 0) - deg
            slot = torch.arange(len(c), device=self.dev) - start[c]
            nin = torch.zeros(mw, D, dtype=torch.int32, device=self.dev)
            win = torch.zeros(mw, D, dtype=torch.float32, device=self.dev)
            nin[c, slot] = r.int()
            win[c, slot] = w
            self._pushW[key] = (nin, win)
        return self._pushW[key]

    def push_z(self, li, b, h):
        """[N, m_write]: z_push at every id for activations h [N, nh]."""
        Wt, _ = self._push_mats(li, b)
        return torch.sparse.mm(Wt, h.t()).t()

    def _ws_q(self, b, ii, vv, xh=None, cadd=None):
        """The workspace's q = A_l c for rows of the site's input stream
        (seam/workspace.py's reference functions, differentiable in vv);
        xh: a given x_hat ("const"), cadd: added to the code c."""
        from seam import workspace as _ws
        cfg = self.cfg
        er = b.__dict__["ws_ref"]
        if xh is None:
            xh = _ws.xhat(ii, vv, b.gain_mlp.detach(), cfg.norm_eps)
        s = getattr(er, "ws_s", None)
        c = _ws.code(ii, xh, er.ws_E.detach(),
                     None if s is None else s.detach(),
                     cfg.m_write if cfg.attn_heads else cfg.m,
                     cfg.m_head if cfg.attn_heads else 0)
        if cadd is not None:
            c = c.float() + cadd
        return c.float() @ b.ws_A.detach().float().t()

    def _ws_Rf(self, b, li):
        """The workspace's R [m_write, r] in fp32 (cached per layer)."""
        k = ("Rf", li)
        if k not in self._P:
            self._P[k] = b.__dict__["ws_ref"].ws_R.detach().float() \
                .contiguous()
        return self._P[k]

    def _ws_P(self, b, li):
        """P_l^T = (A_l E^T)^T [m_core, r] (cached per layer): row i is
        what core feature i contributes to q per unit of x_hat."""
        if li not in self._P:
            er = b.__dict__["ws_ref"]
            self._P[li] = (er.ws_E.detach().float()
                           @ b.ws_A.detach().float().t()).contiguous()
        return self._P[li]

    def _ws_edges(self, b, li, ii, vv, oic):
        """Workspace term under ws_mode "e" (module docstring), [N, Kout]."""
        from seam import workspace as _ws
        cfg = self.cfg
        er = b.__dict__["ws_ref"]
        E = self.wsE[li]
        gain = b.gain_mlp.detach()
        xr = _ws.xhat(ii, vv, gain, cfg.norm_eps)              # [N, K]
        v = vv.float()
        r = (v.pow(2).mean(-1, keepdim=True).clamp_min(1e-30)
             + cfg.norm_eps).rsqrt()
        mc = cfg.m_core
        core_slot = ii < mc
        mu = torch.where(core_slot, self.muC[li][ii], self.muA[li][ii])
        gi = gain.float().index_select(0, ii.reshape(-1)).view(ii.shape)
        # a pruned edge carries the input's mean ("present") or nothing
        # ("zero": the input is absent along that edge, the node rule of
        # "zero" applied per edge)
        xm = (torch.zeros_like(xr) if self.ablate == "zero"
              else mu.float() * r * gi)
        icol = E["in_col"][ii]                                  # [N, K]
        kin = (icol >= 0) & (v != 0)
        xbase = torch.where(kin, xm, xr)
        s = getattr(er, "ws_s", None)
        mh = cfg.m_head if cfg.attn_heads else 0
        c = _ws.code(ii, xbase, er.ws_E.detach(),
                     None if s is None else s.detach(),
                     cfg.m_write if cfg.attn_heads else cfg.m, mh)
        R = self._ws_Rf(b, li)
        fast = not _circ_ref()
        if fast:
            # circ_kernels.RowDotFn: no [N, Ko, r] gathers of R
            import circ_kernels as CK
            base = CK.RowDotFn.apply(
                R, oic, c.float() @ b.ws_A.detach().float().t())
        else:
            Ro = R[oic]                                         # [N, Ko, r]
            base = (Ro * (c.float() @ b.ws_A.detach().float().t())[:, None,
                                                                 :]).sum(-1)
        # per-edge terms over the kept inputs
        if s is not None and mh:
            ch = torch.where(core_slot, torch.zeros_like(ii),
                             (ii - mc).clamp_min(0) // mh + 1)
            s1 = torch.cat([torch.ones(1, device=ii.device),
                            s.detach().float()])
            sk = s1[ch]
            core = torch.where(core_slot, ii, (ii - mc).clamp_min(0) % mh)
        else:
            sk = torch.ones_like(xr)
            core = ii
        # per-edge terms only where a KEPT input is present (sparse: a few
        # per row): S = (row, slot) pairs, each against the row's Ko outputs
        rows, slots = kin.nonzero(as_tuple=True)
        if rows.numel() == 0:
            return base
        dx = ((xr - xm) * sk)[rows, slots]                      # [S]
        cs = core[rows, slots]
        ics = icol[rows, slots]                                 # [S]
        ocol_all = E["out_col"][oic]                            # [N, Ko]
        P = self._ws_P(b, li)                                   # [m_core, r]
        out = base
        # fast path: larger pieces (no [CS, Ko, r] gather of R any more)
        CS = 65536 if fast else 4096
        for s0 in range(0, rows.numel(), CS):
            r_ = rows[s0:s0 + CS]
            if fast:
                with torch.no_grad():
                    Mok = CK.RowDotFn.apply(R, oic[r_],
                                            P[cs[s0:s0 + CS]].contiguous())
            else:
                Mok = torch.bmm(Ro[r_], P[cs[s0:s0 + CS]][:, :, None])[..., 0]
            term = Mok * dx[s0:s0 + CS, None]                   # [s, Ko]
            oc = ocol_all[r_]                                   # [s, Ko]
            ok = oc >= 0
            kc = ics[s0:s0 + CS, None].expand_as(oc)
            if self.collect_e:
                nz = ok & (term.detach() != 0)
                E["act"][oc[nz], kc[nz]] = True
            if E["m"].numel():
                if fast:
                    # index_select on the flat mask: its backward is an
                    # index_add; advanced indexing's (a sorted index_put
                    # per piece) was 62% of an edge-stage step's GPU time
                    # )
                    Em = E["m"]
                    mk = Em.reshape(-1).index_select(
                        0, (oc.clamp_min(0) * Em.shape[1] + kc).reshape(-1)
                    ).view(oc.shape)
                else:
                    mk = E["m"][oc.clamp_min(0), kc]
                mk = torch.where(ok, mk, torch.ones_like(mk))
            else:                   # no kept input or output at this layer
                mk = torch.ones_like(term)
            out = out.index_add(0, r_, mk * term)
        return out

    def _ws_edges_const(self, b, li, ii, vv, oic, Vm):
        """Workspace term under ws_mode "e" with "const" node ablation,
        [N, Kout]. A pruned EDGE (o, k) carries input k's constant
        x^mean_k = mu_k r_t gain_k at EVERY position (present or not), the
        node rule of "const" applied per edge: base = the code of the
        row's non-kept entries + sum over kept inputs of x^mean_k s_k E_k
        + V's code (Vm; the pruned nodes); edge term m[o, k] (x_k -
        x^mean_k) s_k M[o, k] over every (row, kept input), x_k = 0 where
        k is absent. All m = 1 gives ws_mode "a" under "const" exactly
        (linear in x_hat). Dense over the kept inputs: dx [N, n_in], the
        kept block Mk = R[out] P[in]^T s [n_out, n_in] (cached per
        layer)."""
        from seam import workspace as _ws
        cfg = self.cfg
        er = b.__dict__["ws_ref"]
        E = self.wsE[li]
        gain = b.gain_mlp.detach().float()
        S2 = Vm["S2"] if Vm is not None else torch.zeros((), device=ii.device)
        xr, r = rms_virtual(ii, vv, gain, cfg.norm_eps, S2)
        xr = xr.float()
        mc = cfg.m_core
        mh = cfg.m_head if cfg.attn_heads else 0
        s = getattr(er, "ws_s", None)
        key = ("wsE", li)
        if key not in E:
            kin = E["in_ids"]
            kc = kin < mc
            mu = torch.where(kc, self.muC[li][kin], self.muA[li][kin])
            if s is not None and mh:
                ch = torch.where(kc, torch.zeros_like(kin),
                                 (kin - mc).clamp_min(0) // mh + 1)
                s1 = torch.cat([torch.ones(1, device=ii.device),
                                s.detach().float()])
                sk = s1[ch]
                core = torch.where(kc, kin, (kin - mc).clamp_min(0) % mh)
            else:
                sk = torch.ones(len(kin), device=ii.device)
                core = kin
            P = self._ws_P(b, li)                               # [m_core, r]
            Ps = P[core] * sk[:, None]                          # [n_in, r]
            R = er.ws_R.detach().float()
            Mk = R[E["out_ids"]] @ Ps.t()                       # [n_out, n_in]
            # sum_k x^mean_k s_k E_k per unit r_t
            KW = _ws.code(kin[None], (mu * gain[kin])[None],
                          er.ws_E.detach(),
                          None if s is None else s.detach(),
                          cfg.m_write if cfg.attn_heads else cfg.m, mh)[0] \
                if len(kin) else torch.zeros(P.shape[1], device=ii.device)
            E[key] = (Ps, Mk, mu * gain[kin], KW.float())
        Ps, Mk, mug, KW = E[key]
        icol = E["in_col"][ii]                                  # [N, K]
        kept = icol >= 0
        N = ii.shape[0]
        n_in = Ps.shape[0]
        xbase = torch.where(kept, torch.zeros_like(xr), xr)
        c = _ws.code(ii, xbase, er.ws_E.detach(),
                     None if s is None else s.detach(),
                     cfg.m_write if cfg.attn_heads else cfg.m, mh).float()
        c = c + r * KW
        if Vm is not None:
            c = c + r * Vm["CW"]
        # dx [N, n_in]: x_k - x^mean_k for every kept input (x_k = 0 absent)
        xd = torch.zeros(N, n_in + 1, device=ii.device).scatter_add(
            1, torch.where(kept, icol, torch.full_like(icol, n_in)), xr
        )[:, :n_in]
        dx = xd - r * mug
        A_ = b.ws_A.detach().float()
        R = er.ws_R.detach().float()
        Ro = R[oic]                                             # [N, Ko, r]
        q = c @ A_.t() + dx @ Ps                                # [N, r]
        out = (Ro * q[:, None, :]).sum(-1)
        ocol = E["out_col"][oic]                                # [N, Ko]
        ok = ocol >= 0
        if E["m"].numel():
            corr = dx @ ((E["m"] - 1) * Mk).t()                 # [N, n_out]
            out = out + torch.where(ok, corr.gather(1, ocol.clamp_min(0)),
                                    torch.zeros_like(out))
        if self.collect_e and E["act"].numel():
            O = torch.zeros(N, Mk.shape[0] + 1, device=ii.device).scatter(
                1, torch.where(ok, ocol, torch.full_like(ocol, Mk.shape[0])),
                1.0)[:, :Mk.shape[0]]
            An = (dx.detach() != 0).float()
            E["act"] |= ((O.t() @ An) > 0) & (Mk != 0)
        return out

    def set_ws_edges(self, fixed):
        """Prepare stage 2 for the fixed node masks (fC, fA, fN): per layer
        the kept inputs (C[l] and A[l] ids) and kept outputs (C[l+1] ids
        below m_write); edge masks start at 1."""
        fC, fA, _ = fixed
        self.wsE = {}
        dev = fC.device
        for li in range(self.L):
            kin = ((fC[li] > 0) | (fA[li] > 0)).nonzero()[:, 0]
            kout = (fC[li + 1][:self.mw] > 0).nonzero()[:, 0]
            icol = torch.full((self.m,), -1, dtype=torch.long, device=dev)
            ocol = torch.full((self.m,), -1, dtype=torch.long, device=dev)
            icol[kin] = torch.arange(len(kin), device=dev)
            ocol[kout] = torch.arange(len(kout), device=dev)
            self.wsE[li] = {"in_col": icol, "out_col": ocol,
                            "in_ids": kin, "out_ids": kout,
                            "m": torch.ones(len(kout), len(kin), device=dev),
                            "act": torch.zeros(len(kout), len(kin),
                                               dtype=torch.bool, device=dev)}

    def mlp(self, b, li, idx2, val2, ic, vc):
        """The recomputation of the MLP site, differentiable in
        the stream values and the neuron masks: read table or push table,
        plus the workspace term under self.ws_mode (module docstring)."""
        from seam.reference.gate import gate_scores
        from seam.sparse import rms_normalize_ref
        from seam.kernels import selmode
        cfg = self.cfg
        K, Kout = idx2.shape[-1], ic.shape[-1]
        II = idx2.reshape(-1, K)
        VV = val2.reshape(-1, K).float()
        gp, gam = b.gamma_p.float(), b.gamma_mlp.float()
        g1 = b.g1s.detach().float() if _circ_ref() else None
        nh = self.nh
        rec = self.mode == "record"
        pos_ncap = selmode.on("ncap")
        if self.mode == "mask":
            mN = self._cur[2][li]
            muN = self.muN[li]
        push = self.push
        beta = None
        if push:
            if self.beta_learn:
                beta = float(b.push_beta.detach().float())
        else:
            g2 = b.g2s.detach().float()
        ws = self.has_ws
        wsm = self.ws_mode if self.mode == "mask" else "a"
        # "const": the virtual constants V of C[l] + A[l] (None: V empty,
        # the original path)
        Vm = (self._mlp_const(li, b)
              if self.mode == "mask" and self.ablate == "const" else None)
        outs_i, outs_v = [], []
        CH = self.chunk
        if not _circ_ref():
            # every op below is per row: larger row chunks compute the
            # same values with fewer launches (the step was host-bound at
            # 1024; SEAM_CIRC_ROWS, default 8192 = a 32-prompt batch of
            # 256 tokens)
            CH = max(CH, int(os.environ.get("SEAM_CIRC_ROWS", "8192")))
        for c0 in range(0, II.shape[0], CH):
            ii = II[c0:c0 + CH].long()
            vv = VV[c0:c0 + CH]
            N = ii.shape[0]
            rr = None
            if Vm is None:
                gad = b.gadj.detach()
                gm_ = self.gateM.get(li) if (self.mode == "mask" and
                                             self.gateM) else None
                if gm_ is not None:
                    # GATE-EDGE masks (edge_stage.py --kinds gate): entry
                    # (feature, slot) of the gate table kept (1) or removed
                    # (0: that feature adds nothing to that output's gate
                    # score; the candidate itself stays)
                    gad = gad * gm_.to(gad.dtype)
                cand, gsc, res, is_last = gate_scores(
                    ii.to(torch.int32), vv, b.gain_mlp.detach(), b.adj,
                    gad, eps=cfg.norm_eps)
                xhat = rms_normalize_ref(ii, vv, b.gain_mlp.detach()).float()
            else:
                xhat, rr = rms_virtual(ii, vv, b.gain_mlp.detach(),
                                       cfg.norm_eps, Vm["S2"])
                xhat = xhat.float()
            D1 = cfg.sm_delta
            dm = self.driveM.get(li) if (self.mode == "mask" and
                                         self.driveM) else None
            drv = None
            if not _circ_ref():
                # DRIVE KERNEL (circ_kernels.DriveFn): the scatter below
                # without materialising the [N, K * D1] targets, weights
                # and products; drive-edge masks as (table, row per slot)
                import circ_kernels as CK
                if dm is None:
                    dmT = dmR = None
                elif isinstance(dm, torch.Tensor):
                    dmT, dmR = dm, ii
                else:                       # RowMap
                    dmT, dmR = dm.table, dm.rowmap[ii]
                u, drv = CK.DriveFn.apply(xhat, ii, b.a1s, b.g1s.detach(),
                                          dmT, dmR, nh)
            else:
                tgt1 = b.a1s[ii].long().reshape(N, K * D1)
                w1 = g1[ii].reshape(N, K * D1)
                if dm is not None:
                    # DRIVE-EDGE masks (edge_stage.py): entry (feature,
                    # slot) of the drive table kept (1) or removed (0: that
                    # feature no longer drives that neuron; the neuron
                    # still counts as driven for the cap)
                    w1 = w1 * dm[ii].reshape(N, K * D1)
                xr = xhat.repeat_interleave(D1, 1)
                u = torch.zeros(N, nh, device=ii.device).scatter_add(
                    1, tgt1, w1 * xr)
            if Vm is not None:
                u = u + rr * Vm["CD"]
            if pos_ncap:
                if drv is None:
                    drv = torch.zeros(N, nh, dtype=torch.bool,
                                      device=ii.device).scatter_(1, tgt1,
                                                                 True)
                if Vm is not None:
                    drv = drv | Vm["CDm"]
                nkey = torch.where(drv, u.detach().clamp_min(0),
                                   torch.full_like(u, -1.))
            else:
                nkey = u.detach().abs()
            ko = torch.argsort(-nkey, dim=1, stable=True)[:, :cfg.sm_ncap]
            keep = torch.zeros(N, nh, dtype=torch.bool,
                               device=ii.device).scatter_(1, ko, True)
            h = F.gelu(u * keep)
            if (self.mode == "mask"
                    and os.environ.get("SEAM_CIRC_SELSTE", "0") == "1"):
                # STRAIGHT-THROUGH NEURON SELECTION (SEAM_CIRC_SELSTE=1;
                # forward unchanged, exactly): a neuron outside the kept
                # top-sm_ncap passes the gradient of gelu(u) as if kept.
                # Without it an edge whose removal drops its target neuron
                # out of the selection has gradient exactly 0 and can
                # never come back. The circuit search sets it
                g_ = F.gelu(u)
                h = h + (g_ - g_.detach()) * (~keep).to(g_.dtype)
            if self.mode == "mask":
                h = mN * h + (1 - mN) * muN
            okey = None
            # PUSH GATHER (fast path): with the static beta 0 and no
            # virtual constants only the selected ids' z is read, so it is
            # gathered from the push table's incoming lists (_push_in)
            # instead of forming z at every id ([N, m_write] sparse mm and
            # its backward: 38% of a step's GPU time);
            # SEAM_CIRC_REF=1 forms zall
            zin = (push and Vm is None and beta is None
                   and not _circ_ref())
            zall = self.push_z(li, b, h) if push and not zin else None
            if Vm is not None:
                oi, og, ores, okey = self._select_dense(
                    b, ii, vv, xhat, rr, Vm, zall, beta, Kout)
                gsc = None
            elif push and beta is not None:
                oi, og, ores, okey = self._select_beta(
                    ii, vv, cand, gsc, res, is_last, zall, beta, Kout)
            else:
                key = gsc.detach().clamp_min(0).masked_fill(~is_last, -1.0)
                order = torch.argsort(key, dim=-1, descending=True,
                                      stable=True)[:, :Kout]
                oi = cand.gather(-1, order).long()
                og = gsc.gather(-1, order).float()
                ores = res.gather(-1, order).float()
                oi, o2 = oi.sort(-1)
                og, ores = og.gather(-1, o2), ores.gather(-1, o2)
            if zin:
                import circ_kernels as CK
                nin, win = self._push_in(li, b)
                pm_ = (self.pushM.get(li) if (self.mode == "mask" and
                                              self.pushM) else None)
                if pm_ is None:
                    zp = CK.PushFn.apply(h, oi, nin, win, self.mw)
                else:
                    # PUSH-EDGE masks: the same sum with w_in * mask,
                    # differentiable in the mask (PushFn has no w_in grad)
                    oc = oi.clamp_max(self.mw - 1).long()
                    we = (win * pm_)[oc]                       # [N, Ko, D]
                    hs = h.gather(1, nin[oc].long().reshape(N, -1)
                                  ).reshape(we.shape)
                    zp = (we * hs).sum(-1)
                    zp = torch.where(oi < self.mw, zp, torch.zeros_like(zp))
            elif push:
                assert not (self.mode == "mask" and self.pushM), \
                    "push-edge masks need the fast push path"
                zp = zall.gather(1, oi.clamp_max(self.mw - 1))
                zp = torch.where(oi < self.mw, zp, torch.zeros_like(zp))
                del zall
            else:
                tgt2 = b.a2s[oi].long()
                D2 = tgt2.shape[-1]
                hz = h.gather(1, tgt2.reshape(N, -1)).reshape(N, Kout, D2)
                zc = g2[oi] * hz
                zp = zc.sum(-1)
            z = zp
            if ws:
                oic = oi.clamp_max(self.mw - 1)
                if wsm == "b":
                    wsj = self.muW[li][oic]
                elif wsm == "e":
                    wsj = (self._ws_edges_const(b, li, ii, vv, oic, Vm)
                           if self.ablate == "const"
                           else self._ws_edges(b, li, ii, vv, oic))
                else:
                    if wsm == "c":
                        q = self.qcache[li][c0:c0 + CH]
                    elif Vm is not None:
                        q = self._ws_q(b, ii, vv, xhat, rr * Vm["CW"])
                    else:
                        q = self._ws_q(b, ii, vv)
                    R = self._ws_Rf(b, li)
                    if _circ_ref():
                        wsj = (R[oic] * q[:, None, :]).sum(-1)
                    else:
                        import circ_kernels as CK
                        wsj = CK.RowDotFn.apply(R, oic, q)
                wsj = torch.where(oi < self.mw, wsj, torch.zeros_like(wsj))
                if rec:
                    self.wsum[li].index_add_(0, oic.reshape(-1),
                                             wsj.reshape(-1).double())
                    self.wcnt[li].index_add_(
                        0, oic.reshape(-1),
                        torch.ones_like(wsj).reshape(-1).double())
                z = zp + wsj
            y = ores + og * (gp + gam * z)
            if beta is not None:
                y = y + beta * z
                ok = (okey > 0) & (y > 0)
                coef = og * gam + beta
            else:
                ok = (og > 0) & (y > 0)
                coef = og * gam
            y = torch.where(ok.detach(), y, torch.zeros_like(y))
            if rec:
                self.hsum[li] += h.double().sum(0)
                if push:
                    _, Wa = self._push_mats(li, b)
                    Cd = torch.zeros(N, self.mw, device=ii.device).scatter_(
                        1, oi.clamp_max(self.mw - 1),
                        (coef.abs() * ok * (oi < self.mw)).float())
                    S = torch.sparse.mm(Wa, Cd.t())               # [nh, N]
                    self.nmass[li] += (S.t() * h.abs()).double().sum(0)
                    del Cd, S
                else:
                    contrib = (coef.abs() * ok).unsqueeze(-1) * zc.abs()
                    self.nmass[li].index_add_(0, tgt2.reshape(-1),
                                              contrib.reshape(-1).double())
            outs_i.append(oi)
            outs_v.append(y)
        oi = torch.cat(outs_i)
        y = torch.cat(outs_v)
        if not torch.is_grad_enabled():
            same = (oi == ic.reshape(-1, Kout).long()).all(-1)
            self.match[0] += int(same.sum())
            self.match[1] += int(same.numel())
        return (oi.to(ic.dtype).reshape(ic.shape),
                y.to(vc.dtype).reshape(vc.shape))

    def _select_dense(self, b, ii, vv, xhat, rr, Vm, zall, bt, Kout):
        """The gate and the selection under "const" (module docstring),
        dense over the candidate ids [0, M): the row's votes plus r_t CG,
        candidates = the row's targets plus V's, residual = the row's value
        by id plus V's constant. Same keys and tie rule as the sparse paths
        (score desc, id asc; with a learned beta _select_beta's rule).
        Returns (oi, og, ores, okey)."""
        N, K = ii.shape
        M = self._gate_width(b)
        adj = b.adj[ii].long().reshape(N, -1)                   # [N, K*Dg]
        D = adj.shape[1] // K
        gw = b.gadj.detach().float()[ii].reshape(N, -1)
        xr = xhat.repeat_interleave(D, 1)
        G = (rr * Vm["CG"]).scatter_add(1, adj, gw * xr)        # [N, M]
        cand = Vm["CGm"].expand(N, M).scatter(
            1, adj, torch.ones_like(adj, dtype=torch.bool))
        il = torch.where(ii < M, ii, torch.full_like(ii, M))
        res = torch.zeros(N, M + 1, device=ii.device).scatter(
            1, il, vv.float())[:, :M] + Vm["cres"]
        if bt is None:
            key = torch.where(cand, G.detach().clamp_min(0),
                              torch.full_like(G, -1.0))
            oi = torch.argsort(key, dim=1, descending=True,
                               stable=True)[:, :Kout].sort(1).values
            return oi, G.gather(1, oi), res.gather(1, oi), None
        mw = self.mw
        zd = zall.detach()
        kp = bt * zd
        keyd = torch.where(kp > 0, kp, torch.full_like(kp, -2.0))
        cw = cand[:, :mw]
        Gw = G[:, :mw]
        keyd = torch.where(cw, (Gw.detach() + kp).clamp_min(0), keyd)
        oi = torch.argsort(keyd, dim=1, descending=True,
                           stable=True)[:, :Kout].sort(1).values
        og = torch.where(cw, Gw, torch.zeros_like(Gw)).gather(1, oi)
        return oi, og, res[:, :mw].gather(1, oi), keyd.gather(1, oi)

    def _select_beta(self, ii, vv, cand, gsc, res, is_last, zall, bt, Kout):
        """The oracle's selection with a learned beta (reference/
        gated_sparse_mlp.py, beta branch), dense over the m_write ids:
        candidates = the gate's representative slots, key max(p + beta z,
        0), and every other id with beta z > 0, key beta z; top Kout by
        key, equal keys by ascending id (non-representative duplicate gate
        slots, key -1 in the oracle, are dropped: they only fill slots
        whose output is zero). Returns (oi, og, ores, okey); og / ores
        differentiable (the gate score p and the residual)."""
        N = ii.shape[0]
        mw = self.mw
        zd = zall.detach()
        dev = ii.device
        candl = cand.long()
        ci = torch.where(is_last & (candl < mw), candl,
                         torch.full_like(candl, mw))     # mw = dump column
        kg = (gsc.detach().float()
              + bt * zd.gather(1, candl.clamp_max(mw - 1))).clamp_min(0)
        kp = bt * zd
        keyd = torch.where(kp > 0, kp, torch.full_like(kp, -2.0))
        keyd = torch.cat([keyd, keyd.new_full((N, 1), -2.0)], 1)
        keyd.scatter_(1, ci, kg)
        iil = torch.where(ii < mw, ii, torch.full_like(ii, mw))
        resd = torch.zeros(N, mw + 1, device=dev).scatter(1, iil, vv)
        resd = resd.scatter(1, ci, res.float())
        ogd = torch.zeros(N, mw + 1, device=dev).scatter(1, ci, gsc.float())
        order = torch.argsort(keyd[:, :mw], dim=1, descending=True,
                              stable=True)[:, :Kout]
        oi = order.sort(1).values
        return oi, ogd.gather(1, oi), resd.gather(1, oi), keyd.gather(1, oi)

    # ------------------------------------------------------- calibration
    @torch.no_grad()
    def calibrate(self, XY, bs=4):
        self.mode = "record"
        for i in range(0, XY.shape[0], bs):
            self.model(XY[i:i + bs, :-1].to(self.dev))
        self.mode = "plain"
        n = self.npos
        self.muC = (self.Csum / n).float()
        self.muA = (self.Asum / n).float()
        self.muN = (self.hsum / n).float()
        self.muW = (self.wsum / self.wcnt.clamp_min(1)).float()

    def save_means(self, path):
        torch.save({"muC": self.muC.cpu(), "muA": self.muA.cpu(),
                    "muN": self.muN.cpu(), "nmass": self.nmass.cpu(),
                    "muW": self.muW.cpu(), "wcnt": self.wcnt.cpu(),
                    "npos": self.npos}, path)

    def load_means(self, path):
        d = torch.load(path)
        dv = self.dev
        self.muC, self.muA, self.muN = (d["muC"].to(dv), d["muA"].to(dv),
                                        d["muN"].to(dv))
        self.nmass = d["nmass"].to(dv)
        self.muW = d["muW"].to(dv)
        self.wcnt = d["wcnt"].to(dv)
        self.npos = d["npos"]


# ------------------------------------------------------------ task eval
def batch(items, pad=0, mult=1, device=None):
    """Right-padded prompts. The pad id only fills positions after an
    item's last token, which nothing reads (causal model, logits at
    `last`, collection masked by `valid`); 0 is a valid id in every
    vocabulary (it was GPT-2's 50256, out of range for tinypython_2k).
    The length is rounded up to a multiple of `mult`: the head attention's
    fused scans need T % C_chunk == 0 and otherwise run the torch
    reference path (slow; it crashed under inductor on 238-token prompts
    of the code model)."""
    T = max(len(x[0]) for x in items)
    T = -(-T // mult) * mult
    X = torch.full((len(items), T), pad, dtype=torch.long)
    last = torch.zeros(len(items), dtype=torch.long)
    for i, (ids, _, _) in enumerate(items):
        X[i, :len(ids)] = torch.tensor(ids)
        last[i] = len(ids) - 1
    R = torch.tensor([x[1] for x in items])
    W = torch.tensor([x[2] for x in items])
    valid = torch.arange(T)[None] <= last[:, None]
    dv = "cuda" if device is None else device
    return (X.to(dv), last.to(dv), R.to(dv), W.to(dv), valid.to(dv))


def _circ_ref():
    """SEAM_CIRC_REF=1: the circuit search's reference path (every masked
    pass under frozen normalisation records its own tape; see logit_diff's
    TAPE CACHE)."""
    return bool(int(os.environ.get("SEAM_CIRC_REF", "0")))


_TAPE_CACHE_BYTES = int(float(os.environ.get("SEAM_TAPE_CACHE_GB", "4"))
                        * 2**30)


def _tape_key(circ, chunk, shape):
    """The tape cache's key of one batch: the prompts (ids in batch order;
    answers do not enter the forward), the padded shape, the workspace
    treatment of the recording (called after logit_diff set it) and the
    candidate sets (which the recording pass keeps). The cache is cleared when the
    candidates or the ablation mode change (a new task)."""
    from collections import OrderedDict
    stamp = getattr(circ, "_tape_stamp", None)
    if (stamp is None or stamp[2] != circ.ablate
            or stamp[0].shape != circ.Ccand.shape
            or not torch.equal(stamp[0], circ.Ccand)
            or not torch.equal(stamp[1], circ.Acand)):
        circ._tape_stamp = (circ.Ccand.clone(), circ.Acand.clone(),
                            circ.ablate)
        circ._tapes = OrderedDict()
        circ._ptapes = {}
        circ._tape_bytes = 0
    # the recording runs under the current workspace treatment (its
    # normalisation calls differ: "b" forms no x_hat), "e" recorded as "a";
    # the MLP's row chunking sets how many calls its normalisation makes
    return (circ.ws_mode, circ.chunk, tuple(shape),
            tuple(tuple(x[0]) for x in chunk))


def _rows_chunk(circ):
    """The MLP recomputation's row chunk (Circ.mlp)."""
    if not _circ_ref():
        return max(circ.chunk, int(os.environ.get("SEAM_CIRC_ROWS", "8192")))
    return circ.chunk


def _ptape_ok(circ, B, T):
    """PER-PROMPT TAPES (logit_diff): usable when every recorded factor of
    a batch is per position ([B, T, ...] or [B * T, ...] rows), i.e. the
    MLP site takes the batch in one row chunk. Off under
    FROZEN_NORM_CHECK (its call sites are per batch), after a failed
    replay (_ptape_off) and with SEAM_CIRC_PTAPE=0 (per-batch tapes
    only)."""
    import frozen_norm as FN
    return (not FN.TAPE.check and not getattr(circ, "_ptape_off", False)
            and os.environ.get("SEAM_CIRC_PTAPE", "1") != "0"
            and B * T <= _rows_chunk(circ))


def _ptape_split(circ, key, chunk, B, T, buf):
    """Store a recorded batch tape per prompt: one flat vector per prompt
    (its rows of every entry, padding positions included: they depend on
    the prompt and the pad token only, the model being causal) and the
    entries' layout, under (ws mode, chunking, T, prompt ids)."""
    sig, rows = [], []
    for t in buf:
        if t.dim() >= 2 and t.shape[0] == B and t.shape[1] == T:
            sig.append(("bt", tuple(t.shape[2:])))
            rows.append(t.reshape(B, -1))
        elif t.shape[0] == B * T:
            sig.append(("flat", tuple(t.shape[1:])))
            rows.append(t.reshape(B, -1))
        else:
            return
    if len({t.dtype for t in buf}) > 1:
        return
    V = torch.cat(rows, 1)
    sig = tuple(sig)
    for b, it in enumerate(chunk):
        k = key[:2] + (T, tuple(it[0]))
        if k not in circ._ptapes:
            circ._ptapes[k] = (sig, V[b].clone())
            circ._tape_bytes += V.shape[1] * V.element_size()


def _ptape_join(circ, key, chunk, B, T):
    """The tape of a batch assembled from its prompts' stored tapes, or
    None when one is missing (or layouts differ)."""
    got = [circ._ptapes.get(key[:2] + (T, tuple(it[0]))) for it in chunk]
    if any(g is None for g in got) or len({g[0] for g in got}) > 1:
        return None
    V = torch.stack([g[1] for g in got])
    out, off = [], 0
    for lay, rest in got[0][0]:
        n = 1
        for d in rest:
            n *= d
        piece = V[:, off:off + T * n]
        off += T * n
        out.append(piece.view(B, T, *rest) if lay == "bt"
                   else piece.reshape(B * T, *rest))
    return out


def _tape_put(circ, key, val):
    nb = sum(t.numel() * t.element_size() for t in val[0])
    circ._tapes[key] = val
    circ._tape_bytes += nb
    if circ._tape_bytes > 2 * _TAPE_CACHE_BYTES:
        circ._ptapes = {}       # (a bound; refilled from new recordings)
        circ._tape_bytes = sum(sum(t.numel() * t.element_size()
                                   for t in v[0])
                               for v in circ._tapes.values())
    while circ._tape_bytes > _TAPE_CACHE_BYTES and len(circ._tapes) > 1:
        _, old = circ._tapes.popitem(last=False)
        circ._tape_bytes -= sum(t.numel() * t.element_size()
                                for t in old[0])


def logit_diff(model, circ, items, bs=64):
    """d = logit(right) - logit(wrong) at the last position, [n] fp32.
    Under mask mode with ws_mode "c", an unmasked fused pass of the same
    batch first records the workspace's q per layer."""
    out = []
    for i in range(0, len(items), bs):
        X, last, R, W, valid = batch(items[i:i + bs],
                                     mult=model.cfg.C_chunk, device=circ.dev)
        circ.valid = valid
        if circ.mode == "mask" and circ.has_ws and circ.ws_mode == "c":
            circ.mode = "qrec"
            with torch.no_grad():
                model(X)
            circ.mode = "mask"
        if circ.mode == "mask" and getattr(circ, "freeze_norm", False):
            # FROZEN NORMALISATION (frozen_norm.py): the same batch with every
            # mask 1 records each normalisation factor, the masked pass
            # replays them. TAPE CACHE: the recording depends only on the
            # batch (the prompts, their padding, the candidate sets), not
            # on the masks, so a batch's tape is recorded once and reused
            # (the step's two passes over the same chunks, the full-train
            # snapshot pass every few steps), and stored per prompt as well
            # (_ptape_split), so a new batch of known prompts is assembled
            # (_ptape_join): after the first full-train pass a step records
            # nothing; SEAM_CIRC_REF=1 records every time (_circ_ref)
            import frozen_norm as FN
            with FN.Patched():
                cur, wsm, dmk, gmk = (circ._cur, circ.ws_mode, circ.driveM,
                                      circ.gateM)
                # every CANDIDATE kept = the masked pass at masks 1. Not
                # every feature: non-candidates (absent from the task's
                # prompts) are removed in every masked pass, also at the
                # right-padding positions, where full-model factors
                # replayed on the emptied rows grew values to inf (0 x inf
                # = NaN mask gradients)
                circ._cur = (circ.Ccand.float(), circ.Acand.float(),
                             torch.ones_like(cur[2], dtype=torch.float32))
                if wsm == "e":
                    circ.ws_mode = "a"   # the full model: every edge kept
                circ.driveM = {}
                circ.gateM = {}
                key = None if _circ_ref() else _tape_key(circ, items[i:i + bs],
                                                        X.shape)
                hit = None if key is None else circ._tapes.get(key)
                Bc, Tc = X.shape
                joined = False
                if hit is None and key is not None and _ptape_ok(circ, Bc,
                                                                  Tc):
                    jb = _ptape_join(circ, key, items[i:i + bs], Bc, Tc)
                    if jb is not None:
                        hit, joined = (jb, []), True
                if hit is not None:
                    if not joined:
                        circ._tapes.move_to_end(key)
                    FN.TAPE.buf, FN.TAPE.sites = hit
                else:
                    FN.TAPE.mode, FN.TAPE.buf, FN.TAPE.sites = "rec", [], []
                    try:
                        with torch.no_grad():
                            model(X)
                    finally:
                        circ._cur, circ.ws_mode, circ.driveM = cur, wsm, dmk
                        circ.gateM = gmk
                    if key is not None:
                        _tape_put(circ, key, (FN.TAPE.buf, FN.TAPE.sites))
                        if _ptape_ok(circ, Bc, Tc):
                            _ptape_split(circ, key, items[i:i + bs], Bc, Tc,
                                         FN.TAPE.buf)
                circ._cur, circ.ws_mode, circ.driveM = cur, wsm, dmk
                circ.gateM = gmk
                FN.TAPE.mode, FN.TAPE.i = "play", 0
                try:
                    lg = model(X)["logits"]
                    assert FN.TAPE.i == len(FN.TAPE.buf), (FN.TAPE.i,
                                                           len(FN.TAPE.buf))
                except AssertionError:
                    if not joined:
                        raise
                    # an assembled tape that does not fit this batch's
                    # calls: per-prompt tapes off for this run, and the
                    # batch recorded and replayed as on the reference path
                    print("[circuit_lib] per-prompt tape did not fit a "
                          f"batch of {Bc} x {Tc}; recording per batch",
                          flush=True)
                    circ._ptape_off = True
                    circ._cur = (circ.Ccand.float(), circ.Acand.float(),
                                 torch.ones_like(cur[2],
                                                 dtype=torch.float32))
                    if wsm == "e":
                        circ.ws_mode = "a"
                    circ.driveM, circ.gateM = {}, {}
                    FN.TAPE.mode, FN.TAPE.buf, FN.TAPE.sites = "rec", [], []
                    try:
                        with torch.no_grad():
                            model(X)
                    finally:
                        circ._cur, circ.ws_mode, circ.driveM = cur, wsm, dmk
                        circ.gateM = gmk
                    FN.TAPE.mode, FN.TAPE.i = "play", 0
                    lg = model(X)["logits"]
                    assert FN.TAPE.i == len(FN.TAPE.buf), (FN.TAPE.i,
                                                           len(FN.TAPE.buf))
                FN.TAPE.mode = None
        else:
            lg = model(X)["logits"]
        lg = lg[torch.arange(len(last), device=lg.device), last].float()
        out.append(lg.gather(1, R[:, None])[:, 0] - lg.gather(1, W[:, None])[:, 0])
    return torch.cat(out)


def task_loss(d):
    return F.softplus(-d).mean()
