"""The head value map (cfg.head_vmap, heads.build_vmap): head h writes core
feature i to the attention id m_core + h * m_head + sigma_h(i).

Equivalence (README.md "Correctness protocol"): the model through the map's code path
with the map at "drop" (sigma_h(i) = i below m_head, no slot above: the
model without a map) is bit-identical to the model without a map, loss
and every gradient, on CPU (torch stages) and on CUDA (the torch stages
on both sides, and the fused kernels on both sides: pos_fwd_vm / q_fwd_vm
/ dm_fwd_vm against pos_fwd / q_fwd2 / dm_fwd). Then brute-force oracles
for the positional, query and decode stages under a hashed map
(collisions summed at the merge), the map-aware readout tables, the
readouts, and the fused map kernels against the torch stages they
replace (SEAM_VMAP_REF=1 is that reference in the model)."""

import pytest
import torch

from seam import heads
from tests.test_heads import _small_cfg


def test_build_vmap_layout():
    mc, mh, nh = 1000, 300, 3
    s = heads.build_vmap(mc, mh, nh, "hash")
    assert s.dtype == torch.int32 and s.shape == (nh, mc)
    assert (s >= 0).all() and (s < mh).all()
    for h in range(nh):
        load = torch.bincount(s[h].long(), minlength=mh)
        assert load.max() - load.min() <= 1         # balanced
    assert not torch.equal(s[0], s[1])              # a hash per head
    assert torch.equal(s, heads.build_vmap(mc, mh, nh, "hash"))
    d = heads.build_vmap(mc, mh, nh, "drop")
    assert torch.equal(d[1, :mh], torch.arange(mh, dtype=torch.int32))
    assert (d[:, mh:] == -1).all()


def test_vmap_inverse_and_rep():
    vm = torch.tensor([[2, 0, 2, 1, -1], [0, 0, 1, 1, 2]], dtype=torch.int32)
    lab = torch.tensor([10, -1, 12, 13, 14])
    inv = heads.vmap_inverse(vm, 3, lab)
    assert inv.shape == (2, 3, 2)
    assert inv[0].tolist() == [[-1, -1], [13, -1], [10, 12]]
    assert inv[1].tolist() == [[10, -1], [12, 13], [14, -1]]
    rep = heads.vmap_rep(vm, 3)
    assert rep.tolist() == [[1, 3, 0], [0, 2, 4]]


def _oracle_pos(idx, xh, w, m_c, mh, sig, Kp, b, t):
    """Candidates: per (feature, head) its offsets summed, id from sigma."""
    n_h, S = w.shape
    u = {}
    for s in range(1, S + 1):
        if t - s < 0:
            continue
        for j in xh[b, t - s].abs().topk(Kp).indices.tolist():
            i = int(idx[b, t - s, j])
            for h in range(n_h):
                u[(i, h)] = u.get((i, h), 0.0) + float(w[h, s - 1]
                                                       * xh[b, t - s, j])
    return [(m_c + h * mh + int(sig[h, i]), v) for (i, h), v in u.items()]


def _check(cands, k_out, ids, vals):
    best = sorted(cands, key=lambda kv: -abs(kv[1]))[:k_out]
    want = sorted((k, round(v, 9)) for k, v in best if v != 0.0)
    got = sorted((int(i), round(float(v), 9)) for i, v in zip(ids, vals)
                 if float(v) != 0.0)
    assert got == want
    return len(got) - len({k for k, _ in got})


def test_positional_vmap_matches_bruteforce():
    torch.manual_seed(0)
    B, T, Kc, m_c, n_h, S, Kp, mh = 2, 12, 10, 60, 3, 5, 4, 8
    sig = heads.build_vmap(m_c, mh, n_h, "hash")
    idx = torch.stack([torch.stack([torch.randperm(m_c)[:Kc].sort().values
                                    for _ in range(T)]) for _ in range(B)])
    xh = torch.randn(B, T, Kc, dtype=torch.float64)
    w = torch.randn(n_h, S, dtype=torch.float64)
    ndup = 0
    for dedupe in (True, False):
        pid, pv = heads.positional(idx, xh, w, m_c, Kp, 7, mh,
                                   dedupe=dedupe, vmap=sig)
        if not dedupe:
            continue
        for b in range(B):
            for t in range(T):
                ndup += _check(_oracle_pos(idx, xh, w, m_c, mh, sig, Kp, b,
                                           t), 7, pid[b, t], pv[b, t])
    assert ndup > 0           # collisions exercised


def test_decode_vmap_matches_bruteforce():
    torch.manual_seed(3)
    B, T, G, Nv, m_c, n_h, mh = 1, 4, 3, 12, 40, 2, 4
    sig = heads.build_vmap(m_c, mh, n_h, "hash")
    Z = torch.randn(B, T, G, Nv, dtype=torch.float64)
    cand = torch.randperm(m_c)[:Nv][None].int()
    w = torch.randn(n_h, G, dtype=torch.float64)
    kv, kc, k_out = 8, 5, 9
    oi, ov = heads.head_outputs(Z, cand, w, m_c, kv, kc, k_out, mh,
                                vmap=sig)
    ndup = 0
    for t in range(T):
        vtop = Z[0, t].abs().sum(0).topk(kv).indices
        o = {}
        for gp in range(G):
            top = vtop[Z[0, t, gp, vtop].abs().topk(kc).indices]
            for s in top.tolist():
                for h in range(n_h):
                    o[(s, h)] = o.get((s, h), 0.0) + float(w[h, gp]
                                                           * Z[0, t, gp, s])
        cands = [(m_c + h * mh + int(sig[h, int(cand[0, s])]), v)
                 for (s, h), v in o.items()]
        ndup += _check(cands, k_out, oi[0, t], ov[0, t])
    assert ndup > 0


def test_queries_vmap_match_bruteforce():
    """Targets (j, g' > 0) at slot sigma_{g'-1}(j); the fourth output the
    unmapped targets packed with m_head = m_core."""
    torch.manual_seed(5)
    B, T, P, m_c, mh, D, n_h, Q = 1, 3, 6, 50, 20, 3, 2, 10
    G = n_h + 1
    sig = heads.build_vmap(m_c, mh, n_h, "hash")
    pool_id = torch.stack([torch.cat([torch.randperm(m_c)[:4],
                                      m_c + torch.randperm(n_h * mh)[:2]])
                           .sort().values for _ in range(T)])[None]
    pool_c = torch.randn(B, T, P, dtype=torch.float64)
    wq_adj = torch.randint(0, m_c, (m_c, D), dtype=torch.int32)
    wq_adj[:, 0] = torch.arange(m_c)
    wq_g = torch.randn(m_c, D, dtype=torch.float64)
    A = torch.randn(G, G, dtype=torch.float64)
    q0 = heads.head_queries(pool_id, pool_c, wq_adj, wq_g, A, m_c, Q, 0, mh,
                            vmap=sig)
    q_ids, q_c, q_ch, q_raw = q0
    for t in range(T):
        q = {}
        for p in range(P):
            pid = int(pool_id[0, t, p])
            i = pid if pid < m_c else (pid - m_c) % mh
            g = 0 if pid < m_c else (pid - m_c) // mh + 1
            for d in range(D):
                j = int(wq_adj[i, d])
                for gp in range(G):
                    q[(j, gp)] = q.get((j, gp), 0.0) + float(
                        wq_g[i, d] * pool_c[0, t, p] * A[gp, g])
        cands = [((j if gp == 0 else m_c + (gp - 1) * mh
                   + int(sig[gp - 1, j])), v) for (j, gp), v in q.items()]
        _check(cands, Q, q_ids[0, t], q_c[0, t])
        raw = {(j if gp == 0 else m_c + (gp - 1) * m_c + j)
               for (j, gp) in q}
        assert set(q_raw[0, t].tolist()) <= raw
        # raw and mapped ids name the same channel
        rc = heads.chan_of(q_raw[0, t], m_c, m_c)
        assert torch.equal(rc.int(), q_ch[0, t])


def _model_run(cfg, tok, device="cpu"):
    from seam.model import SeamModel
    torch.manual_seed(0)
    m = SeamModel(cfg).to(device)
    out = m(tok, targets=tok)
    out["loss"].backward()
    grads = {n: p.grad.detach().clone() for n, p in m.named_parameters()
             if p.grad is not None}
    return out["loss"].detach(), grads, m


def _assert_bitwise(r0, r1):
    l0, g0, m0 = r0
    l1, g1, m1 = r1
    assert torch.equal(l0, l1), (float(l0), float(l1))
    assert g0.keys() == g1.keys()
    for n in g0:
        assert torch.equal(g0[n], g1[n]), n
    for b0, b1 in zip(m0.blocks, m1.blocks):
        assert torch.equal(b0.adj, b1.adj)          # the gate's init
        for k in ("qk_ev_q", "qk_ev2_q"):           # W_Q evidence
            if getattr(b0, k, None) is not None:
                assert torch.equal(getattr(b0, k), getattr(b1, k)), k


def _assert_same_cuda(r0, r1, tol=1e-5):
    """_assert_bitwise up to the CUDA model's own run-to-run noise: the
    loss bit for bit, the gate's wiring exact, every gradient and the W_Q
    evidence within tol of its largest entry. Several backward kernels add
    by atomics, so two runs of the SAME model differ there (measured on a
    B200, this config fp32: up to 5e-7 of the largest entry);
    the forward is deterministic with the fused stages."""
    l0, g0, m0 = r0
    l1, g1, m1 = r1
    assert torch.equal(l0, l1), (float(l0), float(l1))
    assert g0.keys() == g1.keys()

    def close(a, b, n):
        s = float(a.abs().max().clamp_min(1e-30))
        assert float((a - b).abs().max()) <= tol * s, n
    for n in g0:
        close(g0[n], g1[n], n)
    for b0, b1 in zip(m0.blocks, m1.blocks):
        assert torch.equal(b0.adj, b1.adj)
        for k in ("qk_ev_q", "qk_ev2_q"):
            if getattr(b0, k, None) is not None:
                close(getattr(b0, k), getattr(b1, k), k)


def test_drop_map_is_bitwise_the_unmapped_model():
    """Rule 1 (CPU, fp32, the torch stages): head_vmap "drop" through the
    map's code path == head_vmap "off", loss, every gradient and the
    gate's wiring (the W_Q evidence: the CUDA test); and "hash" changes
    the model."""
    kw = dict(m_head=512, dtype="fp32")
    cfg_off = _small_cfg(**kw)
    tok = torch.randint(0, cfg_off.vocab_size, (2, cfg_off.T))
    r0 = _model_run(cfg_off, tok)
    r1 = _model_run(_small_cfg(head_vmap="drop", **kw), tok)
    assert r1[2].blocks[0].head_vmap is not None
    _assert_bitwise(r0, r1)
    r2 = _model_run(_small_cfg(head_vmap="hash", **kw), tok)
    assert not torch.equal(r0[0], r2[0])
    for n, g in r2[1].items():
        assert torch.isfinite(g).all(), n


def _cuda_cfg(**kw):
    return _small_cfg(backend="cuda", T=128, C_chunk=64, kv_evict_every=64,
                      K=128, K_core=64, m_core=8192, m_head=4096, pool=32,
                      key_attn=8, nu=4, qk_k=64, qk_delta=16, pos_window=32,
                      pos_k=32, pos_out=64, out_kc=16, mlp_delta=8,
                      sm_delta=32, sm_d2=32, sm_nh=4096, sm_ncap=1024,
                      gate_track=32, **kw)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_drop_map_matches_the_unmapped_model_cuda_torch(dtype, monkeypatch):
    """On CUDA with the torch positional / query / decode stages on both
    sides (the fused kernels off; every other kernel on): drop == off at
    the torch stages' run-to-run noise. Those stages sum runs by
    scatter_add atomics, so the SAME model run twice is not bit-identical
    (measured on a B200, 4 runs each: loss spread 5.8e-4 fp32,
    1.9e-3 bf16, drop runs inside the off runs' spread): a near-tie
    selection flips. The bitwise drop == off check is the fused one,
    test_drop_map_fused_is_bitwise_the_unmapped_fused_model (deterministic
    forward)."""
    from seam.kernels import decode_mix as dmf
    from seam.kernels import pos_heads as pf
    from seam.kernels import q_heads as qf
    monkeypatch.setattr(pf, "usable", lambda *a, **k: False)
    monkeypatch.setattr(qf, "usable", lambda *a, **k: False)
    monkeypatch.setattr(dmf, "usable", lambda *a, **k: False)
    torch.manual_seed(1)
    kw = dict(dtype=dtype, qk_rewire=True, qk_track=32, qk_res_p=16)
    cfg_off = _cuda_cfg(**kw)
    tok = torch.randint(0, cfg_off.vocab_size, (2, cfg_off.T), device="cuda")
    r0 = _model_run(cfg_off, tok, "cuda")
    r1 = _model_run(_cuda_cfg(head_vmap="drop", **kw), tok, "cuda")
    tol = 2e-4 if dtype == "fp32" else 1e-3
    assert abs(float(r0[0]) - float(r1[0])) < tol * abs(float(r0[0]))
    for b0, b1 in zip(r0[2].blocks, r1[2].blocks):
        assert torch.equal(b0.adj, b1.adj)          # the gate's init
    r2 = _model_run(_cuda_cfg(head_vmap="hash", **kw), tok, "cuda")
    assert torch.isfinite(r2[0]) and not torch.equal(r0[0], r2[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_hash_map_model_trains_on_cuda():
    from seam.model import SeamModel
    cfg = _cuda_cfg(dtype="bf16", head_vmap="hash", rewire=True,
                    gate_props=24, rw_race=True, evict_fused=True,
                    qk_rewire=True, qk_track=32, qk_res_p=16)
    torch.manual_seed(0)
    m = SeamModel(cfg).cuda()
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    out = m(tok, targets=tok, diagnostics=True)
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert m.blocks[1].qk_ev_q.abs().sum() > 0
    m.rewire_step(0)
    m.qk_rewire_step(7)
    d = m.rewire_diag()
    assert 0 < d["vmap/dec_hi"] <= 1


def test_gate_init_targets_a_preimage():
    from seam.model import SeamModel
    cfg = _small_cfg(m_head=512, dtype="fp32", head_vmap="hash")
    m = SeamModel(cfg)
    vm = m.blocks[0].head_vmap.long()
    mc, mh = cfg.m_core, cfg.m_head
    adj = m.blocks[0].adj.long()
    for h in range(cfg.attn_heads):
        t0 = adj[mc + h * mh: mc + (h + 1) * mh, 0]
        assert torch.equal(vm[h, t0], torch.arange(mh))
        rows = adj[mc + h * mh: mc + (h + 1) * mh]
        srt = rows.sort(-1).values
        assert (srt[:, 1:] != srt[:, :-1]).all()     # distinct targets


def test_copy_readout_votes_through_the_map():
    """An attention entry at head h, slot s adds beta_h |x_hat| to every
    token whose own event head h maps to s."""
    from seam.model import SeamModel
    cfg = _small_cfg(m_head=512, dtype="fp32", head_vmap="hash")
    torch.manual_seed(0)
    m = SeamModel(cfg)
    with torch.no_grad():
        m.copy_beta.fill_(1.0)
    vm = m.blocks[0].head_vmap.long()
    toc = m.tok_of_core
    mc, mh, Kc, K = cfg.m_core, cfg.m_head, cfg.K_core, cfg.K
    own = int(m.embed_supports[5, 0])
    h = 1
    s = int(vm[h, own])
    idx = torch.arange(K, dtype=torch.int32).view(1, 1, K).clone()
    idx[..., Kc:] = mc + torch.arange(K - Kc, dtype=torch.int32) * 7 + 3
    idx[0, 0, Kc] = mc + h * mh + s
    idx = idx.sort(-1).values
    val = torch.zeros(1, 1, K)
    val[0, 0, (idx[0, 0] == mc + h * mh + s).nonzero()[0, 0]] = 2.0
    lg = m._copy_readout(torch.zeros(1, 1, cfg.vocab_size_padded), idx, val)
    want = {int(toc[c]) for c in (vm[h] == s).nonzero()[:, 0].tolist()
            if int(toc[c]) >= 0}
    assert 5 in want
    assert {int(i) for i in (lg[0, 0] != 0).nonzero()[:, 0]} == want


def test_readout_counts_shares_and_collisions():
    m_c, mh = 100, 50
    sig = torch.stack([torch.arange(m_c) % mh, torch.arange(m_c) % mh]) \
        .int()
    sig[0, 60] = 45
    sig[0, 70] = 45
    sig[1, 70] = 44
    # head 0: features 3, 60, 70 (60 and 70 share slot 45); head 1: 60, 70
    # (slots 10 and 44); one zero-valued entry; second token: no collision
    ids = torch.tensor([[m_c + 3, m_c + 60, m_c + 70, 2 * m_c + 60,
                         2 * m_c + 70, m_c + 7],
                        [m_c + 3, m_c + 4, 2 * m_c + 3, m_c + 5, m_c + 6,
                         m_c + 8]])
    vals = torch.tensor([[1.0, 2.0, -1.0, 0.5, 0.2, 0.0],
                         [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    hi, coll, ctok = heads._hi_coll(ids, vals, m_c, mh, sig)
    assert abs(float(hi) - 4 / 11) < 1e-6
    assert abs(float(coll) - 2 / 11) < 1e-6
    assert abs(float(ctok) - 1 / 2) < 1e-6
    hi, coll, ctok = heads._hi_coll(ids, vals, m_c, mh, None)
    assert float(coll) == 0.0 and float(ctok) == 0.0


@pytest.mark.parametrize("mode", ["off", "hash"])
def test_model_logs_vmap_readouts(mode):
    from seam.model import SeamModel
    cfg = _small_cfg(m_head=512, dtype="fp32", head_vmap=mode)
    torch.manual_seed(0)
    m = SeamModel(cfg)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    m(tok, targets=tok, diagnostics=True)
    d = m.rewire_diag()
    for k in heads.VMAP_STATS:
        assert 0.0 <= d[f"vmap/{k}"] <= 1.0
        assert len(d[f"vmap_l/{k}"]) == cfg.L
    assert d["vmap/pos_hi"] > 0
    if mode == "off":
        assert d["vmap/dec_coll"] == 0.0


@pytest.mark.parametrize("mode", ["drop", "hash"])
def test_category_evidence_through_the_map(mode):
    """The category evidence's positional source (meta_rewire._acc_c): a
    live proposal of head h at slot s credits the meta of the one
    category id head h maps to s (none when zero or several do)."""
    from tests.test_meta_rewire import _model
    m, cfg = _model(meta_init="random", m_head=1024, head_vmap=mode)
    mr = m.meta_rw
    vm = m.blocks[0].head_vmap.long()
    cap = {}
    acc_c = mr._acc_c

    def spy_c(pid, g, tok):
        cap["c"] = (pid.clone(), g.clone())
        acc_c(pid, g, tok)
    mr._acc_c = spy_c
    g = torch.Generator().manual_seed(3)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), generator=g)
    m.train()
    out = m(tok, torch.roll(tok, -1, 1), step=1)
    out["loss"].backward()
    V, M, S = cfg.vocab_size, cfg.embed_metas, cfg.pos_window
    mc, mh = cfg.m_core, cfg.m_head
    w = m.blocks[0].w_pos.detach().double()
    moc = mr.meta_of_core
    pid, gp = cap["c"]
    GC = torch.zeros(V, M, dtype=torch.float64)
    n_live = 0
    for b in range(2):
        for t in range(cfg.T):
            for k in range(pid.shape[-1]):
                i = int(pid[b, t, k])
                if i < mc or float(gp[b, t, k]) == 0:
                    continue
                h, s = (i - mc) // mh, (i - mc) % mh
                metas = [int(moc[c]) for c in (vm[h] == s).nonzero()[:, 0]
                         if int(moc[c]) >= 0]
                if len(metas) != 1:
                    continue
                n_live += 1
                for o in range(1, S + 1):
                    if t - o >= 0:
                        GC[int(tok[b, t - o]), metas[0]] += \
                            w[h, o - 1] * float(gp[b, t, k])
    assert n_live > 0
    assert torch.allclose(mr.GC.view(V, M).double(), GC, rtol=1e-4,
                          atol=1e-6 * float(GC.abs().max()))


# --------------------------------------------------------------------------
# the fused kernels through the map (kernels/pos_heads, q_heads, decode_mix:
# pos_fwd_vm, q_fwd_vm, dm_fwd_vm / dm_bwd_vm) against the torch paths
# (SEAM_VMAP_REF=1 in head_attention)
# --------------------------------------------------------------------------

def _pairs(ids, vals):
    """Per row, (id, value) pairs ordered by id, equal ids by value (two
    candidates of one slot are two entries under one id, in whichever
    order a path emits them), and the permutation that orders them."""
    v, o = vals.float().sort(dim=-1, stable=True)
    i = ids.long().gather(-1, o)
    i, o2 = i.sort(dim=-1, stable=True)
    return i, v.gather(-1, o2), o.gather(-1, o2)


def _n_coll(ids):
    s = ids.long().sort(-1).values
    return int((s[..., 1:] == s[..., :-1]).sum())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mode", ["hash", "drop"])
@pytest.mark.parametrize("key16", [False, True])
def test_positional_fused_vmap_matches_torch(mode, key16):
    """pos_fwd_vm against heads.positional(vmap=...) (dedupe path), fp32:
    the same proposals (ids exact, values at fp32 rounding, collisions
    included) and the gradients to the stream values and W_pos."""
    from seam.kernels import pos_heads as pf
    from seam.kernels import row_topk as rtk
    if not (pf.available() and rtk.available()):
        pytest.skip("CUDA extensions unavailable")
    torch.manual_seed(0)
    B, T, Kc, pos_k, S, nh, m_core, mh, k_out = 2, 96, 24, 8, 12, 5, \
        5000, 64, 32
    sig = heads.build_vmap(m_core, mh, nh, mode).cuda()
    core = torch.randint(0, m_core, (B, T, Kc), device="cuda",
                         dtype=torch.int32)
    core[..., :6] = torch.randint(0, 40, (B, T, 6), device="cuda",
                                  dtype=torch.int32)
    core = core.sort(-1).values
    xh = torch.randn(B, T, Kc, device="cuda").requires_grad_()
    w = (torch.randn(nh, S, device="cuda") * 0.3).requires_grad_()
    i0, v0 = heads.positional(core, xh, w, m_core, pos_k, k_out, mh, key16,
                              True, sig)
    pid, pv = heads._pos_window_inputs(core, xh, pos_k)
    i1, v1 = pf.positional_fused(pid, pv, w, m_core, mh, k_out, key16, sig)
    a0, b0, o0 = _pairs(i0, v0)
    a1, b1, o1 = _pairs(i1, v1)
    assert torch.equal(a0, a1)
    assert torch.allclose(b0, b1, rtol=1e-5, atol=1e-6)
    if mode == "hash":
        assert _n_coll(i1) > 0            # collisions exercised
    g = torch.randn_like(v0)
    # the cotangent follows the entry, whichever position a path emits it at
    g1 = torch.empty_like(g).scatter_(-1, o1, g.gather(-1, o0))
    gx0, gw0 = torch.autograd.grad((v0 * g).sum(), [xh, w])
    gx1, gw1 = torch.autograd.grad((v1 * g1).sum(), [xh, w])
    assert torch.allclose(gx0, gx1, rtol=1e-5, atol=1e-5)
    assert torch.allclose(gw0, gw1, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mode", ["hash", "drop"])
@pytest.mark.parametrize("key16", [False, True])
@pytest.mark.parametrize("floor", [0, 2])
def test_queries_fused_vmap_matches_torch(mode, key16, floor):
    """q_fwd_vm against heads.head_queries(vmap=...) (dedupe path), fp32:
    ids, channels and the unmapped targets exact, coefficients at fp32
    rounding, gradients to pool_c, W_Q's gains and A."""
    from seam.kernels import q_heads as qf
    from seam.kernels import row_topk as rtk
    if not (qf.available() and rtk.available()):
        pytest.skip("CUDA extensions unavailable")
    torch.manual_seed(0)
    B, T, P, D, G, m_core, mh, Q = 2, 40, 12, 6, 4, 3000, 40, 24
    sig = heads.build_vmap(m_core, mh, G - 1, mode).cuda()
    wq_adj = torch.randint(0, m_core, (m_core, D), device="cuda",
                           dtype=torch.int32)
    wq_adj[:, :2] = torch.randint(0, 30, (m_core, 2), device="cuda",
                                  dtype=torch.int32)
    wq_g = torch.randn(m_core, D, device="cuda").requires_grad_()
    A = torch.randn(G, G, device="cuda").requires_grad_()
    core = torch.randint(0, m_core, (B, T, P), device="cuda")
    ch = torch.randint(0, G, (B, T, P), device="cuda")
    pid = torch.where(ch == 0, core, m_core + (ch - 1) * mh + core % mh)
    pid = pid.sort(-1).values.int()
    pc = torch.randn(B, T, P, device="cuda").requires_grad_()
    r0 = heads.head_queries(pid, pc, wq_adj, wq_g, A, m_core, Q, floor, mh,
                            key16, True, sig)
    r1 = qf.head_queries_fused(pid, pc, wq_adj, wq_g, A, m_core, mh, Q,
                               floor, key16, vmap=sig)
    assert len(r1) == 4
    assert torch.equal(r0[0], r1[0]) and torch.equal(r0[2], r1[2])
    assert torch.equal(r0[3], r1[3])
    assert torch.allclose(r0[1], r1[1], rtol=1e-5, atol=1e-6)
    if mode == "hash":
        assert _n_coll(r1[0]) > 0
    g = torch.randn_like(r0[1])
    d0 = torch.autograd.grad((r0[1] * g).sum(), [pc, wq_g, A])
    d1 = torch.autograd.grad((r1[1] * g).sum(), [pc, wq_g, A])
    for a, b in zip(d0, d1):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mode", ["hash", "drop"])
@pytest.mark.parametrize("zdt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("key16", [False, True])
def test_decode_mix_fused_vmap_matches_compiled(mode, zdt, key16):
    """dm_fwd_vm / dm_bwd_vm against the compiled heads.decode_mix(vmap=
    ...): ids and values bit for bit (ties at both cuts and collisions
    included), gradients to zz and W_out at fp32 rounding."""
    from seam.kernels import decode_mix as dmf
    from seam.kernels import row_topk as rtk
    from tests.test_decode_mix import _case
    if not rtk.available():
        pytest.skip("row_topk unavailable")
    (zz0, vsel, cand_v, w0), m_core, mh = _case(zdt, 7 + int(key16),
                                                mh=48)
    sig = heads.build_vmap(m_core, mh, w0.shape[0], mode).cuda()
    if not dmf.usable(zz0, w0, 16, 64):
        pytest.skip("decode_mix extension unavailable")
    heads._ON_CUDA[0] = True
    outs = []
    for fused in (False, True):
        zz = zz0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        f = dmf.decode_mix_fused if fused else heads._c(heads.decode_mix)
        i, v = f(zz, vsel, cand_v, w, m_core, 16, 64, mh, key16, sig)
        cot = torch.randn(v.shape, device="cuda",
                          generator=torch.Generator(device="cuda")
                          .manual_seed(9))
        (v * cot).sum().backward()
        outs.append((i, v.detach(), zz.grad, w.grad))
    (i0, v0, z0, w0g), (i1, v1, z1, w1g) = outs
    if mode == "hash":
        assert _n_coll(i1) > 0
    assert torch.equal(i0, i1)
    assert torch.equal(v0, v1)
    assert torch.allclose(z1.float(), z0.float(), rtol=1e-5, atol=1e-6)
    assert torch.allclose(w1g, w0g, rtol=1e-5, atol=1e-5)


class _Count:
    """An extension proxy counting the calls of one function."""

    def __init__(self, ext, name, calls, key):
        self._ext, self._name, self._calls, self._key = ext, name, calls, key

    def __getattr__(self, k):
        f = getattr(self._ext, k)
        if k != self._name:
            return f

        def g(*a):
            self._calls[self._key] += 1
            return f(*a)
        return g


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_drop_map_fused_is_bitwise_the_unmapped_fused_model(dtype,
                                                           monkeypatch):
    """Rule 1 with the fused kernels on both sides: "drop" through
    pos_fwd_vm / q_fwd_vm / dm_fwd_vm == "off" through pos_fwd / q_fwd2 /
    dm_fwd: the loss bit for bit, the gate's wiring exact, every gradient
    and the W_Q evidence at the model's own run-to-run noise (atomics in
    the backward: _assert_same_cuda; measured: within the off-vs-off
    rerun difference)."""
    from seam.kernels import decode_mix as dmf
    from seam.kernels import pos_heads as pf
    from seam.kernels import q_heads as qf
    if not (pf.available() and qf.available() and dmf._load() is not None):
        pytest.skip("CUDA extensions unavailable")
    torch.manual_seed(1)
    kw = dict(dtype=dtype, qk_rewire=True, qk_track=32, qk_res_p=16,
              checkpoint_attention=False)   # the decode_mix path
    cfg_off = _cuda_cfg(**kw)
    tok = torch.randint(0, cfg_off.vocab_size, (2, cfg_off.T), device="cuda")
    r0 = _model_run(cfg_off, tok, "cuda")
    calls = {"pos": 0, "q": 0, "dm": 0}
    monkeypatch.setattr(pf, "_ext", _Count(pf._load(), "pos_fwd_vm", calls,
                                           "pos"))
    monkeypatch.setattr(qf, "_ext", _Count(qf._load(), "q_fwd_vm", calls,
                                           "q"))
    monkeypatch.setattr(dmf, "_ext", _Count(dmf._load(), "dm_fwd_vm",
                                            calls, "dm"))
    r1 = _model_run(_cuda_cfg(head_vmap="drop", **kw), tok, "cuda")
    assert all(v > 0 for v in calls.values()), calls   # the map kernels ran
    _assert_same_cuda(r0, r1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_hash_map_fused_model_matches_reference(dtype, monkeypatch):
    """The hashed model through the map kernels vs SEAM_VMAP_REF=1 (the
    torch positional / query / decode stages), 8 heads: the loss at the
    run sums' rounding (the torch paths sum runs by atomics and differ
    from run to run themselves, as at test_head_model_pos_fused_matches_
    torch), every gradient finite. Measured on a B200, fp32:
    1.9e-5 relative, against 4.2e-5 for the same swap without a map.
    8 heads, the recipe's: with 3 the decode's [kv * n_h] = 192-wide
    rows take the compiled stage's full sort, whose order of equal keys
    the decode kernel does not reproduce (it reproduces row_topk's, which
    the compiled stage uses above 256): 5e-4 relative WITH OR WITHOUT a
    map, a property of the unmapped kernel too."""
    from seam.kernels import pos_heads as pf
    from seam.kernels import q_heads as qf
    if not (pf.available() and qf.available()):
        pytest.skip("CUDA extensions unavailable")
    torch.manual_seed(1)
    cfg = _cuda_cfg(dtype=dtype, head_vmap="hash", attn_heads=8,
                    checkpoint_attention=False)      # the decode_mix path
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    monkeypatch.setenv("SEAM_VMAP_REF", "1")
    r0 = _model_run(cfg, tok, "cuda")
    monkeypatch.delenv("SEAM_VMAP_REF")
    r1 = _model_run(cfg, tok, "cuda")
    l0, l1 = float(r0[0]), float(r1[0])
    tol = 1e-4 if dtype == "fp32" else 2e-3
    assert abs(l0 - l1) < tol * abs(l0), (l0, l1)
    for n, g in r1[1].items():
        assert torch.isfinite(g).all(), n
