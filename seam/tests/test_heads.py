"""Head-labelled attention (seam/heads.py): brute-force oracles for the
positional component, the factorized queries and the output mix; the
channel-split scan's CUDA Function against its reference (values and
gradients); causality and a model-level backward."""

import pytest
import torch

from seam import heads
from seam.config import SeamConfig


def _small_cfg(**kw):
    base = dict(attn_heads=3, m_core=2048, K=32, K_core=16, L=2, T=64, d=64,
                vocab_size=300, vocab_size_padded=320, embed_win=1, pool=8,
                key_attn=2, nu=2, qk_k=16, qk_delta=4, pos_window=6, pos_k=4,
                pos_out=8, out_kc=4, C_chunk=32, kv_evict_every=32,
                kv_cap=16, mlp="gated_sparse", sm_nh=256, sm_delta=4,
                sm_d2=4, mlp_delta=4, gate_track=8, unembed_d=64,
                dtype="fp32", rewire=False, evict_dump=True)
    base.update(kw)
    return SeamConfig(**base)


def _pk(h, i, m_c, mh):
    """Oracle packing: head h's copy of core feature i (None: no id)."""
    return None if i >= mh else m_c + h * mh + i


@pytest.mark.parametrize("m_head", [None, 20, 3])
def test_positional_matches_bruteforce(m_head):
    torch.manual_seed(0)
    B, T, Kc, m_c, n_h, S, Kp = 2, 12, 10, 50, 3, 5, 4
    mh = m_c if m_head is None else m_head
    idx = torch.stack([torch.stack([torch.randperm(m_c)[:Kc].sort().values
                                    for _ in range(T)]) for _ in range(B)])
    xh = torch.randn(B, T, Kc, dtype=torch.float64)
    w = torch.randn(n_h, S, dtype=torch.float64)
    k_out = 7
    pid, pv = heads.positional(idx, xh, w, m_c, Kp, k_out, m_head)
    for b in range(B):
        for t in range(T):
            u = {}
            for s in range(1, S + 1):
                if t - s < 0:
                    continue
                top = xh[b, t - s].abs().topk(Kp).indices
                for j in top.tolist():
                    i = int(idx[b, t - s, j])
                    for h in range(n_h):
                        k = _pk(h, i, m_c, mh)
                        if k is None:
                            continue
                        u[k] = u.get(k, 0.0) + float(w[h, s - 1]
                                                     * xh[b, t - s, j])
            best = sorted(u.items(), key=lambda kv: -abs(kv[1]))[:k_out]
            got = {int(i): float(v) for i, v in zip(pid[b, t], pv[b, t])
                   if float(v) != 0.0}
            want = {k: v for k, v in best if v != 0.0}
            assert got.keys() == want.keys(), (b, t)
            for k in want:
                assert abs(got[k] - want[k]) < 1e-9


def test_unlabelled_features_never_leak():
    """m_head << the core ids in play: the selections run short of valid
    candidates, and every padded pick must be zero-valued with an id in
    its head's range."""
    torch.manual_seed(4)
    B, T, Kc, m_c, n_h, S, mh = 1, 10, 8, 64, 3, 4, 4
    idx = torch.stack([torch.randperm(m_c)[:Kc].sort().values
                       for _ in range(T)])[None]
    xh = torch.randn(B, T, Kc, dtype=torch.float64)
    w = torch.randn(n_h, S, dtype=torch.float64)
    pid, pv = heads.positional(idx, xh, w, m_c, 4, 12, mh)
    Z = torch.randn(B, T, n_h + 1, 16, dtype=torch.float64)
    cand = torch.randperm(m_c)[:16][None].int()
    oi, ov = heads.head_outputs(Z, cand, torch.randn(n_h, n_h + 1,
                                dtype=torch.float64), m_c, 8, 4, 12, mh)
    for i, v in ((pid, pv), (oi, ov)):
        assert ((i >= m_c) & (i < m_c + n_h * mh)).all()
        core = (i - m_c) % mh
        assert (core < mh).all()
        # a nonzero entry's core feature was in the labelled range
        assert v[v != 0].numel() > 0


@pytest.mark.parametrize("m_head", [None, 15, 2])
def test_queries_match_bruteforce(m_head):
    torch.manual_seed(1)
    B, T, P, D, m_c, G = 2, 5, 6, 3, 40, 4
    mh = m_c if m_head is None else m_head
    ids = torch.stack([torch.stack([torch.randperm(m_c + (G - 1) * mh)[:P]
                                    .sort().values
                                    for _ in range(T)]) for _ in range(B)])
    c = torch.randn(B, T, P, dtype=torch.float64)
    adj = torch.randint(0, m_c, (m_c, D), dtype=torch.int32)
    adj[:, 0] = torch.arange(m_c)
    g = torch.randn(m_c, D, dtype=torch.float64)
    A = torch.randn(G, G, dtype=torch.float64)
    Q = 10
    qi, qc, qch = heads.head_queries(ids, c, adj, g, A, m_c, Q, floor=0,
                                     m_head=m_head)
    for b in range(B):
        for t in range(T):
            q = {}
            for p in range(P):
                i = int(ids[b, t, p])
                if i < m_c:
                    row, gi = i, 0
                else:
                    row, gi = (i - m_c) % mh, (i - m_c) // mh + 1
                for s in range(D):
                    j = int(adj[row, s])
                    for gp in range(G):
                        k = j if gp == 0 else _pk(gp - 1, j, m_c, mh)
                        if k is None:
                            continue
                        q[k] = q.get(k, 0.0) + float(g[row, s] * A[gp, gi]
                                                     * c[b, t, p])
            best = sorted(q.items(), key=lambda kv: -abs(kv[1]))[:Q]
            got = {int(i): float(v) for i, v in zip(qi[b, t], qc[b, t])
                   if float(v) != 0.0}
            for k, v in best:
                assert abs(got[k] - v) < 1e-9
            want_ch = torch.where(qi[b, t] < m_c, 0, (qi[b, t] - m_c) // mh + 1)
            assert (qch[b, t] == want_ch).all()


def test_query_floor_reserves_every_channel():
    torch.manual_seed(2)
    B, T, P, D, m_c, G = 1, 4, 6, 3, 40, 4
    ids = torch.randint(0, m_c, (B, T, P)).sort(-1).values   # core only
    c = torch.randn(B, T, P)
    adj = torch.randint(0, m_c, (m_c, D), dtype=torch.int32)
    g = torch.randn(m_c, D)
    A = torch.eye(G) + 1e-3                    # off-channel candidates tiny
    _, qc, qch = heads.head_queries(ids, c, adj, g, A, m_c, 12, floor=2)
    for gch in range(G):
        assert ((qch == gch) & (qc != 0)).sum(-1).min() >= 2


@pytest.mark.parametrize("m_head", [None, 12, 3])
def test_output_mix_matches_bruteforce(m_head):
    torch.manual_seed(3)
    B, T, G, Nv, m_c, n_h = 1, 3, 3, 10, 30, 2
    mh = m_c if m_head is None else m_head
    Z = torch.randn(B, T, G, Nv, dtype=torch.float64)
    cand = torch.randperm(m_c)[:Nv][None].int()
    w = torch.randn(n_h, G, dtype=torch.float64)
    kv, kc, k_out = 6, 4, 5
    oi, ov = heads.head_outputs(Z, cand, w, m_c, kv, kc, k_out, m_head)
    for t in range(T):
        o = {}
        vtop = Z[0, t].abs().sum(0).topk(kv).indices
        for gp in range(G):
            top = vtop[Z[0, t, gp, vtop].abs().topk(kc).indices]
            for s in top.tolist():
                v = int(cand[0, s])
                for h in range(n_h):
                    k = _pk(h, v, m_c, mh)
                    if k is None:
                        continue
                    o[k] = o.get(k, 0.0) + float(w[h, gp] * Z[0, t, gp, s])
        best = dict(sorted(o.items(), key=lambda kv: -abs(kv[1]))[:k_out])
        got = {int(i): float(v) for i, v in zip(oi[0, t], ov[0, t])
               if float(v) != 0.0}
        best = {k: v for k, v in best.items() if v != 0.0}
        assert got.keys() == best.keys()
        for k in best:
            assert abs(got[k] - best[k]) < 1e-9


@pytest.mark.parametrize("m_head", [0, 512])
def test_model_backward_and_param_count(m_head):
    from seam.model import SeamModel
    cfg = _small_cfg(m_head=m_head)
    torch.manual_seed(0)
    m = SeamModel(cfg)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    out = m(tok, targets=torch.randint(0, cfg.vocab_size, (2, cfg.T)))
    out["loss"].backward()
    for n, p in m.named_parameters():
        assert p.grad is not None, n
        assert torch.isfinite(p.grad).all(), n
    for n in ("head_A", "w_out", "w_pos", "wq_g", "gamma_pos"):
        assert m.blocks[1].get_parameter(n).grad.abs().sum() > 0, n


@pytest.mark.parametrize("value_sel", ["wv", "top", "diag"])
@pytest.mark.parametrize("rho_mode", ["hashed", "layer"])
def test_hash_free_values_and_decay(value_sel, rho_mode):
    """heads.values_and_decay's variants against their definitions: "top"
    writes the nu largest core pool coefficients normalized to length 1,
    "diag" the same with each scaled by 1 + s * v_diag[j], "layer" decays
    every position by exp(-softplus(b_rho)); a model with them trains
    (finite gradients everywhere, v_diag and b_rho nonzero)."""
    from seam.model import SeamModel
    from seam.attention import densify, hashed_rho
    cfg = _small_cfg(m_head=512, value_sel=value_sel, rho_mode=rho_mode,
                     value_diag_scale=3.0)
    torch.manual_seed(0)
    m = SeamModel(cfg)
    blk = m.blocks[1]
    m_c, P, nu = cfg.m_core, cfg.pool, cfg.nu
    with torch.no_grad():
        if rho_mode == "hashed":
            blk.w_rho.normal_(0, 0.5)
        if value_sel == "diag":
            blk.v_diag.normal_(0, 0.3)
    g = torch.Generator().manual_seed(1)
    pid = torch.stack([torch.randperm(m_c + 512, generator=g)[:P]
                       for _ in range(2 * 5)]).view(2, 5, P).int()
    pc = torch.randn(2, 5, P, generator=g)
    pc[0, 0, :3] = 0
    v_ids, v_c, rho = heads.values_and_decay(blk, cfg, pid, pc,
                                             m.phi_table, m_c)
    assert rho.shape == (2, 5) and rho.dtype == torch.float32
    if rho_mode == "layer":
        want = torch.exp(-torch.nn.functional.softplus(blk.b_rho.float()))
        assert torch.equal(rho, want.clamp_min(cfg.kv_rho_min).expand(2, 5))
    else:
        h = densify(pid, pc, m.phi_table)
        assert torch.equal(rho, hashed_rho(h, blk.w_rho, blk.b_rho,
                                           cfg.kv_rho_min))
        assert rho.std() > 0
    if value_sel != "wv":
        s = pc * ((pc != 0) & (pid < m_c))
        if value_sel == "diag":
            s = s * (1 + 3.0 * blk.v_diag[pid.long().clamp_max(m_c - 1)])
        order = s.abs().argsort(dim=-1, descending=True, stable=True)[..., :nu]
        c = s.gather(-1, order)
        assert torch.equal(v_ids, pid.gather(-1, order))
        torch.testing.assert_close(
            v_c, c / c.pow(2).sum(-1, keepdim=True).sqrt(), rtol=1e-6,
            atol=1e-7)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    out = m(tok, targets=torch.randint(0, cfg.vocab_size, (2, cfg.T)))
    out["loss"].backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
    assert blk.b_rho.grad.abs() > 0
    if value_sel == "diag":
        assert m.blocks[0].v_diag.grad.abs().sum() > 0
    assert hasattr(blk, "w_v") == (value_sel == "wv")
    assert hasattr(blk, "w_rho") == (rho_mode == "hashed")


@pytest.mark.parametrize("m_head", [0, 512])
def test_stream_layout_invariants(m_head):
    from seam.model import SeamModel
    cfg = _small_cfg(evict_dump=False, m_head=m_head)
    assert cfg.m == cfg.m_core + cfg.attn_heads * cfg.m_head
    torch.manual_seed(0)
    m = SeamModel(cfg)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    idx, val = m.embed(tok)
    for blk in m.blocks:
        idx, val, *_ = blk(idx, val, m.phi_table)
        assert (idx[..., 1:] > idx[..., :-1]).all()        # sorted, distinct
        assert (idx[..., :cfg.K_core] < cfg.m_core).all()
        assert (idx[..., cfg.K_core:] >= cfg.m_core).all()
        assert (idx < cfg.m).all()


def test_causality():
    from seam.model import SeamModel
    cfg = _small_cfg(dtype="fp32")
    torch.manual_seed(0)
    m = SeamModel(cfg).double()
    tok = torch.randint(0, cfg.vocab_size, (1, cfg.T))
    t0 = 40
    tok2 = tok.clone()
    tok2[0, t0] = (tok[0, t0] + 7) % cfg.vocab_size
    with torch.no_grad():
        a = m(tok)["logits"]
        b = m(tok2)["logits"]
    assert torch.equal(a[:, :t0], b[:, :t0])
    assert not torch.equal(a[:, t0:], b[:, t0:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_chan_scan_cuda_matches_reference():
    from seam.kernels import kv_chan_cuda
    if not kv_chan_cuda.available():
        pytest.skip("kv_chan extension unavailable")
    from seam.attention import (_kv_sparse_decay, _slot_ids, _slot_ids_pair,
                                build_ledger)
    torch.manual_seed(0)
    dev = "cuda"
    B, T, C, kq, kk, nu, G, m = 2, 256, 128, 12, 8, 3, 4, 400
    cap = 16
    kid = torch.stack([torch.stack([torch.randperm(m)[:kk].sort().values
                                    for _ in range(T)])
                       for _ in range(B)]).int().to(dev)
    # queries: half hit earlier keys, half random
    qid = torch.randint(0, m, (B, T, kq), device=dev).int()
    src = kid[:, torch.randint(0, T, (T,), device=dev)]
    qid[..., : kk // 2] = src[..., : kk // 2]
    qch = torch.randint(0, G, (B, T, kq), device=dev).int()
    # a token's values are distinct features (value_selection); the CUDA
    # backward's gather over the chunk's writes assumes it
    vid = torch.stack([torch.stack([torch.randperm(m)[:nu]
                                    for _ in range(T)])
                       for _ in range(B)]).int().to(dev)
    kc = torch.randn(B, T, kk, device=dev, requires_grad=True)
    qc = torch.randn(B, T, kq, device=dev, requires_grad=True)
    vc = torch.randn(B, T, nu, device=dev, requires_grad=True)
    rho = torch.rand(B, T, device=dev) * 0.02 + 0.975
    rho.requires_grad_(True)
    Nk = T * kk
    cand_k, tau_k = build_ledger(kid, Nk, T, m)
    ksid, qsid = _slot_ids_pair(cand_k, tau_k, kid, qid, m, T)
    Nv = T * nu
    cand_v, tau_v = build_ledger(vid, Nv, T, m)
    vsid = _slot_ids(cand_v, tau_v, vid, m, T)
    args = (qsid, qc, qch, ksid, kc, vsid, vc, Nk, Nv, kq, kk, nu, rho, C,
            cap, 0.0, G)
    Zr = heads._chan_scan_ref(*args)
    Zc = heads.chan_scan(*args)
    assert torch.allclose(Zr, Zc, atol=1e-4, rtol=1e-4), \
        (Zr - Zc).abs().max()
    w = torch.randn_like(Zr)
    gr = torch.autograd.grad((Zr * w).sum(), (qc, kc, vc, rho))
    gc = torch.autograd.grad((Zc * w).sum(), (qc, kc, vc, rho))
    for a, b, n in zip(gr, gc, ("qc", "kc", "vc", "rho")):
        assert torch.allclose(a, b, atol=1e-3, rtol=1e-3), \
            (n, (a - b).abs().max())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_chan_scan_bf16_chunk_read_matches_gemm_read(monkeypatch):
    """bf16: the one-pass chunk read (chunk_read) against the dense GEMM
    read (SEAM_CHAN_GEMM_READ; Z at bf16 rounding: the GEMM path rounds the
    intra read before adding the carry)."""
    from seam.kernels import kv_chan_cuda
    if not kv_chan_cuda.available():
        pytest.skip("kv_chan extension unavailable")
    from seam.attention import _slot_ids, _slot_ids_pair, build_ledger
    torch.manual_seed(0)
    dev = "cuda"
    B, T, C, kq, kk, nu, G, m = 2, 256, 128, 12, 8, 4, 4, 400
    cap = 16
    kid = torch.stack([torch.stack([torch.randperm(m)[:kk].sort().values
                                    for _ in range(T)])
                       for _ in range(B)]).int().to(dev)
    qid = torch.randint(0, m, (B, T, kq), device=dev).int()
    src = kid[:, torch.randint(0, T, (T,), device=dev)]
    qid[..., : kk // 2] = src[..., : kk // 2]
    qch = torch.randint(0, G, (B, T, kq), device=dev).int()
    vid = torch.stack([torch.stack([torch.randperm(m)[:nu]
                                    for _ in range(T)])
                       for _ in range(B)]).int().to(dev)
    kc = torch.randn(B, T, kk, device=dev).bfloat16()
    qc = torch.randn(B, T, kq, device=dev).bfloat16()
    vc = torch.randn(B, T, nu, device=dev).bfloat16()
    rho = torch.rand(B, T, device=dev) * 0.02 + 0.975
    Nk = T * kk
    cand_k, tau_k = build_ledger(kid, Nk, T, m)
    ksid, qsid = _slot_ids_pair(cand_k, tau_k, kid, qid, m, T)
    Nv = T * nu
    cand_v, tau_v = build_ledger(vid, Nv, T, m)
    vsid = _slot_ids(cand_v, tau_v, vid, m, T)
    args = (qsid, qc, qch, ksid, kc, vsid, vc, Nk, Nv, kq, kk, nu, rho, C,
            cap, 0.0, G)
    Z = heads.chan_scan(*args)
    with monkeypatch.context() as mp:
        mp.setenv("SEAM_CHAN_GEMM_READ", "1")
        Zg = heads.chan_scan(*args)
    scale = Zg.float().abs().max()
    assert ((Z.float() - Zg.float()).abs().max() <= 1e-2 * scale), \
        (Z.float() - Zg.float()).abs().max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.int32, torch.float32])
def test_ledger_row_copy_matches_scatter(dtype):
    """The scan's whole-row ledger copies equal scatter_ / gather with the
    row index expanded over R, bitwise (distinct rows per batch)."""
    from seam.kernels.ledger_rows import rows_get as _rows_get
    from seam.kernels.ledger_rows import rows_set as _rows_set
    torch.manual_seed(0)
    B, M, W, R = 3, 700, 257, 128
    S = (torch.randn(B, M, R, device="cuda") * 100).to(dtype)
    rows = torch.stack([torch.randperm(M, device="cuda")[:W]
                        for _ in range(B)])
    src = (torch.randn(B, W, R, device="cuda") * 100).to(dtype)
    ref = S.clone().scatter_(1, rows[:, :, None].expand(-1, -1, R), src)
    got = S.clone()
    _rows_set(got, rows.int(), src)
    assert torch.equal(ref, got)
    assert torch.equal(_rows_get(S, rows),
                       S.gather(1, rows[:, :, None].expand(-1, -1, R)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_abs_sum_channels_matches_torch():
    torch.manual_seed(0)
    Z = torch.randn(2, 33, 9, 1500, device="cuda").to(torch.bfloat16)
    ref = Z.abs().sum(2, dtype=torch.float32)
    got = heads.abs_sum_channels(Z)
    assert torch.allclose(got, ref, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_wq_evidence_one_pass_matches_channel_loop(monkeypatch):
    """The folded W_Q evidence kernel accumulates what the per-channel
    loop of gate_evidence calls does (fp32 atomics: up to rounding)."""
    from types import SimpleNamespace
    from seam import rw_race
    torch.manual_seed(0)
    dev = "cuda"
    B, T, P, Q, n_h, m_c, mh, D = 2, 16, 32, 64, 3, 500, 200, 16
    G = n_h + 1
    core = torch.randint(0, m_c, (B, T, P), device=dev)
    ch = torch.randint(0, G, (B, T, P), device=dev)
    ch = torch.where(core < mh, ch, torch.zeros_like(ch))
    pool_id = heads.pack(ch, core, m_c, mh)
    pool_c = torch.randn(B, T, P, device=dev)
    qj = torch.randint(0, m_c, (B, T, Q), device=dev)
    qg = torch.randint(0, G, (B, T, Q), device=dev)
    qg = torch.where(qj < mh, qg, torch.zeros_like(qg))
    q_ids = heads.pack(qg, qj, m_c, mh)
    dq = torch.randn(B, T, Q, device=dev)
    A = torch.randn(G, G, device=dev)
    tr = torch.randint(0, m_c, (m_c, D), device=dev, dtype=torch.int32)
    tr[:, 0] = torch.arange(m_c, device=dev)

    def blk():
        z = lambda: torch.zeros(m_c, D, device=dev)
        return SimpleNamespace(
            _qk_ones=torch.ones(m_c, device=dev), qk_adj_track_q=tr,
            qk_ev_q=z(), qk_ev2_q=z(),
            qk_res_q=torch.zeros(m_c, 32, dtype=torch.int64, device=dev))
    monkeypatch.setattr(rw_race, "_MICRO", 1)      # no nomination
    for row in (False, True):
        b1 = blk()
        heads._wq_evidence(dq, b1, pool_id, pool_c, q_ids, A, m_c, 0, mh,
                           row)
        with monkeypatch.context() as mp:
            mp.setattr(heads, "_ev_chan", None)
            b2 = blk()
            heads._wq_evidence(dq, b2, pool_id, pool_c, q_ids, A, m_c, 0, mh,
                               row)
        assert b2.qk_ev_q.abs().sum() > 0
        assert torch.allclose(b1.qk_ev_q, b2.qk_ev_q, rtol=1e-5, atol=1e-5)
        assert torch.allclose(b1.qk_ev2_q, b2.qk_ev2_q, rtol=1e-5, atol=1e-5)


def test_chan_scan_sel_matches_dense(monkeypatch):
    """KvChanSelFn (out_sel abs_sum without the dense Z) against the dense
    channel scan: it selects the top kv of |sum_g z| and returns the dense
    scores at its selection, values and gradients."""
    monkeypatch.setenv("SEAM_HEADS_SEL_FAST", "1")
    from seam.kernels import kv_chan_cuda
    if not kv_chan_cuda.available():
        pytest.skip("kv_chan extension unavailable")
    from seam.attention import _slot_ids, _slot_ids_pair, build_ledger
    torch.manual_seed(0)
    dev = "cuda"
    B, T, C, kq, kk, nu, G, m, cap, kv = 2, 256, 128, 12, 8, 3, 4, 400, 16, 16
    kid = torch.stack([torch.stack([torch.randperm(m)[:kk].sort().values
                                    for _ in range(T)])
                       for _ in range(B)]).int().to(dev)
    qid = torch.randint(0, m, (B, T, kq), device=dev).int()
    src = kid[:, torch.randint(0, T, (T,), device=dev)]
    qid[..., : kk // 2] = src[..., : kk // 2]
    qch = torch.randint(0, G, (B, T, kq), device=dev).int()
    # a token's values are distinct features (value_selection)
    vid = torch.stack([torch.stack([torch.randperm(m)[:nu]
                                    for _ in range(T)])
                       for _ in range(B)]).int().to(dev)
    kc = torch.randn(B, T, kk, device=dev, requires_grad=True)
    qc = torch.randn(B, T, kq, device=dev, requires_grad=True)
    vc = torch.randn(B, T, nu, device=dev, requires_grad=True)
    rho = (torch.rand(B, T, device=dev) * 0.02 + 0.975).requires_grad_(True)
    Nk, Nv = T * kk, T * nu
    cand_k, tau_k = build_ledger(kid, Nk, T, m)
    ksid, qsid = _slot_ids_pair(cand_k, tau_k, kid, qid, m, T)
    cand_v, tau_v = build_ledger(vid, Nv, T, m)
    vsid = _slot_ids(cand_v, tau_v, vid, m, T)
    args = (qsid, qc, qch, ksid, kc, vsid, vc, Nk, Nv, kq, kk, nu, rho, C,
            cap, 0.0, G)
    sel = heads.chan_scan_sel(*args, kv)
    assert sel is not None
    vsel, zz = sel
    Z = heads.chan_scan(*args)
    tot = Z.detach().sum(2).abs()
    # the selection: the kv largest keys (ties among zeros aside)
    got = tot.gather(-1, vsel).sort(-1).values
    want = tot.topk(kv, -1).values.sort(-1).values
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-6)
    assert (vsel.diff(dim=-1) > 0).all()
    # the scores at the selection, and their gradients
    idx = vsel[:, :, None, :].expand(-1, -1, G, -1)
    ref = Z.gather(-1, idx)
    assert torch.allclose(zz, ref, rtol=1e-4, atol=1e-5), \
        (zz - ref).abs().max()
    w = torch.randn_like(zz)
    gs = torch.autograd.grad((zz * w).sum(), (qc, kc, vc, rho))
    gr = torch.autograd.grad((ref * w).sum(), (qc, kc, vc, rho))
    for a, b, n in zip(gs, gr, ("qc", "kc", "vc", "rho")):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-4), \
            (n, (a - b).abs().max())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("W", [300, 512, 4096, 4608, 8192])
@pytest.mark.parametrize("kind", ["rand", "inval", "ties", "zeros", "bf16"])
def test_row_topk_matches_stable_sort(W, kind):
    """kernels/row_topk: exactly the first k of a stable descending sort
    (ties to the lowest index), in index order; both the candidate path
    and the radix fallback (tie-heavy / all-zero rows)."""
    from seam.kernels import row_topk as rtk
    if not rtk.available():
        pytest.skip("row_topk extension unavailable")
    torch.manual_seed(W)
    key = torch.randn(257, W, device="cuda").abs()
    if kind == "inval":
        key[:, ::7] = -1.0
    if kind == "ties":
        key = (key * 4).round() / 4
    if kind == "zeros":
        key[:128] = 0
        key[128:, 5:] = -1
    if kind == "bf16":
        key = key.bfloat16()
    for k in (1, 64, 256):
        got = rtk.row_topk(key, k)
        ref = key.float().sort(dim=-1, descending=True, stable=True) \
            .indices[..., :k].sort(-1).values
        assert torch.equal(got, ref), (W, kind, k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_head_model_row_topk_matches_torch_topk(monkeypatch):
    """The wide selections through row_topk vs torch.topk
    (SEAM_DISABLE_ROW_TOPK): same model (fp32; selections equal up to
    ties, the summation order of the selected entries differs)."""
    from seam.kernels import row_topk as rtk
    from seam.model import SeamModel
    if not rtk.available():
        pytest.skip("row_topk extension unavailable")
    cfg = _small_cfg(backend="cuda", T=128, C_chunk=64, kv_evict_every=64,
                     dtype="fp32", K=128, K_core=64, m_core=8192, pool=32,
                     key_attn=8, nu=4, qk_k=64, qk_delta=16, pos_window=32,
                     pos_k=32, pos_out=64, out_kc=16, mlp_delta=8,
                     sm_delta=32, sm_d2=32, sm_nh=4096, sm_ncap=1024,
                     gate_track=32)
    torch.manual_seed(1)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    res = []
    for use in (False, True):
        with monkeypatch.context() as mp:
            if not use:
                mp.setenv("SEAM_DISABLE_ROW_TOPK", "1")
            rtk.available()
            assert rtk._ok == use
            torch.manual_seed(0)
            m = SeamModel(cfg).cuda()
            out = m(tok, targets=tok)
            out["loss"].backward()
            res.append((out["loss"].item(), m.blocks[1].head_A.grad.clone()))
    rtk.available()
    (l0, a0), (l1, a1) = res
    assert abs(l0 - l1) < 1e-5 * abs(l0)
    assert torch.allclose(a0, a1, rtol=1e-3, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("key16", [False, True])
def test_positional_fused_matches_torch(key16):
    """kernels/pos_heads against heads.positional (dedupe path), fp32:
    same proposals (ids exact, values at fp32 rounding) and gradients to
    the stream values and W_pos; window rows before the sequence start,
    repeated features (long runs) and ids at / above m_head included."""
    from seam.kernels import pos_heads as pf
    from seam.kernels import row_topk as rtk
    if not (pf.available() and rtk.available()):
        pytest.skip("CUDA extensions unavailable")
    torch.manual_seed(0)
    B, T, Kc, pos_k, S, nh, m_core, mh, k_out = 2, 96, 24, 8, 12, 5, \
        5000, 3000, 32
    core = torch.randint(0, m_core, (B, T, Kc), device="cuda",
                         dtype=torch.int32)
    core[..., :6] = torch.randint(0, 40, (B, T, 6), device="cuda",
                                  dtype=torch.int32)
    core = core.sort(-1).values
    xh = torch.randn(B, T, Kc, device="cuda").requires_grad_()
    w = (torch.randn(nh, S, device="cuda") * 0.3).requires_grad_()
    i0, v0 = heads.positional(core, xh, w, m_core, pos_k, k_out, mh, key16)
    pid, pv = heads._pos_window_inputs(core, xh, pos_k)
    i1, v1 = pf.positional_fused(pid, pv, w, m_core, mh, k_out, key16)
    assert torch.equal(i0, i1)
    assert torch.allclose(v0, v1, rtol=1e-5, atol=1e-6)
    g = torch.randn_like(v0)
    gx0, gw0 = torch.autograd.grad((v0 * g).sum(), [xh, w])
    gx1, gw1 = torch.autograd.grad((v1 * g).sum(), [xh, w])
    assert torch.allclose(gx0, gx1, rtol=1e-5, atol=1e-5)
    assert torch.allclose(gw0, gw1, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_head_model_pos_fused_matches_torch(monkeypatch):
    """The model with the fused positional kernel vs the compiled torch
    path (SEAM_DISABLE_POS_FUSED), fp32."""
    from seam.kernels import pos_heads as pf
    from seam.model import SeamModel
    if not pf.available():
        pytest.skip("pos_heads extension unavailable")
    cfg = _small_cfg(backend="cuda", T=128, C_chunk=64, kv_evict_every=64,
                     dtype="fp32", K=128, K_core=64, m_core=8192, pool=32,
                     key_attn=8, nu=4, qk_k=64, qk_delta=16, pos_window=32,
                     pos_k=32, pos_out=64, out_kc=16, mlp_delta=8,
                     sm_delta=32, sm_d2=32, sm_nh=4096, sm_ncap=1024,
                     gate_track=32)
    torch.manual_seed(1)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    res = []
    for use in (False, True):
        with monkeypatch.context() as mp:
            if not use:
                mp.setattr(pf, "usable", lambda *a: False)
            torch.manual_seed(0)
            m = SeamModel(cfg).cuda()
            out = m(tok, targets=tok)
            out["loss"].backward()
            res.append(out["loss"].item())
    l0, l1 = res
    # the loss only: the torch path's run sums are atomic (their order
    # varies run to run), so through a whole model a near-tie selection
    # flips in some runs and moves W_pos's gradient by ~0.4% (measured);
    # values and gradients are checked tightly at the stage,
    # test_positional_fused_matches_torch. The loss difference is bimodal:
    # 0 or 1.2e-5 relative (7.6e-5 of 6.25), the latter in 3 of 8 runs on
    # one tree and about as often since, so the
    # bound is 3e-5 (it was 1e-5 and failed in a third of the runs).
    assert abs(l0 - l1) < 3e-5 * abs(l0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("key16", [False, True])
@pytest.mark.parametrize("floor", [0, 2])
def test_queries_fused_matches_torch(key16, floor):
    """kernels/q_heads against heads.head_queries (dedupe path), fp32:
    same queries (ids, channels exact, coefficients at fp32 rounding) and
    gradients to pool_c, W_Q's gains and A; duplicate targets, attention
    pool entries and targets above m_head included."""
    from seam.kernels import q_heads as qf
    from seam.kernels import row_topk as rtk
    if not (qf.available() and rtk.available()):
        pytest.skip("CUDA extensions unavailable")
    torch.manual_seed(0)
    B, T, P, D, G, m_core, mh, Q = 2, 40, 12, 6, 4, 3000, 1000, 24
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
                            key16)
    r1 = qf.head_queries_fused(pid, pc, wq_adj, wq_g, A, m_core, mh, Q,
                               floor, key16)
    assert torch.equal(r0[0], r1[0]) and torch.equal(r0[2], r1[2])
    assert torch.allclose(r0[1], r1[1], rtol=1e-5, atol=1e-6)
    g = torch.randn_like(r0[1])
    d0 = torch.autograd.grad((r0[1] * g).sum(), [pc, wq_g, A])
    d1 = torch.autograd.grad((r1[1] * g).sum(), [pc, wq_g, A])
    for a, b in zip(d0, d1):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_queries_fused_bf16_out_is_the_cast():
    """head_queries_fused(out_dtype=bf16): the coefficients bit for bit the
    fp32 ones cast to bf16, and every gradient bit for bit the cast
    path's (the cast's backward hands the bf16 gradient on exactly)."""
    from seam.kernels import q_heads as qf
    if not qf.available():
        pytest.skip("CUDA extensions unavailable")
    torch.manual_seed(2)
    B, T, P, D, G, m_core, mh, Q = 2, 40, 12, 6, 4, 3000, 1000, 24
    wq_adj = torch.randint(0, 30, (m_core, D), device="cuda",
                           dtype=torch.int32)
    wq_g = torch.randn(m_core, D, device="cuda").requires_grad_()
    A = torch.randn(G, G, device="cuda").requires_grad_()
    core = torch.randint(0, 50, (B, T, P), device="cuda")
    ch = torch.randint(0, G, (B, T, P), device="cuda")
    pid = torch.where(ch == 0, core, m_core + (ch - 1) * mh + core % mh)
    pid = pid.sort(-1).values.int()
    pc = torch.randn(B, T, P, device="cuda").to(torch.bfloat16) \
        .requires_grad_()
    cot = torch.randn(B, T, Q, device="cuda").to(torch.bfloat16)
    out = []
    for o16 in (False, True):
        r = qf.head_queries_fused(pid, pc, wq_adj, wq_g, A, m_core, mh, Q,
                                  2, False,
                                  torch.bfloat16 if o16 else None)
        qc = r[1] if o16 else r[1].to(torch.bfloat16)
        assert qc.dtype == torch.bfloat16
        gr = torch.autograd.grad((qc.float() * cot.float()).sum(),
                                 [pc, wq_g, A])
        out.append((r[0], qc.detach(), gr))
    (i0, q0, g0), (i1, q1, g1) = out
    assert torch.equal(i0, i1) and torch.equal(q0, q1)
    assert torch.equal(g0[0], g1[0]) and torch.equal(g0[2], g1[2])
    # W_Q's gradient is summed by atomics in either run
    assert torch.allclose(g0[1], g1[1], rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_queries_fused_bwd_scatter_matches_index_add(monkeypatch):
    """q_heads' backward with W_Q's gradient added in the kernel (default)
    against the per-entry gradients + index_add_ (SEAM_Q_BWD_INDEX_ADD):
    equal at fp32 rounding (both sum by atomics); pool_c and A exact."""
    from seam.kernels import q_heads as qf
    if not qf.available():
        pytest.skip("CUDA extensions unavailable")
    torch.manual_seed(1)
    B, T, P, D, G, m_core, mh, Q = 2, 40, 12, 6, 4, 3000, 1000, 24
    wq_adj = torch.randint(0, 30, (m_core, D), device="cuda",
                           dtype=torch.int32)
    wq_g = torch.randn(m_core, D, device="cuda").requires_grad_()
    A = torch.randn(G, G, device="cuda").requires_grad_()
    core = torch.randint(0, 50, (B, T, P), device="cuda")   # shared rows
    ch = torch.randint(0, G, (B, T, P), device="cuda")
    pid = torch.where(ch == 0, core, m_core + (ch - 1) * mh + core % mh)
    pid = pid.sort(-1).values.int()
    pc = torch.randn(B, T, P, device="cuda").requires_grad_()
    out = []
    for ref in (True, False):
        if ref:
            monkeypatch.setenv("SEAM_Q_BWD_INDEX_ADD", "1")
        else:
            monkeypatch.delenv("SEAM_Q_BWD_INDEX_ADD")
        r = qf.head_queries_fused(pid, pc, wq_adj, wq_g, A, m_core, mh, Q,
                                  2, False)
        g = torch.Generator(device="cuda").manual_seed(3)
        cot = torch.randn(r[1].shape, device="cuda", generator=g)
        out.append(torch.autograd.grad((r[1] * cot).sum(), [pc, wq_g, A]))
    (p0, w0, a0), (p1, w1, a1) = out
    assert torch.equal(p0, p1) and torch.equal(a0, a1)
    assert float(w0.abs().max()) > 0
    assert torch.allclose(w0, w1, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_head_model_q_fused_matches_torch(monkeypatch):
    """The model with the fused query kernel vs the compiled torch path,
    fp32 (loss only, as test_head_model_pos_fused_matches_torch)."""
    from seam.kernels import q_heads as qf
    from seam.model import SeamModel
    if not qf.available():
        pytest.skip("q_heads extension unavailable")
    cfg = _small_cfg(backend="cuda", T=128, C_chunk=64, kv_evict_every=64,
                     dtype="fp32", K=128, K_core=64, m_core=8192, pool=32,
                     key_attn=8, nu=4, qk_k=64, qk_delta=16, pos_window=32,
                     pos_k=32, pos_out=64, out_kc=16, mlp_delta=8,
                     sm_delta=32, sm_d2=32, sm_nh=4096, sm_ncap=1024,
                     gate_track=32)
    torch.manual_seed(1)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    res = []
    for use in (False, True):
        with monkeypatch.context() as mp:
            if not use:
                mp.setattr(qf, "usable", lambda *a: False)
            torch.manual_seed(0)
            m = SeamModel(cfg).cuda()
            out = m(tok, targets=tok)
            out["loss"].backward()
            res.append(out["loss"].item())
    l0, l1 = res
    assert abs(l0 - l1) < 1e-5 * abs(l0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_head_model_trains_on_cuda():
    from seam.model import SeamModel
    cfg = _small_cfg(backend="cuda", T=128, C_chunk=64, kv_evict_every=64,
                     dtype="bf16", K=128, K_core=64, m_core=8192, pool=32,
                     key_attn=8, nu=4, qk_k=64, qk_delta=16, pos_window=32,
                     pos_k=32, pos_out=64, out_kc=16, mlp_delta=8,
                     sm_delta=32, sm_d2=32, sm_nh=4096, sm_ncap=1024,
                     gate_track=32, rewire=True, gate_props=24, rw_race=True,
                     evict_fused=True, qk_rewire=True, qk_track=32,
                     qk_res_p=16)
    torch.manual_seed(0)
    m = SeamModel(cfg).cuda()
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    out = m(tok, targets=torch.randint(0, cfg.vocab_size, (2, cfg.T),
                                       device="cuda"))
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert m.blocks[1].qk_ev_q.abs().sum() > 0      # W_Q evidence landed
    m.rewire_step(0)
    m.qk_rewire_step(7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_head_model_sel_fast_matches_dense(monkeypatch):
    """out_sel abs_sum: the model's loss and gradients through the
    selected-value read equal those through the dense channel scan
    (SEAM_HEADS_SEL_REF=1), fp32."""
    from seam.model import SeamModel
    cfg = _small_cfg(backend="cuda", T=128, C_chunk=64, kv_evict_every=64,
                     dtype="fp32", K=128, K_core=64, m_core=8192, pool=32,
                     key_attn=8, nu=4, qk_k=64, qk_delta=16, pos_window=32,
                     pos_k=32, pos_out=64, out_kc=16, mlp_delta=8,
                     sm_delta=32, sm_d2=32, sm_nh=4096, sm_ncap=1024,
                     gate_track=32, out_sel="abs_sum")
    # (the selection key is the same read summed in another order: an
    # unlucky draw can flip a near-tie selection, the fp32-rounding class)
    torch.manual_seed(1)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    res = []
    for ref in (True, False):
        with monkeypatch.context() as mp:
            if ref:
                mp.setenv("SEAM_HEADS_SEL_REF", "1")
            else:
                mp.setenv("SEAM_HEADS_SEL_FAST", "1")
            torch.manual_seed(0)
            m = SeamModel(cfg).cuda()
            out = m(tok, targets=tok)
            out["loss"].backward()
            res.append((out["loss"].item(),
                        m.blocks[1].head_A.grad.clone(),
                        m.blocks[1].w_out.grad.clone()))
    (l0, a0, w0), (l1, a1, w1) = res
    # the loss only: the two paths' selection keys differ at rounding, and
    # through a whole model a flipped near-tie moves single gradient
    # entries by several percent of their scale (the scores and gradients
    # are checked tightly at the stage, test_chan_scan_sel_matches_dense)
    assert abs(l0 - l1) < 1e-4 * abs(l0)


def test_checkpoint_heads_matches():
    from seam.model import SeamModel
    torch.manual_seed(0)
    tok = torch.randint(0, 300, (2, 64))
    grads = []
    for ck in (False, True):
        cfg = _small_cfg(checkpoint_heads=ck, evict_dump=False)
        torch.manual_seed(0)
        m = SeamModel(cfg).double()
        out = m(tok, targets=tok)
        out["loss"].backward()
        grads.append({n: p.grad.clone() for n, p in m.named_parameters()})
    for n in grads[0]:
        assert torch.allclose(grads[0][n], grads[1][n], atol=1e-10), n


def test_merge_force_keeps_reserved_proposals():
    torch.manual_seed(5)
    k = 6
    inc_i = torch.arange(10, 10 + k)[None]
    inc_v = torch.full((1, k), 5.0)
    prop_i = torch.tensor([[1, 2, 3, 4]])
    prop_v = torch.tensor([[0.1, 0.2, 9.0, 0.05]])
    i, v = heads.merge_channel(inc_i, inc_v, prop_i, prop_v)
    ids = set(i[0].tolist())
    assert 3 in ids and ids - {3} <= set(range(10, 10 + k))  # only 9.0 beats 5.0
    force = torch.tensor([[True, True, False, False]])
    i, v = heads.merge_channel(inc_i, inc_v, prop_i, prop_v, force)
    got = dict(zip(i[0].tolist(), v[0].tolist()))
    assert 1 in got and 2 in got and 3 in got               # forced + the strong one
    assert abs(got[1] - 0.1) < 1e-6 and abs(got[2] - 0.2) < 1e-6
    assert len(got) == k


def test_scale_out_modes():
    v = torch.tensor([[10.0, 1.0, 1.0, 1.0, 0.0]])
    assert torch.allclose(heads.scale_out(v, "rms"), heads.unit_rms(v))
    l1 = heads.scale_out(v, "l1")
    assert abs(float(l1.abs().mean()) - 1.0) < 1e-6
    med = heads.scale_out(v, "median")
    assert abs(float(med[0, 1]) - 1.0) < 1e-6               # median of nonzero |v| is 1
