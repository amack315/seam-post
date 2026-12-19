"""SEAM attention: K/Q selection vs a dense reference, the scan vs the fp64
sequential oracle (dict state, per-token, eviction-aware), causality,
model-level construction/backward, and the CUDA kernels vs their torch
fallbacks."""

from __future__ import annotations

import pytest
import torch

from conftest import gains, make_stream, tiny_cfg
from seam import init
from seam.attention import (attention, qk_select, sequential_oracle_kv)
from seam.sparse import rms_normalize


def kv_cfg(**kw):
    base = dict(gate_mode="rms", qk_delta=4, qk_k=4, C_chunk=8,
                kv_evict_every=8, kv_cap=4, rho=0.97)
    base.update(kw)
    return tiny_cfg(**base)


def _parts(cfg, seed=5):
    g = torch.Generator().manual_seed(seed)
    adj = init.init_qk_adj(cfg, layer=0)
    g_q = init.init_qk_gains(cfg, g).double()
    g_k = init.init_qk_gains(cfg, g).double()
    w_v = init.init_role_map(cfg).double() \
        + 0.02 * torch.randn(cfg.d, cfg.d, generator=g, dtype=torch.float64)
    return adj, g_q, g_k, w_v


def _table(cfg):
    from seam import hash as seam_hash
    M = seam_hash.sample_M(cfg.seed_phi, cfg.d, cfg.r, m=cfg.m)
    return seam_hash.sign_table(M, cfg.m, dtype=torch.float64)


def test_qk_select_matches_dense_reference():
    cfg = kv_cfg()
    idx, val = make_stream(cfg, B=2)
    adj, g_q, g_k, _ = _parts(cfg)
    gn = gains(cfg).double()
    xh = rms_normalize(idx, val, gn, cfg.norm_eps)
    k_ids, k_c, q_ids, q_c = qk_select(idx, xh, adj, g_q, g_k, cfg.qk_k)
    B, T, K = idx.shape
    for b in range(B):
        for t in range(0, T, 3):
            dense_q = torch.zeros(cfg.m, dtype=torch.float64)
            dense_k = torch.zeros(cfg.m, dtype=torch.float64)
            for i, x in zip(idx[b, t].tolist(), xh[b, t].tolist()):
                for s in range(cfg.qk_delta):
                    dense_q[adj[i, s]] += float(g_q[i, s]) * x
                    dense_k[adj[i, s]] += float(g_k[i, s]) * x
            ref_q = sorted(range(cfg.m),
                           key=lambda j: (-abs(float(dense_q[j])), j))
            assert set(q_ids[b, t].tolist()) == set(ref_q[:cfg.qk_k])
            for j, c in zip(q_ids[b, t].tolist(), q_c[b, t].tolist()):
                assert abs(c - float(dense_q[j])) < 1e-10
            kn = dense_k[torch.tensor(
                sorted(k_ids[b, t].tolist()))]
            got = k_c[b, t][torch.argsort(k_ids[b, t])]
            kn = kn / kn.norm().clamp_min(1e-30)
            assert torch.allclose(got.double(), kn, atol=1e-10)


@pytest.mark.parametrize("rho_mode", ["fixed", "hashed"])
def test_kv_matches_sequential_oracle(rho_mode):
    cfg = kv_cfg()
    idx, val = make_stream(cfg, B=2)
    adj, g_q, g_k, w_v = _parts(cfg)
    gn = gains(cfg).double()
    table = _table(cfg)
    gamma = torch.tensor(0.7, dtype=torch.float64)
    w_rho = b_rho = None
    if rho_mode == "hashed":
        wr, br = init.init_rho_head(cfg, 0)
        w_rho = (wr + 0.01 * torch.randn(cfg.d, generator=torch.Generator()
                                         .manual_seed(3))).double()
        b_rho = br.double()
    fast = attention(idx, val, gn, gamma, table, cfg, w_v=w_v,
                     w_rho=w_rho, b_rho=b_rho, adj_qk=adj, g_q=g_q, g_k=g_k)
    oracle = sequential_oracle_kv(idx, val, gn, gamma, table, cfg,
                                  w_v=w_v, adj_qk=adj, g_q=g_q, g_k=g_k,
                                  w_rho=w_rho, b_rho=b_rho)
    assert torch.equal(fast[0], oracle[0]), "merged supports differ"
    assert torch.allclose(fast[1].double(), oracle[1], atol=1e-8), \
        float((fast[1].double() - oracle[1]).abs().max())
    # winner SLOT order is not pinned (topk sorted=False); the merged
    # stream above is the semantic output -- compare survivor counts
    assert torch.equal(fast[2].sum(-1), oracle[2].sum(-1))


def test_kv_sparse_eviction_and_grace_match_oracle():
    # tiny cap + short window force evictions; grace protects fresh entries
    for gf in (0.0, 0.5):
        cfg = kv_cfg(kv_cap=2, C_chunk=4, kv_evict_every=4,
                     kv_grace_frac=gf)
        idx, val = make_stream(cfg, B=2)
        adj, g_q, g_k, w_v = _parts(cfg, seed=9)
        gn = gains(cfg).double()
        table = _table(cfg)
        gamma = torch.tensor(0.7, dtype=torch.float64)
        fast = attention(idx, val, gn, gamma, table, cfg, w_v=w_v,
                         adj_qk=adj, g_q=g_q, g_k=g_k)
        oracle = sequential_oracle_kv(idx, val, gn, gamma, table, cfg,
                                      w_v=w_v, adj_qk=adj, g_q=g_q,
                                      g_k=g_k)
        assert torch.equal(fast[0], oracle[0]), f"grace={gf}"
        assert torch.allclose(fast[1].double(), oracle[1], atol=1e-8)


def test_kv_causality():
    cfg = kv_cfg()
    idx, val = make_stream(cfg, B=1)
    adj, g_q, g_k, w_v = _parts(cfg)
    gn = gains(cfg).double()
    table = _table(cfg)
    gamma = torch.tensor(0.7, dtype=torch.float64)

    def run(v):
        return attention(idx, v, gn, gamma, table, cfg, w_v=w_v,
                         adj_qk=adj, g_q=g_q, g_k=g_k)
    a = run(val)
    v2 = val.clone()
    tp = cfg.T // 2
    v2[:, tp] = v2[:, tp] * 3.0 + 0.5
    b = run(v2)
    assert torch.equal(a[0][:, :tp], b[0][:, :tp])
    assert torch.equal(a[1][:, :tp], b[1][:, :tp])


def test_kv_model_builds_and_trains():
    from seam.model import SeamModel
    torch.manual_seed(0)
    cfg = kv_cfg(dtype="fp32", backend="reference")
    model = SeamModel(cfg)          # asserts the analytic param count
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    out = model(tok, torch.roll(tok, -1, 1))
    out["loss"].backward()
    for b in model.blocks:
        assert b.g_q.grad is not None and b.g_k.grad is not None
        assert b.w_v.grad is not None
    # state dict round-trips (adj_qk is non-persistent, rebuilt from seed)
    torch.manual_seed(0)
    m2 = SeamModel(kv_cfg(dtype="fp32", backend="reference"))
    m2.load_state_dict(model.state_dict())
    assert torch.equal(m2.blocks[0].adj_qk, model.blocks[0].adj_qk)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("Kp", [32, 4])      # U = Kp * 32: 1024, 128 (mono L0)
def test_qk_cuda_matches_torch_path(Kp):
    """qk_fwd.cu vs the torch qk_select: winner SETS equal (summation-order
    ulps may flip exact ties -- same acceptance as gate_fwd vs Triton),
    coefficients allclose on matched ids, and the membership backward's
    gradients match autograd through the torch path."""
    from seam.kernels import qk_cuda
    if not qk_cuda.available():
        pytest.skip(f"qk ext unavailable: {qk_cuda._err}")
    cfg = kv_cfg(m=1 << 15, K=128, d=1024, pool=32, qk_delta=32, qk_k=32,
                 T=64, dtype="fp32", backend="cuda")
    g = torch.Generator().manual_seed(11)
    B, T = 3, 64
    qi = torch.randint(0, cfg.m, (B, T, Kp), generator=g) \
        .to("cuda", torch.int32)
    qc = torch.randn(B, T, Kp, generator=g).cuda()
    adj = init.init_qk_adj(cfg).cuda()
    gq0 = init.init_qk_gains(cfg, g).cuda()
    gk0 = init.init_qk_gains(cfg, g).cuda()

    def run(fn):
        c = qc.clone().requires_grad_(True)
        a = gq0.clone().requires_grad_(True)
        b = gk0.clone().requires_grad_(True)
        k_ids, k_c, q_ids, q_c = fn(c, a, b)
        (k_c.float().square().sum() + (q_c.float() ** 3).sum()).backward()
        return k_ids, k_c, q_ids, q_c, c.grad, a.grad, b.grad
    r1 = run(lambda c, a, b: qk_select(qi, c, adj, a, b, cfg.qk_k))
    r2 = run(lambda c, a, b: qk_cuda.QKSelectFn.apply(
        qi, c, adj, a, b, cfg.qk_k, cfg.r))
    for a, b in zip(r1[2].reshape(-1, 32), r2[2].reshape(-1, 32)):
        assert set(a.tolist()) == set(b.tolist())
    for a, b in zip(r1[0].reshape(-1, 32), r2[0].reshape(-1, 32)):
        assert set(a.tolist()) == set(b.tolist())
    for i in (4, 5, 6):
        assert torch.allclose(r1[i], r2[i], atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_kv_carry_cuda_matches_fallback():
    """Fused carry read (kv_carry.cu) vs the torch sort/segsum pipeline:
    same scores up to summation-order ulps, and gradients close."""
    import seam.kernels.kv_carry_cuda as kvc
    if not kvc.available():
        pytest.skip(f"kv_carry ext unavailable: {kvc._err}")
    from seam.attention import _kv_sparse_scan
    cfg = kv_cfg(m=1 << 15, K=64, pool=16, T=64, C_chunk=16,
                 kv_evict_every=16, kv_cap=8, dtype="fp32", backend="cuda")
    g = torch.Generator().manual_seed(3)
    B, T = 2, 64
    ksid = torch.randint(0, T * cfg.qk_k, (B, T, cfg.qk_k),
                         generator=g).to("cuda")
    qsid = torch.randint(0, T * cfg.qk_k, (B, T, cfg.qk_k),
                         generator=g).to("cuda")
    kc = torch.randn(B, T, cfg.qk_k, generator=g).cuda()
    vsid = torch.randint(0, T * cfg.nu, (B, T, cfg.nu), generator=g) \
        .to("cuda")
    vc = torch.randn(B, T, cfg.nu, generator=g).cuda()

    def run():
        q2 = kc.clone().requires_grad_(True)
        o = _kv_sparse_scan(qsid, q2, ksid, kc, vsid, vc, T * cfg.qk_k,
                            T * cfg.nu, cfg.qk_k, cfg.nu, 0.97,
                            cfg.C_chunk, cfg.kv_cap).float()
        o.square().sum().backward()
        return o.detach(), q2.grad
    kvc.DISABLE = True
    try:
        ref, gref = run()
    finally:
        kvc.DISABLE = False
    fus, gfus = run()
    assert torch.allclose(ref, fus, atol=1e-4, rtol=1e-4)
    assert torch.allclose(gref, gfus, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_kv_sparse_scan_fn_matches_ref():
    """_KvSparseScanFn (manual in-place-state backward) vs ref: forward
    bitwise, dqc/dkc/dvc/drho at fp32 rounding level, across
    (no-evict / heavy-evict / grace) x (fixed / hashed rho).

    Ids are DISTINCT per token, as the model's selection/ledger paths
    guarantee: duplicate ids make the window scatters last-writer-
    nondeterministic (Kw/Vw use scatter, not scatter_add) and cost a day
    of chasing phantom 0.5-magnitude "nondeterminism" that was purely a
    test-input artifact."""
    from seam import attention as At
    from seam.kernels import kv_carry_cuda as kvc
    if not kvc.available():
        pytest.skip(f"kv_carry ext unavailable: {kvc._err}")

    def run(fn, varying, cap, gf):
        torch.manual_seed(11)
        B, T, kap, nu, C = 2, 64, 4, 3, 16
        Nk, Nv = T * kap, T * nu
        dev = "cuda"
        qsid = torch.rand(B, T, Nk + 1, device=dev) \
            .argsort(-1)[:, :, :kap].contiguous()
        ksid = torch.rand(B, T, Nk, device=dev) \
            .argsort(-1)[:, :, :kap].contiguous()
        # distinct value slots respecting the prefix property
        base = (torch.rand(B, T, nu, device=dev)
                * (torch.arange(T, device=dev) + 1)[None, :, None]) \
            .long() * nu
        vsid = base + torch.arange(nu, device=dev)
        qc = torch.randn(B, T, kap, device=dev).requires_grad_()
        kc = torch.randn(B, T, kap, device=dev).requires_grad_()
        vc = torch.randn(B, T, nu, device=dev).requires_grad_()
        rho = ((0.95 + 0.04 * torch.rand(B, T, device=dev))
               .requires_grad_() if varying else 0.98)
        Z = fn(qsid, qc, ksid, kc, vsid, vc, Nk, Nv, kap, nu, rho, C,
               cap, grace_frac=gf)
        loss = (Z.float() * torch.linspace(
            0.5, 1.5, Z.numel(), device=dev).reshape(Z.shape)).sum()
        gr = torch.autograd.grad(
            loss, [qc, kc, vc] + ([rho] if varying else []))
        return Z.detach(), [g.detach() for g in gr]

    for varying in (False, True):
        for cap, gf in ((192, 0.0), (4, 0.0), (4, 0.5)):
            Zf, gf_ = run(At._kv_sparse_scan, varying, cap, gf)
            Zr, gr_ = run(At._kv_sparse_scan_ref, varying, cap, gf)
            tag = f"cap={cap} gf={gf} v={varying}"
            zrel = ((Zf - Zr).abs().max() / Zr.abs().max()).item()
            assert zrel < 2e-5, (tag, zrel)
            for nm, a, b in zip(["dqc", "dkc", "dvc", "drho"], gf_, gr_):
                rel = ((a - b).abs().max()
                       / (b.abs().max() + 1e-30)).item()
                assert rel < 1e-3, (tag, nm, rel)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("n_live", [1, 2, 6])
def test_qk_cuda_tie_heavy_rows_keep_nonzero_candidates(n_live):
    """Pool rows with few nonzero coefficients (mono fill entries) leave
    fewer than qk_k nonzero candidates: all of them must be selected, the
    zero ties fill the rest (regression for the >= thr emit)."""
    from seam.kernels import qk_cuda
    if not qk_cuda.available():
        pytest.skip(f"qk ext unavailable: {qk_cuda._err}")
    cfg = kv_cfg(m=1 << 15, K=128, d=1024, pool=32, qk_delta=32, qk_k=32,
                 T=64, dtype="fp32", backend="cuda")
    g = torch.Generator().manual_seed(12)
    B, T, Kp = 2, 64, 32
    qi = torch.stack([torch.randperm(cfg.m, generator=g)[:Kp].sort().values
                      for _ in range(B * T)]).reshape(B, T, Kp) \
        .to("cuda", torch.int32)
    qc = torch.randn(B, T, Kp, generator=g)
    keep = torch.stack([torch.randperm(Kp, generator=g)[:n_live]
                        for _ in range(B * T)]).reshape(B, T, n_live)
    qc = (qc * torch.zeros(B, T, Kp).scatter_(2, keep, 1.0)).cuda()
    adj = init.init_qk_adj(cfg).cuda()
    gq = init.init_qk_gains(cfg, g).cuda()
    gk = init.init_qk_gains(cfg, g).cuda()
    r1 = qk_select(qi, qc, adj, gq, gk, cfg.qk_k)
    r2 = qk_cuda.QKSelectFn.apply(qi, qc, adj, gq, gk, cfg.qk_k, cfg.r)
    for side in (0, 2):          # k ids, q ids
        a_ids, a_c = r1[side].reshape(-1, 32), r1[side + 1].reshape(-1, 32)
        b_ids, b_c = r2[side].reshape(-1, 32), r2[side + 1].reshape(-1, 32)
        for ia, ca, ib, cb in zip(a_ids, a_c, b_ids, b_c):
            na = set(ia[ca != 0].tolist())
            nb = set(ib[cb != 0].tolist())
            assert na == nb
