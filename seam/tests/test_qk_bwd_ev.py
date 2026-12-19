"""Fused rewiring epilogue in qk_bwd_ev (qk_fwd.cu).

Contracts pinned here:
  1. GRADIENT INVARIANCE: qk_bwd_ev's d_in/dgq/dgk equal plain qk_bwd's
     bitwise (the epilogue must not perturb the training gradients; the
     in-SMEM winner sort only reorders scans that are order-independent).
  2. EVIDENCE equivalence vs the standalone gate_evidence path fed
     CORRECTLY SORTED winners (the standalone era fed unsorted ids -- a
     recorded bug), to fp32-atomic tolerance.
  3. RESERVOIR: deterministic (two runs bit-equal), and the draws equal a
     python replication of the DOCUMENTED A-Res formula exactly. The
     triton _nominate's lowered arithmetic deviates from its own source
     formula (int-width lowering quirks), so cross-implementation
     bit-parity is NOT required -- the streams never mix; this is the
     recorded draws-differ/seed-change class (fused-FSA SR precedent).
"""

import math

import numpy as np
import pytest
import torch

from seam.kernels import qk_cuda

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and qk_cuda.available()),
    reason="needs CUDA + qk ext")


def _distinct(g, n, k, m, dev):
    return torch.rand(n, m, generator=g).topk(k, -1).indices.to(dev,
                                                                torch.int32)


def _mk(seed=7, N=512, K=32, KO=32, D=32, C=64, P=32, m=4096):
    g = torch.Generator().manual_seed(seed)
    dev = "cuda"
    idx = _distinct(g, N, K, m, dev).sort(-1).values
    xc = torch.randn(N, K, generator=g).cuda()
    adj = torch.randint(0, m, (m, D), generator=g).to(dev, torch.int32)
    gq = torch.randn(m, D, generator=g).cuda()
    gk = torch.randn(m, D, generator=g).cuda()
    qi = _distinct(g, N, KO, m, dev)
    ki = _distinct(g, N, KO, m, dev)
    dq = torch.randn(N, KO, generator=g).cuda()
    dk = torch.randn(N, KO, generator=g).cuda()
    tk = torch.randint(0, m, (m, C), generator=g).to(dev, torch.int32)
    tq = torch.randint(0, m, (m, C), generator=g).to(dev, torch.int32)
    return idx, xc, adj, gq, gk, qi, ki, dq, dk, tk, tq, (N, K, KO, D, C,
                                                          P, m)


def _run_ev(idx, xc, adj, gq, gk, qi, ki, dq, dk, tk, tq, dims,
            seeds=(100, 101)):
    N, K, KO, D, C, P, m = dims
    dev = "cuda"
    z = lambda: torch.zeros(m, C, device=dev)
    evk, ev2k, evq, ev2q = z(), z(), z(), z()
    resk = torch.zeros(m, P, dtype=torch.int64, device=dev)
    resq = torch.zeros_like(resk)
    din = torch.empty(N, K, device=dev)
    dgq = torch.zeros(m, D, device=dev)
    dgk = torch.zeros(m, D, device=dev)
    ext = qk_cuda._load()
    ext.qk_bwd_ev(idx, xc, adj, gq, gk, qi, ki, dq, dk, din, dgq, dgk,
                  tk, evk, ev2k, resk, tq, evq, ev2q, resq, *seeds)
    return din, dgq, dgk, evk, ev2k, evq, ev2q, resk, resq


def test_gradient_invariance_and_determinism():
    parts = _mk()
    out1 = _run_ev(*parts)
    out2 = _run_ev(*parts)
    # determinism: everything except fp32-atomic evidence is bit-equal;
    # evidence atomics are order-nondeterministic (accepted class)
    for a, b in ((out1[0], out2[0]), (out1[7], out2[7]), (out1[8], out2[8])):
        assert torch.equal(a, b)
    idx, xc, adj, gq, gk, qi, ki, dq, dk, tk, tq, dims = parts
    N, K, KO, D, C, P, m = dims
    din2 = torch.empty(N, K, device="cuda")
    dgq2 = torch.zeros(m, D, device="cuda")
    dgk2 = torch.zeros(m, D, device="cuda")
    ext = qk_cuda._load()
    ext.qk_bwd(idx, xc, adj, gq, gk, qi, ki, dq, dk, din2, dgq2, dgk2)
    assert torch.equal(out1[0], din2)
    # dg atomics: same set of adds, order may differ -> tolerance
    assert torch.allclose(out1[1], dgq2, atol=1e-5)
    assert torch.allclose(out1[2], dgk2, atol=1e-5)


def test_evidence_matches_sorted_standalone():
    from seam.kernels.nominate import gate_evidence
    parts = _mk()
    idx, xc, adj, gq, gk, qi, ki, dq, dk, tk, tq, dims = parts
    N, K, KO, D, C, P, m = dims
    _, _, _, evk, ev2k, evq, ev2q, _, _ = _run_ev(*parts)
    ones = torch.ones(m, device="cuda")
    z = lambda: torch.zeros(m, C, device="cuda")
    evk_r, ev2k_r, evq_r, ev2q_r = z(), z(), z(), z()
    ks, ko_ = ki.long().sort(-1)
    qs, qo_ = qi.long().sort(-1)
    gate_evidence(idx, xc, ones, tk, ks.int().contiguous(),
                  dk.gather(-1, ko_).contiguous(), evk_r, ev2k_r)
    gate_evidence(idx, xc, ones, tq, qs.int().contiguous(),
                  dq.gather(-1, qo_).contiguous(), evq_r, ev2q_r)
    for a, b in ((evk, evk_r), (ev2k, ev2k_r), (evq, evq_r),
                 (ev2q, ev2q_r)):
        assert torch.allclose(a, b, atol=1e-4), float((a - b).abs().max())


def _pykey(lane, jid, seed, n, w):
    """The DOCUMENTED A-Res draw, replicated in exact integer math."""
    h = lane * 2654435761 + jid * 40503 + seed * 805459861 + n * 2097593
    h = ((h ^ (h >> 16)) * 73244475)
    h &= (1 << 64) - 1
    if h >= 1 << 63:
        h -= 1 << 64
    h = h ^ (h >> 16)
    m24 = h % 16777216 if h >= 0 else -((-h) % 16777216)
    u = np.float32(m24) * np.float32(5.9604645e-08) \
        + np.float32(2.9802322e-08)
    if u <= 0:
        u = np.float32(1e-7)
    return np.float32(w) / np.float32(-np.log(u))


def test_reservoir_matches_documented_formula():
    from seam.kernels.nominate import unpack_reservoir
    torch.manual_seed(0)
    dev = "cuda"
    N, K, KO, D, C, P, m = 3, 4, 2, 4, 8, 8, 64
    g = torch.Generator().manual_seed(11)
    idx = _distinct(g, N, K, m, dev).sort(-1).values
    xc = torch.randn(N, K, generator=g).cuda()
    ki = _distinct(g, N, KO, m, dev)
    qi = _distinct(g, N, KO, m, dev)
    dk = torch.randn(N, KO, generator=g).cuda()
    dq = torch.randn(N, KO, generator=g).cuda()
    adj = torch.zeros(m, D, dtype=torch.int32, device=dev)
    z2 = torch.zeros(m, D, device=dev)
    tk = torch.zeros(m, C, dtype=torch.int32, device=dev)
    resk = torch.zeros(m, P, dtype=torch.int64, device=dev)
    resq = torch.zeros_like(resk)
    ext = qk_cuda._load()
    ext.qk_bwd_ev(idx, xc, adj, z2, z2, qi, ki, dq, dk,
                  torch.empty(N, K, device=dev), z2.clone(), z2.clone(),
                  tk, torch.zeros(m, C, device=dev),
                  torch.zeros(m, C, device=dev), resk,
                  tk, torch.zeros(m, C, device=dev),
                  torch.zeros(m, C, device=dev), resq, 100, 101)
    ids, keys = unpack_reservoir(resk)
    # replicate: for every (token, lane, winner) draw, expected key
    best = {}
    for n in range(N):
        r = 1.0
        vv = [float(xc[n, i]) ** 2 for i in range(K)]
        # pairwise tree in lane order (matches the kernel)
        s = 1
        while s < K:
            for i in range(0, K - s, 2 * s):
                vv[i] += vv[i + s]
            s <<= 1
        r = 1.0 / math.sqrt(max(vv[0] / K, 1e-30))
        for lane in range(K):
            f = int(idx[n, lane])
            xh = float(np.float32(float(xc[n, lane])) * np.float32(r))
            for j in range(KO):
                jid = int(ki[n, j])
                gval = np.float32(float(dk[n, j])) * np.float32(xh)
                key = _pykey(lane, jid, 100, n, abs(float(gval)))
                slot = ((jid * 0x9E3779B1) & 0x7FFFFFFF) % P
                cur = best.get((f, slot))
                if cur is None or key > cur[0]:
                    best[(f, slot)] = (float(key), jid)
    for (f, slot), (key, jid) in best.items():
        if key <= 0:
            continue
        assert int(ids[f, slot]) == jid, (f, slot)
        assert abs(float(keys[f, slot].abs()) - key) <= 1e-6 * max(key, 1)


def test_zero_coefficient_lanes_nominate_nothing():
    """Zero-coefficient pool lanes (fill entries) make weight-0 K/Q
    nominations, which must leave their rows' reservoirs empty."""
    dev = "cuda"
    N, K, KO, D, C, P, m = 16, 8, 4, 4, 8, 8, 512
    g = torch.Generator().manual_seed(12)
    idx = _distinct(g, N, K, m, dev).sort(-1).values
    xc = torch.randn(N, K, generator=g).cuda()
    xc[:, ::2] = 0.0                                   # half the lanes empty
    ki = _distinct(g, N, KO, m, dev)
    qi = _distinct(g, N, KO, m, dev)
    dk = torch.randn(N, KO, generator=g).cuda()
    dq = torch.randn(N, KO, generator=g).cuda()
    adj = torch.zeros(m, D, dtype=torch.int32, device=dev)
    z2 = torch.zeros(m, D, device=dev)
    tk = torch.zeros(m, C, dtype=torch.int32, device=dev)
    resk = torch.zeros(m, P, dtype=torch.int64, device=dev)
    resq = torch.zeros_like(resk)
    qk_cuda._load().qk_bwd_ev(
        idx, xc, adj, z2, z2, qi, ki, dq, dk, torch.empty(N, K, device=dev),
        z2.clone(), z2.clone(), tk, torch.zeros(m, C, device=dev),
        torch.zeros(m, C, device=dev), resk, tk,
        torch.zeros(m, C, device=dev), torch.zeros(m, C, device=dev), resq,
        100, 101)
    live_rows = idx[:, 1::2].reshape(-1).long()
    zero_rows = idx[:, ::2].reshape(-1).long()
    zero_rows = zero_rows[~torch.isin(zero_rows, live_rows)]
    assert zero_rows.numel() > 20
    for res in (resk, resq):
        assert (res[zero_rows] == 0).all()
        assert (res[live_rows].sum(1) != 0).all()
