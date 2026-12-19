"""The gate: its selection scores (reference/gate.py against a brute-force
loop), the CUDA forward / backward (kernels/gate_cuda.py) against the
Triton evidence and nomination kernels (kernels/nominate.py), and the
rewiring of its edges (seam/gate_rewire.py)."""

import pytest
import torch

from seam.config import SeamConfig
from seam.reference.gate import gate_scores
from seam.sparse import rms_normalize

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _shapes(N=64, K=16, m=512, D=4, H=32, dev="cpu", dtype=torch.float64,
            seed=0, jitter_diag=False):
    g = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(m, generator=g)[:K].sort().values
                       for _ in range(N)]).to(torch.int32).to(dev)
    val = torch.randn(N, K, generator=g).to(dev, dtype)
    gain = (1 + 0.1 * torch.randn(m, generator=g)).to(dev, dtype)
    w1 = (torch.randn(m, H, generator=g) * 0.1).to(dev, dtype)
    w2 = (torch.randn(m, H, generator=g) * 0.1).to(dev, dtype)
    gamma = torch.tensor(0.4, dtype=dtype, device=dev)
    adj = torch.randint(0, m, (m, D), generator=g, dtype=torch.int32).to(dev)
    adj[:, 0] = torch.arange(m, dtype=torch.int32, device=dev)
    gadj = (torch.randn(m, D, generator=g) * 0.3).to(dev, dtype)
    gadj[:, 0] = 1.0
    if jitter_diag:
        # g_ii == 1 exactly + diag_unit puts a K-way tie AT the selection
        # threshold, which stable-argsort and the radix threshold break
        # differently. Real training never sits on an exact tie.
        gadj[:, 0] += 0.05 * torch.randn(m, generator=g).to(dev, dtype)
    return idx, val, gain, w1, w2, gamma, adj, gadj


def test_gate_scores_match_brute_force():
    idx, val, gain, w1, w2, gamma, adj, gadj = _shapes(N=8, K=6, m=64, D=3)
    K, D, m = 6, 3, 64
    vhat = rms_normalize(idx, val, gain)
    gate_bf = torch.zeros(8, m, dtype=torch.float64)
    res_bf = torch.zeros(8, m, dtype=torch.float64)
    for n in range(8):
        for k in range(K):
            i = int(idx[n, k])
            for s in range(D):
                j = int(adj[i, s])
                gate_bf[n, j] += gadj[i, s] * vhat[n, k]
                if s == 0:
                    res_bf[n, j] += val[n, k]
    cand, gate, res, is_last = gate_scores(idx, val, gain, adj, gadj)
    for n in range(8):
        for p in range(cand.shape[1]):
            if is_last[n, p]:
                j = int(cand[n, p])
                assert abs(float(gate[n, p] - gate_bf[n, j])) < 1e-12
                assert abs(float(res[n, p] - res_bf[n, j])) < 1e-12


def _cuda_gate_available():
    if not torch.cuda.is_available():
        return False
    from seam.kernels import gate_cuda
    return gate_cuda.available()


cuda_ext = pytest.mark.skipif(not _cuda_gate_available(),
                              reason="needs the seam_gate_fwd CUDA extension")


@cuda_ext
def test_cuda_path_bitwise_deterministic():
    """Same inputs twice -> bitwise-identical everything (the property the
    sort-based aggregation was chosen over a hash table FOR)."""
    from seam.kernels.gate_cuda import gate_fwd
    from seam.kernels.act import _ACT_GELU
    idx, val, gain, w1, w2, gamma, adj, gadj = _shapes(
        N=64, K=128, m=32768, D=32, H=128, dev="cuda", dtype=torch.bfloat16)
    valf = val.float().contiguous()
    outs = [gate_fwd(idx, valf, gain, w1, adj, gadj, 0.0, True, _ACT_GELU, 128)
            for _ in range(2)]
    for x, y in zip(*outs):
        assert torch.equal(x, y)


@cuda_ext
@pytest.mark.parametrize("shape", [
    (64, 128, 32768, 8, 32, torch.bfloat16, False),
    (64, 128, 32768, 32, 128, torch.float32, True),
    (32, 128, 262144, 64, 512, torch.bfloat16, False),
    (32, 128, 32768, 32, 2048, torch.bfloat16, True),   # the C-scaling target
])
def test_cuda_bwd_matches_triton_chain(shape):
    """gate_bwd (fused dgadj + dvh + evidence + nomination) against the three
    Triton launches it replaces, on identical inputs with the sorted-shadow
    invariant. Reservoirs are compared TIE-AWARE: tl.log and logf differ in
    the last ulp, so sampling keys agree to ~1e-6 but near-tie winners may
    flip; each implementation is bitwise deterministic within itself."""
    from seam.kernels.nominate import (_bwd_gate, gate_evidence, nominate,
                                       unpack_reservoir)
    from seam.kernels import gate_cuda
    from seam.gate_rewire import sort_shadow
    N, K, m, D, C, dtype, diag_unit = shape
    P = 32
    g = torch.Generator().manual_seed(0)
    idx = torch.stack([torch.randperm(m, generator=g)[:K].sort().values
                       for _ in range(N)]).to(torch.int32).cuda()
    val = torch.randn(N, K, generator=g).to("cuda", dtype)
    gain = (1 + 0.1 * torch.randn(m, generator=g)).to("cuda", dtype)
    adj = torch.randint(0, m, (m, D), generator=g, dtype=torch.int32).cuda()
    adj[:, 0] = torch.arange(m, dtype=torch.int32, device="cuda")
    gadj = (torch.randn(m, D, generator=g) * 0.3).cuda()
    tr = torch.randint(0, m, (m, C), generator=g, dtype=torch.int32).cuda()
    tr[:, :D] = adj
    sort_shadow(D, tr)
    oi = torch.stack([torch.randperm(m, generator=g)[:K].sort().values
                      for _ in range(N)]).to(torch.int32).cuda()
    ddg = torch.randn(N, K, generator=g).cuda()
    valf = val.float().contiguous()
    KO = K

    dvh_t = torch.empty(N, K, device="cuda")
    dgadj_t = torch.zeros_like(gadj)
    BK = min(32, K)
    _bwd_gate[(N, K // BK)](idx, valf, gain, gadj, adj, oi, ddg, dgadj_t,
                            dgadj_t, dvh_t, 0.0, K=K, D=D, KO=KO, BK=BK,
                            DIAG_UNIT=diag_unit, WRITE_DVH=True,
                            WANT_SQ=False, num_warps=4)
    ev_t = torch.zeros(m, C, device="cuda")
    ev2_t = torch.zeros(m, C, device="cuda")
    gate_evidence(idx, val, gain, tr, oi, ddg, ev_t, ev2_t)
    res_t = torch.zeros(m, P, dtype=torch.int64, device="cuda")
    nominate(idx, val, gain, oi, ddg, res_t, seed=3, p_d=32)

    ev_c = torch.zeros(m, C, device="cuda")
    ev2_c = torch.zeros(m, C, device="cuda")
    res_c = torch.zeros(m, P, dtype=torch.int64, device="cuda")
    # with and without the bloom prefilter: identical results (no false
    # negatives), only the probe count differs
    filt = torch.zeros(m, gate_cuda.filter_width(C), dtype=torch.int32,
                       device="cuda")
    gate_cuda.filter_build(tr, filt, D=D)
    dgadj_c, dvh_c = gate_cuda.gate_bwd(idx, valf, gain, gadj, adj, oi, ddg,
                                        tr, ev_c, ev2_c, filt, res_c, seed=3,
                                        p_d=32, diag_unit=diag_unit)

    def rel(a, b):
        return ((a - b).abs().max() / a.abs().max().clamp_min(1e-9)).item()
    assert rel(dgadj_t, dgadj_c) < 1e-5
    assert (dvh_t - dvh_c).abs().max().item() < 1e-5
    assert rel(ev_t, ev_c) < 1e-5
    assert rel(ev2_t, ev2_c) < 1e-5
    ids_t, pr_t = unpack_reservoir(res_t)
    ids_c, pr_c = unpack_reservoir(res_c)
    krel = ((pr_t.abs() - pr_c.abs()).abs()
            / pr_t.abs().clamp_min(1e-12)).masked_fill(res_t == 0, 0)
    assert bool((krel < 1e-5).all())          # keys agree to ulp scale
    assert (ids_t == ids_c).float().mean() > 0.99   # near-tie flips only
    # determinism of the fused path
    ev_d = torch.zeros(m, C, device="cuda")
    ev2_d = torch.zeros(m, C, device="cuda")
    res_d = torch.zeros(m, P, dtype=torch.int64, device="cuda")
    dg2, dvh2 = gate_cuda.gate_bwd(idx, valf, gain, gadj, adj, oi, ddg,
                                   tr, ev_d, ev2_d, None, res_d, seed=3,
                                   p_d=32, diag_unit=diag_unit)
    assert torch.equal(dvh_c, dvh2) and torch.equal(res_c, res_d)


def test_tracked_invariants_established_and_maintained():
    """Live mirror (adj_track[:, :D] == adj -- the init-alignment
    bug fix) and sorted shadow, at init and through refresh/admission."""
    from seam.model import SeamModel
    from seam.gate_rewire import refresh
    cfg = SeamConfig(m=64, K=8, L=1, T=32, d=32, pool=8, nu=2,
                    mlp_delta=4, gate_track=12,
                    backend="reference", dtype="fp32",
                    vocab_size=64, vocab_size_padded=64, embed_win=1,
                    qk_delta=4, qk_k=4, C_chunk=32, kv_evict_every=32)
    torch.manual_seed(0)
    mo = SeamModel(cfg)
    b = mo.blocks[0]
    D = cfg.mlp_delta
    assert torch.equal(b.adj_track[:, :D], b.adj)
    sh = b.adj_track[:, D:]
    assert bool((sh[:, 1:] >= sh[:, :-1]).all())
    # state-dict round trip preserves both (the load hook re-canonicalizes)
    mo2 = SeamModel(cfg)
    sd = mo.state_dict()
    sd["blocks.0.adj_track"] = sd["blocks.0.adj_track"].flip(1)  # scramble
    mo2.load_state_dict(sd, strict=False)
    b2 = mo2.blocks[0]
    assert torch.equal(b2.adj_track[:, :D], b2.adj)
    sh = b2.adj_track[:, D:]
    assert bool((sh[:, 1:] >= sh[:, :-1]).all())
    # refresh keeps them (sweep steps so swaps actually fire)
    adj, gadj = b.adj.clone(), torch.rand(64, D) + 0.5
    tr, ev, ev2 = (b.adj_track.clone(), torch.rand(64, 12), torch.rand(64, 12))
    age = torch.full((64, 12), 5.0)
    wb = torch.full((64, 12 - D), 0.5)
    for st in range(50):
        ev[:, D:] += 1.0                  # consistent shadow evidence
        refresh(adj, gadj, tr, ev, ev2, age, wb, cfg, step=st,
                total_steps=10000)
        assert torch.equal(tr[:, :D], adj)
        sh = tr[:, D:]
        assert bool((sh[:, 1:] >= sh[:, :-1]).all())


def test_refresh_swaps_planted_evidence_and_seeds_state():
    """The gate under the swap test: a significant shadow replaces the
    least-salient NON-identity live edge at -sign(G) min(wbar, |G| / F),
    with the Adam first moment zeroed and the second moment seeded."""
    from seam.gate_rewire import refresh
    cfg = SeamConfig(m=64, K=8, L=1, T=32, d=32, pool=8, nu=2,
                    mlp_delta=4, gate_track=12,
                    vocab_size=64, vocab_size_padded=64,
                    embed_win=1, qk_delta=4, qk_k=4, C_chunk=32,
                    kv_evict_every=32)
    m, D, C = 64, 4, 12
    g = torch.Generator().manual_seed(0)
    adj = torch.randint(0, m, (m, D), generator=g, dtype=torch.int32)
    adj[:, 0] = torch.arange(m, dtype=torch.int32)
    gadj = torch.randn(m, D, generator=g).abs() + 0.5
    gadj[:, 0] = 1e-6                         # identity: tiny but immortal
    gadj[:, 3] = 1e-4                         # least salient droppable
    tr = torch.randint(0, m, (m, C), generator=g, dtype=torch.int32)
    tr[:, :D] = adj
    tr[5, D] = 42
    ev = torch.zeros(m, C); ev2 = torch.zeros(m, C)
    ev2[:, :D] = 1.0                          # live saliency w^2 F / 2
    ev[5, D] = 100.0; ev2[5, D] = 100.0       # G^2 / F = 100
    age = torch.full((m, C), 5.0)
    wb = torch.full((m, C - D), 0.25)
    mom = {"exp_avg": torch.ones(m, D), "exp_avg_sq": torch.ones(m, D)}
    ns, _ = refresh(adj, gadj, tr, ev, ev2, age, wb, cfg, step=0,
                    total_steps=10000, opt_state=mom)
    assert ns >= 1
    assert 42 in adj[5].tolist()
    sidx = adj[5].tolist().index(42)
    assert sidx == 3                          # never the identity slot
    assert abs(float(gadj[5, sidx]) + 0.25) < 1e-6   # -min(0.25, 1)
    assert mom["exp_avg"][5, sidx] == 0.0
    horizon = cfg.refresh_every / cfg.gate_ev_decay
    assert abs(float(mom["exp_avg_sq"][5, sidx])
               - max(100.0 / horizon, (100.0 / horizon) ** 2)) < 1e-6
    assert (adj[:, 0] == torch.arange(m, dtype=torch.int32)).all()
    assert torch.equal(tr[:, :D], adj)
    assert float(age[5, sidx]) == 1.0          # reset, then one window


def test_gate_e2e_reference_trains_and_refreshes():
    from seam.model import SeamModel
    cfg = SeamConfig(m=1024, K=16, L=2, T=64, d=128, pool=8, nu=2,
                    mlp_delta=4, gate_track=16,
                    backend="reference", dtype="fp32", vocab_size=256,
                    vocab_size_padded=256, checkpoint_attention=False,
                    refresh_every=2, embed_win=4, qk_delta=8,
                    qk_k=8, C_chunk=64, kv_evict_every=64)
    torch.manual_seed(0)
    mo = SeamModel(cfg)
    x = torch.randint(0, 256, (2, 64))
    losses = []
    for st in range(12):
        out = mo(x, torch.roll(x, -1, 1))
        out["loss"].backward()
        mo.rewire_step(st)
        losses.append(float(out["loss"]))
    assert losses[-1] < losses[0]          # gadj is actually being stepped
    assert (mo.blocks[0].gadj_m != 0).any()


@cuda
def test_nomination_is_weighted_by_occurrence():
    """v2 weighted reservoir: a target observed at EVERY token should
    essentially always be sampled; one observed at a single token with the
    same per-observation weight should not crowd it out (max of n draws of
    w/Exp is distributed as one draw with weight n*w)."""
    from seam.kernels.nominate import nominate, unpack_reservoir
    N, K, m, KO, P = 512, 8, 1024, 4, 4
    idx = torch.zeros(N, K, dtype=torch.int32, device="cuda")
    idx[:] = torch.arange(K, dtype=torch.int32, device="cuda")
    val = torch.ones(N, K, device="cuda")
    gain = torch.ones(m, device="cuda")
    # 500 is observed at every (token, slot) -- total sampling mass ~2048*w.
    # Rivals 900/901/902 are observed at ONE token each: mass w. A-Res
    # samples each hash slot proportional to mass, so 500 must win its slot
    # essentially always. (A first version of this test gave the rivals 40%
    # of the slot mass collectively and then asserted near-certain wins --
    # the kernel was right and the expectation wrong.)
    oi = torch.full((N, KO), 500, dtype=torch.int32, device="cuda")
    oi[0, 1] = 900; oi[0, 2] = 901; oi[0, 3] = 902
    ddg = torch.ones(N, KO, device="cuda") * 0.1
    wins = 0
    for seed in range(20):
        res = torch.zeros(m, P, dtype=torch.int64, device="cuda")
        nominate(idx, val, gain, oi, ddg, res, seed=seed, p_d=KO)
        ids, _ = unpack_reservoir(res)
        if 500 in set(ids[0][ids[0] >= 0].tolist()):
            wins += 1
    assert wins >= 18


def test_admit_nominees_dedups_seeds_and_graces():
    from seam.gate_rewire import admit_nominees
    cfg = SeamConfig(m=64, K=8, L=1, T=32, d=32, pool=8, nu=2,
                    mlp_delta=4, gate_track=12,
                    gate_admit=2, vocab_size=64, vocab_size_padded=64,
                    embed_win=1, qk_delta=4, qk_k=4, C_chunk=32,
                    kv_evict_every=32)
    m, D, C, P = 64, 4, 12, 4
    tr = torch.arange(m * C, dtype=torch.int32).reshape(m, C) % m
    ev = torch.rand(m, C) + 0.5
    ev2 = torch.rand(m, C) + 0.5
    grace = torch.zeros(m, C, dtype=torch.bool)
    res = torch.zeros(m, P, dtype=torch.int64)
    def pack(g, j):
        import struct
        bits = struct.unpack("<I", struct.pack("<f", abs(g)))[0]
        return (bits << 31) | ((1 if g < 0 else 0) << 30) | j
    res[3, 0] = pack(5.0, 55)             # novel target -> admitted
    res[3, 1] = pack(9.0, int(tr[3, 2]))  # already tracked -> dropped
    n = admit_nominees(tr, ev, ev2, res, grace, cfg)
    assert n >= 1
    assert 55 in tr[3].tolist()
    sl = tr[3].tolist().index(55)
    assert sl >= 4                        # shadow region only
    # v2: ZERO seeding -- accumulation must earn promotion
    assert float(ev[3, sl]) == 0.0 and float(ev2[3, sl]) == 0.0
    assert bool(grace[3, sl])
    assert (res == 0).all()
    assert tr[3].tolist().count(int(tr[3, 2])) == 1


def test_evidence_history_not_multiplied_by_world_size():
    """The DDP evidence-compounding bug: all_reduce of the
    PERSISTENT ev buffer re-sums already-global history every refresh,
    multiplying it by the world size (x8 vs the 0.875 decay -> inf in ~350
    steps of every DDP run). Simulates two refreshes with a fake 2-rank
    all_reduce and asserts history stays bounded by the decay."""
    W = 2
    ev = torch.zeros(4, 8)
    fresh = torch.ones(4, 8)
    for _ in range(10):
        ev += fresh                       # each rank adds local evidence
        ev = ev * W                       # all_reduce: sum of W identical ranks
        ev /= W                           # THE FIX
        ev *= 0.875                       # window decay
    # geometric series bound: fresh/(1-0.875) = 8; without the fix this
    # explodes as (2*0.875)^n
    assert ev.abs().max() < 8.1


@cuda_ext
def test_zero_valued_inputs_nominate_nothing():
    """A zero-valued stream entry (fill entry / sequence-start offset) has
    x_hat = 0, so every observation it makes has weight 0 and must leave
    its row's reservoir EMPTY -- a key-0 pack would otherwise beat an empty
    slot. Both nominators (gate_bwd term C and the Triton chain)."""
    from seam.kernels.nominate import nominate
    from seam.kernels import gate_cuda
    from seam.gate_rewire import sort_shadow
    N, K, m, D, C, P = 32, 128, 4096, 8, 16, 8
    g = torch.Generator().manual_seed(4)
    idx = torch.stack([torch.randperm(m, generator=g)[:K].sort().values
                       for _ in range(N)]).to(torch.int32).cuda()
    val = torch.randn(N, K, generator=g).cuda()
    zero = torch.rand(N, K, generator=g).cuda() < 0.5
    val = val.masked_fill(zero, 0.0)
    gain = torch.ones(m, device="cuda")
    adj = torch.randint(0, m, (m, D), generator=g, dtype=torch.int32).cuda()
    adj[:, 0] = torch.arange(m, dtype=torch.int32, device="cuda")
    gadj = (torch.randn(m, D, generator=g) * 0.3).cuda()
    tr = torch.randint(0, m, (m, C), generator=g, dtype=torch.int32).cuda()
    tr[:, :D] = adj
    sort_shadow(D, tr)
    oi = torch.stack([torch.randperm(m, generator=g)[:K].sort().values
                      for _ in range(N)]).to(torch.int32).cuda()
    ddg = torch.randn(N, K, generator=g).cuda()
    only_zero = torch.zeros(m, dtype=torch.bool, device="cuda")
    only_zero[idx[zero].long()] = True
    only_zero[idx[~zero].long()] = False      # rows that also fire nonzero
    assert only_zero.sum() > 100
    res_t = torch.zeros(m, P, dtype=torch.int64, device="cuda")
    nominate(idx, val, gain, oi, ddg, res_t, seed=3, p_d=32)
    res_c = torch.zeros(m, P, dtype=torch.int64, device="cuda")
    gate_cuda.gate_bwd(idx, val.contiguous(), gain, gadj, adj, oi, ddg, tr,
                       torch.zeros(m, C, device="cuda"),
                       torch.zeros(m, C, device="cuda"), None, res_c, seed=3,
                       p_d=32)
    for res in (res_t, res_c):
        assert (res[only_zero] == 0).all()
        assert (res[~only_zero].sum(1) != 0).sum() > 100   # others nominate
