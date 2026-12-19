"""The monosemantic embedding: one feature per (token, offset), an
embed_win-wide layer-0 stream, and layer 0's widening attention merge
(fill_dead)."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from conftest import gains, tiny_cfg
from seam import embedding, init
from seam.attention import attention, fill_dead, sequential_oracle_kv
from seam.config import SeamConfig
from seam.model import SeamModel
from seam.sparse import set_debug

CUDA = torch.cuda.is_available()


def mono_cfg(**kw):
    base = dict(embed_win=2, gate_mode="rms", qk_delta=4,
                qk_k=4, C_chunk=8, kv_evict_every=8, kv_cap=4, rho=0.97)
    base.update(kw)
    return tiny_cfg(**base)


def _assert_canonical(idx):
    assert (idx[..., 1:] > idx[..., :-1]).all(), "not strictly ascending"


def test_config_and_param_count():
    cfg = mono_cfg()
    a0 = cfg.layer_attn_cfg(0)
    assert (a0.pool, a0.nu, a0.K_out, a0.K) == (2, 2, cfg.K, cfg.K)
    assert cfg.layer_attn_cfg(1) is cfg
    # recipe shape: 2^18 features hold 4 offsets of the GPT-2 vocab
    assert SeamConfig().layer_attn_cfg(0).pool == 4
    with pytest.raises(ValueError, match="vocab"):
        SeamConfig(m=1 << 17, embed_win=4)
    with pytest.raises(ValueError, match="embed_win"):
        mono_cfg(embed_win=16)                     # must be < K
    model = SeamModel(cfg)                 # asserts the analytic count
    assert model.embed_values.shape == (cfg.vocab_size, 2)


def test_supports_are_a_seeded_monosemantic_permutation():
    cfg = mono_cfg()
    sup = embedding.build_tables(cfg).supports
    W = cfg.embed_win
    assert sup.shape == (cfg.vocab_size, W)
    assert sup.unique().numel() == cfg.vocab_size * W     # no collisions
    assert (sup - sup[:, :1] == torch.arange(W)).all()   # id = W*perm + s
    assert torch.equal((sup[:, 0] // W).sort().values,
                       torch.arange(cfg.vocab_size))       # perm of the vocab
    assert torch.equal(sup, embedding.build_tables(cfg).supports)
    other = dataclasses.replace(cfg, seed_supports=1)
    assert not torch.equal(sup, embedding.build_tables(other).supports)


def test_embedding_assembly():
    cfg = mono_cfg(embed_win=3, m=512)
    model = SeamModel(cfg)
    toks = torch.randint(0, cfg.vocab_size, (2, 9))
    idx, val = model.embed(toks)
    assert idx.shape == (2, 9, 3)
    _assert_canonical(idx)                        # pads included: distinct
    sup, ev = model.embed_supports, model.embed_values
    for b in range(2):
        for t in range(9):
            # offsets before the sequence start: x_0's event, value 0
            want = sorted((int(sup[int(toks[b, max(t - s, 0)]), s]),
                           float(ev[int(toks[b, max(t - s, 0)]), s])
                           if t - s >= 0 else 0.0) for s in range(3))
            assert idx[b, t].tolist() == [w[0] for w in want]
            assert torch.allclose(val[b, t].double(),
                                  torch.tensor([w[1] for w in want],
                                               dtype=torch.float64))


def test_fill_dead():
    g = torch.Generator().manual_seed(0)
    m, K, N = 64, 8, 500
    ids = torch.stack([torch.randperm(m, generator=g)[:K] for _ in range(N)])
    # force collisions with the filler range [m - 2K, m)
    ids[:50] = torch.stack([m - 2 * K + torch.randperm(2 * K, generator=g)[:K]
                            for _ in range(50)])
    vals = torch.randn(N, K, generator=g, dtype=torch.float64)
    dead = torch.rand(N, K, generator=g) < 0.4
    dead[0] = True
    f, v = fill_dead(ids.to(torch.int32), vals, dead, m)
    _assert_canonical(f)
    assert ((f >= 0) & (f < m)).all()
    for n in range(N):
        live = {int(i): float(x) for i, x, d in
                zip(ids[n], vals[n], dead[n]) if not d}
        got = dict(zip(f[n].tolist(), v[n].tolist()))
        for i, x in live.items():
            assert got[i] == x
        fill = [i for i in got if i not in live]
        assert len(fill) == int(dead[n].sum())
        assert all(got[i] == 0.0 and i >= m - 2 * K for i in fill)


def _layer0_inputs(cfg, B=2, seed=5, zeros=True):
    g = torch.Generator().manual_seed(seed)
    W = cfg.embed_win
    idx = torch.stack([torch.stack([
        torch.randperm(cfg.m - 2 * cfg.K, generator=g)[:W].sort().values
        for _ in range(cfg.T)]) for _ in range(B)]).to(torch.int32)
    val = torch.randn(B, cfg.T, W, generator=g, dtype=torch.float64)
    if zeros:
        val[:, 0, 1:] = 0.0               # sequence-start offsets
    adj = init.init_qk_adj(cfg, layer=0)
    g_q = init.init_qk_gains(cfg, g).double()
    g_k = init.init_qk_gains(cfg, g).double()
    w_v = init.init_role_map(cfg).double() \
        + 0.02 * torch.randn(cfg.d, cfg.d, generator=g, dtype=torch.float64)
    return idx, val, adj, g_q, g_k, w_v


def _table(cfg):
    from seam import hash as seam_hash
    M = seam_hash.sample_M(cfg.seed_phi, cfg.d, cfg.r, m=cfg.m)
    return seam_hash.sign_table(M, cfg.m, dtype=torch.float64)


def test_widening_attention_matches_oracle():
    cfg = mono_cfg()
    a0 = cfg.layer_attn_cfg(0)
    idx, val, adj, g_q, g_k, w_v = _layer0_inputs(cfg)
    gn, table = gains(cfg).double(), _table(cfg)
    gamma = torch.tensor(0.7, dtype=torch.float64)
    fast = attention(idx, val, gn, gamma, table, a0, w_v=w_v, adj_qk=adj,
                     g_q=g_q, g_k=g_k)
    oracle = sequential_oracle_kv(idx, val, gn, gamma, table, a0, w_v=w_v,
                                  adj_qk=adj, g_q=g_q, g_k=g_k)
    assert fast[0].shape == (2, cfg.T, cfg.K)
    assert torch.equal(fast[0], oracle[0])
    assert torch.allclose(fast[1].double(), oracle[1], atol=1e-8)
    _assert_canonical(fast[0])
    # the embedded window's live (nonzero) entries always survive the
    # widening merge; zero inputs are empty slots
    for b in range(2):
        for t in range(cfg.T):
            live = {int(i) for i, x in zip(idx[b, t], val[b, t]) if x != 0}
            assert live <= set(fast[0][b, t].tolist())


def test_widening_attention_gradcheck():
    cfg = mono_cfg(T=8, C_chunk=4, kv_evict_every=4)
    a0 = cfg.layer_attn_cfg(0)
    # no exact zeros: a zero input is an empty slot, and finite
    # differences across that boundary are not a gradient
    idx, val, adj, g_q, g_k, w_v = _layer0_inputs(cfg, B=1, zeros=False)
    gn, table = gains(cfg).double(), _table(cfg)

    def f(v, gm):
        return attention(idx, v, gn, gm, table, a0, w_v=w_v, adj_qk=adj,
                         g_q=g_q, g_k=g_k)[1]
    v = val.clone().requires_grad_(True)
    gm = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (v, gm), eps=1e-6, atol=1e-5)


def test_model_forward_backward_invariants():
    set_debug(True)       # strictly ascending distinct supports everywhere
    try:
        cfg = mono_cfg(L=3, evict_dump=True, qk_rewire=True, refresh_every=2,
                       qk_rewire_every=2, qk_refresh_batch=1)
        model = SeamModel(cfg)
        model._total_steps = 50
        tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
        for st in range(2):
            out = model(tok, torch.roll(tok, -1, 1), step=st)
            assert out["loss"].isfinite()
            out["loss"].backward()
            for n, p in model.named_parameters():
                assert p.grad is None or torch.isfinite(p.grad).all(), n
            assert model.embed_values.grad.abs().sum() > 0
            assert model.blocks[0].g_q.grad.abs().sum() > 0
            model.rewire_step(st)
            model.qk_rewire_step(st)
            model.zero_grad(set_to_none=True)
    finally:
        set_debug(False)
    # checkpoint carries the supports
    m2 = SeamModel(mono_cfg(L=3, evict_dump=True, qk_rewire=True,
                            seed_supports=5))
    assert not torch.equal(m2.embed_supports, model.embed_supports)
    m2.load_state_dict(model.state_dict())
    assert torch.equal(m2.embed_supports, model.embed_supports)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_recipe_shape_trains_on_cuda_with_debug_checks():
    """Recipe per-layer shapes: layer 0's fused K/Q selection runs at
    U = embed_win * qk_delta = 128; every stream stays canonical."""
    cfg = SeamConfig(m=1 << 14, K=128, L=2, T=256, d=1024, pool=32, nu=4,
                     qk_delta=32, qk_k=32, qk_rewire=True, kv_cap=128,
                     C_chunk=256, kv_evict_every=256, unembed_d=1024,
                     mlp_delta=8, sm_delta=32, sm_d2=32, sm_ncap=1024,
                     sm_a1_init="powerlaw", evict_dump=True,
                     evict_fused=True, dtype="bf16", backend="cuda",
                     vocab_size=1024, vocab_size_padded=1024,
                     embed_win=4, qk_tied=False)
    torch.manual_seed(0)
    model = SeamModel(cfg).cuda()
    model._total_steps = 100
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    set_debug(True)
    try:
        for st in range(3):
            out = model(tok, torch.roll(tok, -1, 1), step=st)
            assert torch.isfinite(out["loss"])
            out["loss"].backward()
            model.rewire_step(st)
            model.qk_rewire_step(st)
            model.zero_grad(set_to_none=True)
    finally:
        set_debug(False)
    assert model.blocks[0].qk_ev.abs().sum() > 0      # fused U=128 evidence


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_embedding_model_cuda_matches_reference():
    shape = dict(K=128, pool=32, mlp_delta=8, gate_track=16, embed_win=4,
                 qk_delta=32, qk_k=32, m=1024, vocab_size=200,
                 vocab_size_padded=256)
    outs = []
    tok = torch.randint(0, 200, (2, 16), device="cuda")
    for be in ("reference", "cuda"):
        torch.manual_seed(0)
        cfg = mono_cfg(L=2, dtype="fp32", backend=be, **shape)
        model = SeamModel(cfg).cuda()
        loss = model(tok, torch.roll(tok, -1, 1))["loss"]
        loss.backward()
        outs.append((loss.item(), model.blocks[0].g_q.grad.clone()))
    assert abs(outs[0][0] - outs[1][0]) < 1e-2
    ga, gb = outs[0][1].flatten(), outs[1][1].flatten()
    assert torch.dot(ga, gb) / (ga.norm() * gb.norm()) > 0.9
