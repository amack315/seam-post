"""Model-level invariants: parameter count, shapes, gradient flow through
every parameter class, checkpoint round trip (the adj live-mirror restore),
the two MLP modules, and that the CUDA and reference paths agree."""

from __future__ import annotations

import pytest
import torch

from conftest import tiny_cfg
from seam.config import SeamConfig
from seam.model import SeamModel
from seam.sparse import set_debug

CUDA = torch.cuda.is_available()


def test_analytic_param_count_matches_hand_formula():
    cfg = SeamConfig()
    per_layer = (2 * cfg.m + 2 + cfg.d * cfg.d + 2 * cfg.m * cfg.qk_delta
                 + cfg.d + 1 + cfg.m * cfg.mlp_delta
                 + cfg.m * cfg.sm_delta + cfg.m * cfg.sm_delta + 1)
    assert cfg.analytic_param_count() == (
        cfg.L * per_layer + cfg.vocab_size * cfg.embed_win
        + cfg.vocab_size_padded * cfg.d + cfg.m)


def test_config_validation():
    with pytest.raises(ValueError, match="pool"):
        SeamConfig(nu=64, pool=32)
    with pytest.raises(ValueError, match="pool"):
        SeamConfig(pool=256, K=128)
    with pytest.raises(ValueError, match="kv_evict_every"):
        SeamConfig(C_chunk=256)
    with pytest.raises(ValueError, match="shadow"):
        SeamConfig(gate_track=8, mlp_delta=8)
    with pytest.raises(ValueError, match="qk_track"):
        SeamConfig(qk_rewire=True, qk_track=32, qk_delta=32)
    with pytest.raises(ValueError, match="mlp="):
        SeamConfig(mlp="dense")
    assert SeamConfig(gate_track=8, mlp_delta=8, rewire=False)


@pytest.mark.parametrize("mlp", ["gated_sparse"])
def test_forward_backward_shapes_and_grads(mlp):
    set_debug(True)       # strictly ascending distinct supports everywhere
    try:
        cfg = tiny_cfg(L=2, mlp=mlp, evict_dump=True)
        model = SeamModel(cfg).double()
        tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
        out = model(tok, torch.roll(tok, -1, 1), diagnostics=True)
        assert out["loss"].isfinite()
        assert set(out["diagnostics"]) == {"residual_rms", "churn", "gate_fill",
                                           "wq_drift", "mlp_new", "nz_attn",
                                           "nz_mlp", "full_mlp",
                                           "free_share", "neg_core",
                                           "neg_attn", "nz_core"}
        assert out["diagnostics"]["churn"].shape == (cfg.L,)
        out["loss"].backward()
        named = dict(model.named_parameters())
        body = (("blocks.0.g1s", "blocks.0.g2s", "blocks.0.gamma_p")
                if mlp == "gated_sparse" else ("blocks.0.w1", "blocks.0.w2"))
        for name in ("embed_values", "w_u", "final_gain", "blocks.0.g_q",
                     "blocks.0.g_k", "blocks.0.w_v", "blocks.0.w_rho",
                     "blocks.0.b_rho", "blocks.0.gadj", "blocks.0.gain_attn",
                     "blocks.0.gain_mlp", "blocks.0.gamma_attn",
                     "blocks.0.gamma_mlp", "blocks.0.evict_alpha") + body:
            g = named[name].grad
            assert g is not None and torch.isfinite(g).all(), name
        assert named["blocks.0.g_q"].grad.abs().sum() > 0
        assert named["blocks.0.gamma_attn"].grad.abs().sum() > 0
    finally:
        set_debug(False)


def test_logits_path_and_support_invariants():
    cfg = tiny_cfg(L=2)
    model = SeamModel(cfg).double()
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    out = model(tok)
    assert out["logits"].shape == (2, cfg.T, cfg.vocab_size_padded)
    idx, val = model.embed(tok)
    assert idx.dtype == torch.int32 and (idx[..., 1:] >= idx[..., :-1]).all()


def test_rewire_steps_run_on_the_reference_path():
    cfg = tiny_cfg(L=2, qk_rewire=True, refresh_every=2, qk_rewire_every=2,
                   qk_refresh_batch=1)
    model = SeamModel(cfg)
    model._total_steps = 50
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    for st in range(3):
        out = model(tok, torch.roll(tok, -1, 1), step=st)
        out["loss"].backward()
        model.rewire_step(st)
        model.qk_rewire_step(st)
    assert (model.blocks[0].gadj_m != 0).any()      # gate Adam stepped
    D = cfg.mlp_delta
    for b in model.blocks:
        assert torch.equal(b.adj_track[:, :D], b.adj)     # live mirror
        assert torch.equal(b.qk_adj_track[:, :cfg.qk_delta], b.adj_qk)


def test_state_dict_round_trip_restores_wiring():
    """`adj` and `adj_qk` are what the checkpoint carries only through their
    tracked-set live mirrors (adj) or persistence under rewiring (adj_qk);
    a fresh model must come back with the trained wiring, not its init."""
    cfg = tiny_cfg(qk_rewire=True)
    torch.manual_seed(0)
    a = SeamModel(cfg)
    with torch.no_grad():
        a.blocks[0].adj[:, 1:] = torch.randint(0, cfg.m, (cfg.m, cfg.mlp_delta - 1),
                                               dtype=torch.int32)
        a.blocks[0].adj_track[:, :cfg.mlp_delta] = a.blocks[0].adj
        a.blocks[0].adj_qk[:, 1:] = torch.randint(0, cfg.m, (cfg.m, cfg.qk_delta - 1),
                                                  dtype=torch.int32)
    torch.manual_seed(1)
    b = SeamModel(cfg)
    assert not torch.equal(a.blocks[0].adj, b.blocks[0].adj)
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.blocks[0].adj, b.blocks[0].adj)
    assert torch.equal(a.blocks[0].adj_qk, b.blocks[0].adj_qk)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    with torch.no_grad():
        assert torch.equal(a(tok)["logits"], b(tok)["logits"])
    sd = a.state_dict()
    del sd["hash_M"]
    with pytest.raises(RuntimeError, match="hash_M"):
        SeamModel(cfg).load_state_dict(sd, strict=False)


# the fused gate kernels need K * mlp_delta >= 1024
CUDA_SHAPE = dict(K=128, pool=32, mlp_delta=8, gate_track=16)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_checkpointed_attention_gives_the_same_gradients():
    cfg_a = tiny_cfg(L=2, dtype="fp32", checkpoint_attention=False, **CUDA_SHAPE)
    cfg_b = tiny_cfg(L=2, dtype="fp32", checkpoint_attention=True, **CUDA_SHAPE)
    tok = torch.randint(0, cfg_a.vocab_size, (2, cfg_a.T), device="cuda")
    grads = []
    for cfg in (cfg_a, cfg_b):
        torch.manual_seed(0)
        model = SeamModel(cfg).cuda()
        model(tok, torch.roll(tok, -1, 1))["loss"].backward()
        grads.append({k: v.grad.clone() for k, v in model.named_parameters()
                      if v.grad is not None})
    for k in grads[0]:
        assert torch.allclose(grads[0][k], grads[1][k], atol=1e-5), k


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("mlp", ["gated_sparse"])
def test_cuda_backend_matches_reference(mlp):
    cfg_r = tiny_cfg(L=2, mlp=mlp, dtype="fp32", backend="reference", **CUDA_SHAPE)
    cfg_c = tiny_cfg(L=2, mlp=mlp, dtype="fp32", backend="cuda", **CUDA_SHAPE)
    tok = torch.randint(0, cfg_r.vocab_size, (2, cfg_r.T), device="cuda")
    outs = []
    for cfg in (cfg_r, cfg_c):
        torch.manual_seed(0)
        model = SeamModel(cfg).cuda()
        loss = model(tok, torch.roll(tok, -1, 1))["loss"]
        loss.backward()
        outs.append((loss.item(), model.blocks[0].gadj.grad.clone()))
    # a coarse guard: the fused kernels may resolve EXACT score ties in a
    # different order than the reference (last-ulp summation-order
    # differences). The kernel suites pin exactness up to ties; a wrong
    # kernel moves the loss by O(1), a tie flip by O(1e-3)
    assert abs(outs[0][0] - outs[1][0]) < 1e-2
    ga, gb = outs[0][1].flatten(), outs[1][1].flatten()
    assert torch.dot(ga, gb) / (ga.norm() * gb.norm()) > 0.9


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_reruns_are_bit_identical():
    cfg = tiny_cfg(L=2, dtype="bf16", backend="cuda", **CUDA_SHAPE)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    torch.manual_seed(0)
    model = SeamModel(cfg).cuda()
    a = model(tok, torch.roll(tok, -1, 1))["loss"].item()
    b = model(tok, torch.roll(tok, -1, 1))["loss"].item()
    assert a == b


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_recipe_shape_model_trains_on_cuda():
    """The recipe's per-layer configuration at a small m: every kernel path
    the training recipe exercises (fused selection, kv scan, sparse MLP
    with evidence, evict dump, rewiring) on one micro-batch."""
    cfg = SeamConfig(m=1 << 14, K=128, L=2, T=256, d=1024, pool=32, nu=4,
                     qk_delta=32, qk_k=32, qk_rewire=True, kv_cap=128,
                     C_chunk=256, kv_evict_every=256, unembed_d=1024,
                     mlp_delta=8, sm_delta=32, sm_d2=32, sm_ncap=1024,
                     sm_a1_init="powerlaw", evict_dump=True,
                     evict_fused=True, dtype="bf16", backend="cuda",
                     vocab_size=1024, vocab_size_padded=1024)
    torch.manual_seed(0)
    model = SeamModel(cfg).cuda()
    model._total_steps = 100
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    for st in range(2):
        out = model(tok, torch.roll(tok, -1, 1), step=st)
        assert torch.isfinite(out["loss"])
        out["loss"].backward()
        model.rewire_step(st)
        model.qk_rewire_step(st)
