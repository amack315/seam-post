"""The MLP's residual is matched BY FEATURE ID, in the reference path as in
the fused kernel.

An MLP output j carries over the input stream's value of feature j (0 when
j was not in the input). cuda/gate_fwd.cu finds that value by id; the
reference (reference/gate.gate_scores) attached every
input's value to the TARGET of its row's slot 0 in an earlier version. The two
agree while slot 0 of every active row is the identity edge, which is all
the site suites and the single-channel model tests ever fed them. Under
head-labelled attention (the recipe) an attention row (i, h) has core
feature i at slot 0 (heads.init_head_gate), so the reference added the
attention entry's value to core i as a second residual: reference-backend
loss 24-27 nats on a trained recipe checkpoint that the kernels read at
3.42. Nothing compared the two backends at a head configuration.

CPU: the reference against a brute-force statement of the rule, at the
site and through a head model. GPU: the two backends on one head model
whose attention slots hold values of the trained size.
"""

import pytest
import torch

from seam.config import SeamConfig
from seam.model import SeamModel
from seam.reference.gate import gate_scores
from seam.reference.gated_sparse_mlp import sparse_mlp2_site

CUDA = torch.cuda.is_available()


def _head_cfg(**kw):
    """Two channels: K_core core slots + attention slots whose rows of the
    gate have a core id, not themselves, at slot 0. K * mlp_delta = 1024
    is the fused gate kernel's smallest shape."""
    base = dict(attn_heads=3, m_core=2048, K=128, K_core=64, L=2, T=64,
                d=64, vocab_size=300, vocab_size_padded=320, embed_win=1,
                pool=8, key_attn=2, nu=2, qk_k=16, qk_delta=4, pos_window=6,
                pos_k=4, pos_out=8, out_kc=4, C_chunk=32, kv_evict_every=32,
                kv_cap=16, mlp="gated_sparse", sm_nh=256, sm_delta=4,
                sm_d2=4, mlp_delta=8, gate_track=16, unembed_d=64,
                dtype="fp32", rewire=False, backend="reference")
    base.update(kw)
    return SeamConfig(**base)


def _trained_like(model, seed=0):
    """Give the attention slots values and their gate rows weights of the
    size a trained model has (at init both are ~0 and the two rules for
    the residual give the same stream to within the test tolerances)."""
    g = torch.Generator().manual_seed(seed)
    mc = model.cfg.m_core
    with torch.no_grad():
        for b in model.blocks:
            b.gamma_attn.fill_(1.0)
            b.gamma_pos.fill_(1.0)
            b.gadj[mc:] = torch.randn(b.gadj[mc:].shape, generator=g) * 0.3


def _streams(model, tok):
    """(MLP input, MLP output) of every block: [(idx2, val2, ic, vc)]."""
    rec = []
    for b in model.blocks:
        orig = b._mlp_sparse

        def wrap(idx2, val2, ev, step, k_out=None, _o=orig):
            ic, vc = _o(idx2, val2, ev, step, k_out=k_out)
            rec.append((idx2.detach().cpu(), val2.detach().double().cpu(),
                        ic.detach().cpu(), vc.detach().double().cpu()))
            return ic, vc
        b._mlp_sparse = wrap
    with torch.no_grad():
        out = model(tok, torch.roll(tok, -1, 1))
    return rec, out["loss"].item()


def _carried(idx_in, val_in, idx_out):
    """The input's value of every output id (0 where absent), by id."""
    hit = idx_out[..., :, None] == idx_in[..., None, :]
    return (hit.to(val_in.dtype) * val_in[..., None, :]).sum(-1)


def _assert_carried(y, want, atol, what="site"):
    """y is the carried value. Under a signed output selection (the
    process's SEAM_POS_SEL lists "gate", kernels/selmode.py) the site
    zeroes an output whose gate or value is not positive, so there y is
    the carried value or an exact 0, and never negative."""
    from seam.kernels import selmode
    ok = (y - want).abs() <= atol
    if selmode.on("gate"):
        assert (y >= 0).all()
        assert (y != 0).any(), "every output was zeroed"
        ok = ok | (y == 0)
    assert ok.all(), (f"{what}: max residual error "
                      f"{(y - want).abs()[~ok].max().item():.3g}")


def test_gate_scores_residual_is_by_id():
    """Rows whose slot 0 is NOT the identity: a candidate's residual is the
    input value of that id, whichever row and slot proposed it."""
    g = torch.Generator().manual_seed(0)
    m, K, D, N = 512, 16, 4, 64
    adj = torch.randint(0, m // 2, (m, D), generator=g, dtype=torch.int32)
    adj[: m // 2, 0] = torch.arange(m // 2, dtype=torch.int32)
    # rows >= m/2 ("attention rows"): slot 0 an arbitrary lower-half id
    gadj = torch.randn(m, D, generator=g, dtype=torch.float64)
    idx = torch.stack([torch.randperm(m, generator=g)[:K].sort().values
                       for _ in range(N)]).to(torch.int32)
    val = torch.randn(N, K, generator=g, dtype=torch.float64)
    cand, _gate, res, _last = gate_scores(idx, val, torch.ones(
        m, dtype=torch.float64), adj, gadj)
    assert (idx >= m // 2).any()
    assert torch.equal(res, _carried(idx, val, cand))


def test_site_with_silent_mlp_returns_the_carried_values():
    """gamma_p = gamma = 0: y_j is the residual alone, so the site must
    return exactly the input's value of every selected id."""
    g = torch.Generator().manual_seed(1)
    m, K, D, N, nh = 512, 16, 4, 64, 64
    adj = torch.randint(0, m // 2, (m, D), generator=g, dtype=torch.int32)
    adj[: m // 2, 0] = torch.arange(m // 2, dtype=torch.int32)
    gadj = torch.randn(m, D, generator=g, dtype=torch.float64)
    a1 = torch.randint(0, nh, (m, D), generator=g, dtype=torch.int32)
    g1 = torch.randn(m, D, generator=g, dtype=torch.float64)
    idx = torch.stack([torch.randperm(m, generator=g)[:K].sort().values
                       for _ in range(N)]).to(torch.int32)
    val = torch.randn(N, K, generator=g, dtype=torch.float64)
    z = torch.zeros((), dtype=torch.float64)
    oi, y = sparse_mlp2_site(idx, val, torch.ones(m, dtype=torch.float64),
                             adj, gadj, a1, g1, a1.clone(), g1.clone(), z, z,
                             n_h=nh, gate=True, k_out=K // 2)
    _assert_carried(y, _carried(idx, val, oi), 0.0)


def test_head_model_reference_mlp_carries_core_values_only():
    """Through a head model (CPU, reference backend) with the MLP's own
    write switched off: every core value after the MLP is the value that
    core id had before it. The slot-0 rule added the attention entries'
    values on top."""
    torch.manual_seed(0)
    cfg = _head_cfg()
    model = SeamModel(cfg)
    _trained_like(model)
    with torch.no_grad():
        for b in model.blocks:
            b.gamma_mlp.zero_()
            b.gamma_p.zero_()
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    rec, _ = _streams(model, tok)
    Kc = cfg.K_core
    for li, (i2, v2, ic, vc) in enumerate(rec):
        attn = v2[..., Kc:]
        assert (attn != 0).float().mean() > 0.02, "attention slots are empty"
        _assert_carried(vc, _carried(i2, v2, ic), 1e-6, f"layer {li}")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_head_model_backends_agree():
    """The fused MLP site against the reference on one head model with
    trained-size attention values: the same ids out of every block's MLP
    (up to rows with a tie at the cut) and the same values. Runs in the
    process's selection mode (a compile-time mode of the kernels):
    tests/test_pos_sel.py starts it in each signed mode, the recipe's
    `all` among them."""
    import os
    cfg = _head_cfg(pos_sel=os.environ.get("SEAM_POS_SEL", ""))
    torch.manual_seed(0)
    model = SeamModel(cfg).cuda()
    _trained_like(model)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    out = {}
    for be in ("reference", "cuda"):
        cfg.backend = be
        out[be] = _streams(model, tok)
        for b in model.blocks:
            del b._mlp_sparse              # drop the recording wrapper
    assert abs(out["reference"][1] - out["cuda"][1]) < 1e-2
    for li, (r, c) in enumerate(zip(out["reference"][0], out["cuda"][0])):
        same = (r[2] == c[2]).all(-1)
        assert same.float().mean() > 0.98, f"layer {li}: supports differ"
        err = (r[3] - c[3])[same].abs().max().item()
        assert err < 1e-4, f"layer {li}: values differ by {err:.3g}"
        if li == 0:
            # the comparison bites: the MLP input is the same and holds
            # attention values
            assert torch.equal(r[0], c[0])
            assert (r[1][..., cfg.K_core:] != 0).float().mean() > 0.02
