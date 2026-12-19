"""Eviction dump (cfg.evict_dump): evicted
incumbents' values survive in a hashed readout accumulator."""

from __future__ import annotations

import torch

from conftest import tiny_cfg


def test_evicted_values_mask():
    from seam.sparse import evicted_values
    old = torch.tensor([[1, 4, 7, 9]], dtype=torch.int32)
    v = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    new = torch.tensor([[4, 5, 9, 11]], dtype=torch.int32)
    out = evicted_values(old, v, new)
    assert torch.equal(out, torch.tensor([[1.0, 0.0, 3.0, 0.0]]))


def test_model_evict_dump_trains_and_alpha_gets_grad():
    from seam.model import SeamModel
    cfg = tiny_cfg(evict_dump=True)
    model = SeamModel(cfg)          # asserts analytic param count
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    out = model(tok, torch.roll(tok, -1, 1))
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    g = model.blocks[0].evict_alpha.grad
    assert g is not None and torch.isfinite(g).all()
    assert model._evict_E is None            # cleared after forward


def test_alpha_zero_matches_baseline_logits():
    from seam.model import SeamModel
    cfg0 = tiny_cfg()
    cfg1 = tiny_cfg(evict_dump=True)
    m0, m1 = SeamModel(cfg0), SeamModel(cfg1)
    with torch.no_grad():
        for b in m1.blocks:
            b.evict_alpha.zero_()
    tok = torch.randint(0, cfg0.vocab_size, (2, cfg0.T))
    with torch.no_grad():
        l0 = m0(tok)["logits"]
        l1 = m1(tok)["logits"]
    assert torch.equal(l0, l1)


def test_fused_alpha_zero_matches_baseline_logits():
    from seam.model import SeamModel
    cfg0 = tiny_cfg()
    cfg1 = tiny_cfg(evict_dump=True, evict_fused=True)
    m0, m1 = SeamModel(cfg0), SeamModel(cfg1)
    with torch.no_grad():
        for b in m1.blocks:
            b.evict_alpha.zero_()
    tok = torch.randint(0, cfg0.vocab_size, (2, cfg0.T))
    with torch.no_grad():
        l0 = m0(tok)["logits"]
        l1 = m1(tok)["logits"]
    assert torch.equal(l0, l1)


def test_fused_matches_naive_logits_and_grads():
    """cfg.evict_fused is the same math as the naive path modulo fp
    summation order (48 accumulator adds vs one fused densify)."""
    from seam.model import SeamModel
    torch.manual_seed(0)
    cfg_n = tiny_cfg(evict_dump=True)
    cfg_f = tiny_cfg(evict_dump=True, evict_fused=True)
    torch.manual_seed(7)
    mn = SeamModel(cfg_n)
    torch.manual_seed(7)
    mf = SeamModel(cfg_f)
    for pn, pf in zip(mn.parameters(), mf.parameters()):
        assert torch.equal(pn, pf)
    tok = torch.randint(0, cfg_n.vocab_size, (2, cfg_n.T))
    tgt = torch.roll(tok, -1, 1)
    ln = mn(tok, tgt)["loss"]
    lf = mf(tok, tgt)["loss"]
    assert torch.allclose(ln, lf, rtol=1e-5, atol=1e-6)
    ln.backward()
    lf.backward()
    for (nn_, pn), (nf, pf) in zip(mn.named_parameters(),
                                   mf.named_parameters()):
        if pn.grad is None:
            assert pf.grad is None, nn_
            continue
        assert torch.allclose(pn.grad, pf.grad, rtol=1e-4, atol=1e-6), nn_
    assert mf._evict_dep is None and mf._evict_E is None
