"""Decoupled unembed densify width (cfg.unembed_d):
the low-rank-readout lever. unembed_d=None must be the legacy path exactly;
a wider d_u changes only the unembed table, W_U, and the readout GEMM."""

from __future__ import annotations

import torch

from conftest import tiny_cfg


def test_unembed_d_widens_only_the_readout():
    from seam.model import SeamModel
    cfg = tiny_cfg(unembed_d=512)
    model = SeamModel(cfg)                    # asserts analytic param count
    assert model.w_u.shape == (cfg.vocab_size_padded, 512)
    # tables are [m, d/32] int32 bit words
    from seam.attention import code_width
    assert code_width(model.sign_table) == 512
    assert code_width(model.phi_table) == cfg.d   # attention codes untouched
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T))
    out = model(tok, torch.roll(tok, -1, 1))
    out["loss"].backward()
    assert model.w_u.grad.abs().sum() > 0


def test_unembed_d_none_is_legacy():
    from seam.model import SeamModel
    a = SeamModel(tiny_cfg())
    b = SeamModel(tiny_cfg(unembed_d=None))
    for (n0, p0), (n1, p1) in zip(a.state_dict().items(),
                                  b.state_dict().items()):
        assert n0 == n1 and torch.equal(p0, p1), n0


def test_unembed_d_validation():
    import pytest
    with pytest.raises(ValueError):
        tiny_cfg(unembed_d=384)              # not a power of two
