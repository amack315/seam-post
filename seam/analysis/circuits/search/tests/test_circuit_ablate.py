"""circuit_lib's "const" / "zero" stream-node ablation on a tiny CPU model
with the code model's structure (circuit_ablate_check.py):
masks 1 = the model; single pruned core features (layers 0, 1, L/2 and
the readout) against the slow reference that widens the stream by one
slot holding the constant; the truncation of the virtual set in the
attention's selections against no truncation; all masks 0 under "const"
leaves the logits position-independent."""
import os
import sys

import pytest
import torch

AN = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, AN)


@pytest.fixture(autouse=True)
def _pos_sel(monkeypatch):
    monkeypatch.setenv("SEAM_POS_SEL", "ncap,gate,attn")
    # the tiny model lives on the CPU: the reference paths, also on a
    # machine with a GPU (the Triton kernels take only GPU tensors)
    monkeypatch.setenv("SEAM_CIRC_REF", "1")
    yield


@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_const_ablation(beta):
    import circuit_ablate_check as C
    import circuit_lib as CL
    model = C.tiny_model(**({"push_beta_init": beta, "push_beta_learn": True}
                            if beta else {}))
    circ = CL.Circ(model, ablate="const")
    g = torch.Generator().manual_seed(5)
    XY = torch.randint(0, model.cfg.vocab_size, (24, model.cfg.T + 1),
                       generator=g)
    circ.calibrate(XY)
    R = C.run_checks(model, circ, C.tiny_items(model, 8), log=lambda s: None)
    # every node kept == the model: bitwise with the static push, at fp32
    # rounding with a learned push beta (7e-7 on torch 2.14, in all three
    # modes, already at the commit that added this test)
    for m in ("present", "const", "zero"):
        assert R[f"ones_{m}_maxabs"] <= (1e-5 if beta else 0)
    assert len(R["ref"]) >= 3
    for e in R["ref"]:
        assert e["const_vs_ref_maxabs"] < 1e-4, e
        assert e["const_vs_model_maxabs"] > 1e-2, e     # a real change
    for e in R["trunc"]:
        assert e["maxabs"] < 1e-4, e
    assert R["spread_all0_const"][0] < 1e-5 * R["spread_model"][0] + 1e-6
