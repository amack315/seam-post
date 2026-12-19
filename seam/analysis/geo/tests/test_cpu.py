"""CPU checks of the swap experiment (pytest; no GPU, no model downloads; ~1 minute):

    python -m pytest -q seam/analysis/geo/tests

1. The questions are well formed (every right answer among its options; every swap target a different country whose
   capital starts with a different GPT-2 token).
2. figures.py rebuilds results/results.md and results/sets.json byte for byte from results/sweeps.tgz.
3. The weight-sparse loader (wsparse_model.py) on a tiny random model saved in the released format (final_model.pt +
   beeg_config.json): it loads, and its forward, with the attention rewritten for torch's fused kernel, equals the
   training code's reference attention.

The GPU checks are scripts: tests/test_pipeline.py, tests/test_edges_dense.py, tests/test_edges_seam.py.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import tarfile

import numpy as np
import pytest
import torch

GEO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, GEO)


def test_questions():
    from countries import ENC
    import questions as Q
    for f in (Q.capital_items("pick"), Q.capital_items("unseen"), Q.noname_items(), Q.copy_items("pick"),
              Q.copy_items("unseen"), Q.reverse_items()):
        for its in f.values():
            assert all(it["answer"] in it["cands"] for it in its)
    for fs in (Q.fact_items("pick"), Q.fact_items("unseen")):
        for d in fs.values():
            assert all(it["answer"] in it["cands"] for its in d.values() for it in its)
    P = Q.swap_pairs()
    assert sorted(P) == sorted(Q.NAMES) and sorted(P.values()) == sorted(Q.NAMES)
    ft = lambda c: ENC.encode_ordinary(" " + Q.CAPITAL[c])[0]
    assert all(c != d and ft(c) != ft(d) for c, d in P.items())
    assert P["France"] == "Belgium" and P["Germany"] == "India"       # the pairs named in the write-up


def test_figures_reproduce(tmp_path):
    pytest.importorskip("matplotlib")
    res = os.path.join(GEO, "results")
    with tarfile.open(os.path.join(res, "sweeps.tgz")) as t:
        t.extractall(tmp_path, filter="data")
    out = tmp_path / "out"
    subprocess.run([sys.executable, os.path.join(GEO, "figures.py"), "--in", str(tmp_path / "sweeps"), "--out",
                    str(out)], check=True, capture_output=True)
    for f in ("results.md", "sets.json"):
        assert (out / f).read_bytes() == open(os.path.join(res, f), "rb").read(), f
    for f in ("swap_gpt2.png", "swap_wsparse.png"):
        assert (out / f).stat().st_size > 0


def _tiny_wsparse(d, seed=0):
    from models import HERE  # noqa: F401  (puts the seam/ tree on sys.path)
    from baselines import wsparse as W
    torch.manual_seed(seed)
    c = W.WSConfig(vocab_size=50257, block_size=256, n_layer=2, d_model=64, n_head=4, d_head=16, d_mlp=128,
                   d_pos_emb=8, bigram_rows=64)
    net = W.WSGPT(c)
    with torch.no_grad():
        for p in net.parameters():                # random everything, so the sinks and the position table matter
            p.add_(0.05 * torch.randn_like(p))
        net.bigram_row.copy_(torch.randint(0, 64, (c.vocab_size,)))
    os.makedirs(d, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(d, "final_model.pt"))
    json.dump({**dataclasses.asdict(c), "density": 0.005, "step": 1}, open(os.path.join(d, "beeg_config.json"), "w"))
    return W, net


@pytest.mark.parametrize("T", [40, 200])          # below / above wsparse_model.REF_BELOW: reference / fused attention
def test_wsparse_loader(tmp_path, monkeypatch, T):
    W, ref = _tiny_wsparse(str(tmp_path / "ws"))
    val = tmp_path / "val.bin"
    np.random.default_rng(0).integers(0, 50257, 5000).astype(np.uint16).tofile(val)
    monkeypatch.setattr(W, "sink_attention", W.sink_attention)      # restored after the test
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *a, **k: self)
    import wsparse_model
    m = wsparse_model.WSparseModel(str(tmp_path / "ws"), str(val))
    assert W.sink_attention is wsparse_model.sink_attention_sdpa
    assert m.w_ctrl.shape == (4, 1025)
    x = torch.randint(0, 50257, (3, T))
    with torch.no_grad():
        got = m.model(x)["logits"]
        W.sink_attention = W.sink_attention_ref
        want = ref.eval()(x)
    assert got.shape == want.shape == (3, T, 50257)
    # AbsTopK near-ties can flip a selection at rounding level (wsparse_model.py docstring); on this tiny random
    # model the two attentions agree to float rounding everywhere
    assert (got - want).abs().max().item() < 1e-4


def test_sink_attention_sdpa_matches_reference():
    from models import HERE  # noqa: F401
    from baselines.wsparse import sink_attention_ref
    from wsparse_model import sink_attention_sdpa
    torch.manual_seed(0)
    for T in (130, 300):
        q, k, v = (torch.randn(2, 5, T, 16) for _ in range(3))
        b = torch.randn(5)
        d = (sink_attention_sdpa(q, k, v, b, 0.25) - sink_attention_ref(q, k, v, b, 0.25)).abs().max().item()
        assert d < 1e-5, (T, d)
