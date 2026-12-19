"""circuit_gpt.py (node pruning for GPT-style weight-sparse
models) on CPU with a tiny random WSGPT:

  * the adapter's forward equals WSGPT's own forward (reference sink
    attention), and masks = 1 reproduce the unmasked logits exactly;
  * calibration means and mean ablation (random partial masks, all-zero
    masks) against an independent reference: WSGPT's own forward with
    `wsparse.sparsify` wrapped to record / replace each AbsTopK site's
    output (the node locations) and a pre-hook on ln_f (final_resid);
    all-zero masks also against the closed form lm_head(ln_f(mu_final)) +
    bigram;
  * edge counts with every node kept = the nonzeros of the weight
    matrices, residual edges = 10 x d_model for 2 layers;
  * the CLI end to end: calibration, mask training, the bisection, the
    clean-up, JSON fields;
  * with OpenAI's circuit_sparsity importable: their GPT gives the same
    forward, node means and mean ablation as the adapter.
"""

import json
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", ".."))   # seam/
sys.path.insert(0, os.path.join(HERE, ".."))

from baselines import wsparse as WS  # noqa: E402
import circuit_gpt as CG  # noqa: E402

SITE2LOC = {"attn_in": "attn.act_in", "attn_k": "attn.k", "attn_q": "attn.q",
            "attn_v": "attn.v", "attn_out": "attn.resid_delta",
            "mlp_in": "mlp.act_in", "mlp_neuron": "mlp.post_act",
            "mlp_out": "mlp.resid_delta"}


def tiny(seed=0, sink=True):
    torch.manual_seed(seed)
    c = WS.WSConfig(vocab_size=2048, block_size=64, n_layer=2, d_model=64,
                    n_head=4, d_head=16, d_mlp=128, d_pos_emb=8, afrac=0.25,
                    sink=sink)
    m = WS.WSGPT(c)
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.normal_(0, 0.3 if p.dim() > 1 else 0.1)
            if n.endswith(("c_attn.weight", "c_fc.weight", "c_proj.weight")):
                p.mul_(torch.rand_like(p) < 0.4)     # weight sparsity
        for blk in m.transformer.h:
            for ln in (blk.ln_1, blk.ln_2, blk.ln_p1, blk.ln_p2):
                ln.weight.uniform_(0.5, 1.5)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def ref_forward(model, X, fn):
    """WSGPT's own forward, fn(layer, loc, x) -> x applied at every node."""
    L = model.c.n_layer
    calls = [0]
    orig_sp, orig_at = WS.sparsify, WS.sink_attention

    def sp(c, x, site):
        x = orig_sp(c, x, site)
        i = calls[0]
        calls[0] += 1
        return fn(i // 8, SITE2LOC[site], x)
    WS.sparsify, WS.sink_attention = sp, WS.sink_attention_ref
    h = model.transformer.ln_f.register_forward_pre_hook(
        lambda mod, args: (fn(L, CG.FINAL, args[0]),))
    try:
        return model(X)
    finally:
        WS.sparsify, WS.sink_attention = orig_sp, orig_at
        h.remove()


def test_forward_matches_and_ones_exact():
    m = tiny()
    ad = CG.GPTAdapter(m, "wsparse")
    X = torch.randint(0, 2048, (3, 40))
    last = torch.tensor([39, 20, 5])
    mine = ad.forward(X, None, last)
    own = ad.own_logits(X, last)
    torch.testing.assert_close(mine, own, rtol=1e-5, atol=1e-5)
    mu = torch.randn(ad.N)
    ones = ad.forward(X, ad.mask_hook(torch.ones(ad.N), mu), last)
    assert torch.equal(ones, mine)
    # node count: 2 x (2 x 72 + 3 x 64 + 2 x 64 + 128) + 64
    assert ad.N == 2 * (2 * 72 + 3 * 64 + 2 * 64 + 128) + 64


def test_means_and_ablation_vs_reference():
    m = tiny(1)
    ad = CG.GPTAdapter(m, "wsparse")
    XY = torch.randint(0, 2048, (6, 33))
    mu, npos = ad.calibrate(XY, bs=4)
    assert npos == 6 * 32
    acc, cnt = {}, [0]

    def rec(li, loc, x):
        acc[(li, loc)] = acc.get((li, loc), 0) + x.double().sum((0, 1))
        return x
    for i in range(0, 6, 4):
        ref_forward(m, XY[i:i + 4, :-1], rec)
    for (li, loc), (o, n) in ad.slc.items():
        torch.testing.assert_close(mu[o:o + n], (acc[(li, loc)] / npos).float())
    X = torch.randint(0, 2048, (4, 30))
    last = torch.full((4,), 29)
    ar = torch.arange(4)
    g = torch.Generator().manual_seed(3)
    for mk in (torch.zeros(ad.N), (torch.rand(ad.N, generator=g) < 0.5).float()):
        mine = ad.forward(X, ad.mask_hook(mk, mu), last)

        def abl(li, loc, x):
            o, n = ad.slc[(li, loc)]
            return mk[o:o + n] * x + (1 - mk[o:o + n]) * mu[o:o + n]
        ref = ref_forward(m, X, abl)[ar, last]
        torch.testing.assert_close(mine, ref, rtol=1e-5, atol=1e-5)
    # all ablated: only the final residual's mean and the bigram remain
    o, n = ad.slc[(ad.L, CG.FINAL)]
    closed = (m.lm_head(m.transformer.ln_f(mu[o:o + n]))[None]
              + m.bigram_table[X[ar, last]])
    zero = ad.forward(X, ad.mask_hook(torch.zeros(ad.N), mu), last)
    torch.testing.assert_close(zero, closed, rtol=1e-5, atol=1e-5)


def test_edges_all_kept():
    m = tiny(2)
    ad = CG.GPTAdapter(m, "wsparse")
    E, per = CG.edges(ad, torch.ones(ad.N, dtype=torch.bool))
    W = ad.W
    nzc = lambda t: int((t != 0).sum())
    exp = {"q": 0, "k": 0, "v": 0, "v_out": 0, "mlp_in": 0, "mlp_out": 0}
    for blk in m.transformer.h:
        Wa = blk.attn.c_attn.weight
        exp["q"] += nzc(Wa[:W])
        exp["k"] += nzc(Wa[W:2 * W])
        exp["v"] += nzc(Wa[2 * W:])
        exp["v_out"] += nzc(blk.attn.c_proj.weight)
        exp["mlp_in"] += nzc(blk.mlp.c_fc.weight)
        exp["mlp_out"] += nzc(blk.mlp.c_proj.weight)
    for k, v in exp.items():
        assert E[k] == v, k
    assert E["resid"] == 10 * ad.d
    assert E["qk_pairs"] == 2 * W
    # nothing kept: no edges
    E0, _ = CG.edges(ad, torch.zeros(ad.N, dtype=torch.bool))
    assert E0["total"] == 0


def _fixtures(tmp_path):
    m = tiny(4)
    ck = tmp_path / "ck"
    ck.mkdir()
    cfg = dict(vars(m.c)) if not hasattr(m.c, "__dataclass_fields__") \
        else {k: getattr(m.c, k) for k in m.c.__dataclass_fields__}
    cfg.update(flash=True, density=0.4, embed_density=1.0, step=123)
    json.dump(cfg, open(ck / "beeg_config.json", "w"))
    torch.save(m.state_dict(), ck / "final_model.pt")
    rng = np.random.default_rng(0)
    rng.integers(0, 2047, 4000).astype(np.uint16).tofile(tmp_path / "train.bin")
    with open(tmp_path / "tasks.jsonl", "w") as f:
        for t in ("ta", "tb"):
            for i in range(16):
                n = int(rng.integers(10, 80))       # some > T: truncated
                r, w = (11, 22) if i < 8 else (22, 11)
                f.write(json.dumps({"task": t, "idx": i, "ids":
                                    rng.integers(0, 2047, n).tolist(),
                                    "right": r, "wrong": w,
                                    "group": "ab"[i % 2]}) + "\n")
    return m, ck


def test_cli_end_to_end(tmp_path):
    m, ck = _fixtures(tmp_path)
    out = tmp_path / "out"
    CG.main(["--model", "wsparse", "--ckpt", str(ck), "--tag", "t",
             "--task-file", str(tmp_path / "tasks.jsonl"), "--tasks", "all",
             "--train", str(tmp_path / "train.bin"), "--out", str(out),
             "--n-cal", "4", "--ks", "1e-3,1e-2", "--steps", "3",
             "--bs", "4", "--group-k", "3", "--polish-secs", "30",
             "--final-polish-secs", "30", "--device", "cpu"])
    for t in ("ta", "tb"):
        R = json.load(open(out / f"t_{t}.json"))
        assert R["step"] == 123 and R["loss_kind"] == "binary"
        assert R["sanity_ones_maxabs"] == 0.0
        assert R["sanity_model_maxabs"] < 1e-4
        assert R["n_train"] + R["n_test"] + R["n_dropped_model_wrong"] == 16
        assert R["n_truncated"] > 0 or t == "tb"
        assert len(R["runs"]) == 2
        # the kept channels are stored for the task's best run only
        kept = [rr for rr in R["runs"] if "circuit" in rr]
        assert len(kept) == 1 and kept[0]["k"] == R["best_k"]
        assert sum(len(v) for v in kept[0]["circuit"].values()) == kept[0]["n"]
        assert set(kept[0]["circuit"]) >= {"0.attn.act_in", "1.mlp.post_act",
                                           "final_resid"}
        for rr in R["runs"]:
            assert rr["size"]["total"] == rr["n"]
            assert rr["edges"]["total"] == rr["edges"]["weight"] + \
                rr["edges"]["resid"]
            for key in ("circuit_train", "circuit_test", "deleted_test",
                        "deleted_train"):
                assert {"loss", "acc", "loss_binary"} <= set(rr[key])
            assert rr["circuit_train"]["loss"] <= R["target"] or \
                rr["n"] == R["n_nodes_total"]
        assert R["best_k"] in (1e-3, 1e-2)
    assert (out / "t_means_gpt.pt").exists()


def _their_gpt():
    """OpenAI's GPT (circuit_sparsity/inference/gpt.py), importable from
    PYTHONPATH or $CIRCUIT_SPARSITY_DIR; blobfile (used only by their
    loader) stubbed if missing."""
    import importlib
    import sys
    import types
    d = os.environ.get("CIRCUIT_SPARSITY_DIR")
    if d and d not in sys.path:
        sys.path.insert(0, d)
    sys.modules.setdefault("blobfile", types.ModuleType("blobfile"))
    try:
        gpt = importlib.import_module("circuit_sparsity.inference.gpt")
        hu = importlib.import_module("circuit_sparsity.inference.hook_utils")
    except Exception as e:                               # pragma: no cover
        pytest.skip(f"circuit_sparsity not importable: {e}")
    return gpt, hu


def test_their_gpt_same_nodes_as_their_hooks():
    """A WSGPT state dict loaded into their GPT (sink, cat_pos_emb, bigram,
    all 8 AbsTopK sites): the csp adapter equals their forward and the
    WSGPT adapter; node means equal their hook_recorder's tensors at the
    released location names; mean ablation through their `interventions`
    equals the adapter's masks."""
    gpt, hu = _their_gpt()
    w = tiny(5)
    c = w.c
    g = gpt.GPT(gpt.GPTConfig(
        block_size=c.block_size, vocab_size=c.vocab_size, n_layer=c.n_layer,
        n_head=c.n_head, d_head=c.d_head, d_model=c.d_model, rms_norm=True,
        afrac=c.afrac, afrac_loctypes=c.afrac_loctypes, tied_unembed=False,
        d_mlp=c.d_mlp, enable_bigram_table=True, learnable_bigram_table=True,
        d_pos_emb=c.d_pos_emb, flash=True, sink=True,
        grad_checkpointing=False))
    r = g.load_state_dict(w.state_dict(), strict=False)
    assert not r.missing_keys and not r.unexpected_keys
    g.eval()
    for p in g.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        g.final_logits_bias.normal_()
    ag, aw = CG.GPTAdapter(g, "csp"), CG.GPTAdapter(w, "wsparse")
    X = torch.randint(0, 2048, (3, 40))
    last = torch.tensor([39, 10, 3])
    ar = torch.arange(3)
    a = ag.forward(X, None, last)
    # fp32 rounding, not bitwise: the adapter and their forward order a few
    # operations differently (2.4e-7 on torch 2.14)
    torch.testing.assert_close(a, ag.own_logits(X, last), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(a - g.final_logits_bias,
                               aw.forward(X, None, last))
    # calibrate reads XY[:, :-1]: X plus one dummy column
    mu, _ = ag.calibrate(torch.cat([X, X[:, :1]], 1), bs=3)
    with torch.no_grad(), hu.hook_recorder() as rec:
        g(X)
    for name, _, _, o, n in ag.loc_slices():
        torch.testing.assert_close(mu[o:o + n],
                                   rec[name].double().mean((0, 1)).float())
    mk = (torch.rand(ag.N, generator=torch.Generator().manual_seed(0))
          < 0.6).float()
    iv = {}
    for name, _, _, o, n in ag.loc_slices():
        iv[name] = (lambda t, o=o, n=n: mk[o:o + n] * t
                    + (1 - mk[o:o + n]) * mu[o:o + n])
    with torch.no_grad(), hu.hook_recorder(regex="^$", interventions=iv):
        theirs = g(X)[0][ar, last]
    mine = ag.forward(X, ag.mask_hook(mk, mu), last)
    assert (mine - a).abs().max() > 1e-2          # the masks do something
    torch.testing.assert_close(mine, theirs, rtol=1e-5, atol=1e-5)
