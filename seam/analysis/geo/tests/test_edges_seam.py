"""Checks of edges_seam.SeamEdges (readout edges ro and their swaps sw:ro) on the real SEAM checkpoint. Run on a GPU
box (plain asserts, numbers printed), from seam/analysis/geo:

    python tests/test_edges_seam.py --ckpt <ckpt_038146_slim.pt> --val val.bin

or main(M) from Python with a model already loaded by models.load_model (a SEAM load takes minutes). A script, not a
pytest module. Tests (country: France; edges: the top of France's ro attribution pool, which ends at ' Paris'):
  0  no cuts == models.SeamModel (first_token_p, score, the control text loss)
  1  ro: cutting every ro edge of f == the model's own readout with f's normalised value, deposits and copy vote
     removed; cutting every ro edge into logit v leaves logit v ~ 0
  2  sw:ro (f, ' Paris', ' Tokyo'): == its formula built from ro cuts on the full logits; one swap per row in a
     batch == each alone; on prompts where f is absent, no change beyond the forward's own run-to-run spread
  3  closed-form ro scores vs the measured single-cut CE change (~50 edges; Pearson r, sign agreement); keys mode
     == pool mode
  4  timings
GPU forwards are not bitwise reproducible run to run (one bf16 step of a logit, 0.125 at |logit| in [16, 32)):
comparisons are read against that spread.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import edges_seam as es  # noqa: E402
from questions import NAMES, capital_items  # noqa: E402
from countries import ENC  # noqa: E402
from edges_common import ce_from_p  # noqa: E402
from models import load_model  # noqa: E402


def tm(f):
    torch.cuda.synchronize()
    t = time.time()
    r = f()
    torch.cuda.synchronize()
    return r, time.time() - t


def main(M):
    E = es.SeamEdges(M)
    mod = E.model
    sel, new = capital_items("pick"), capital_items("unseen")
    names = NAMES
    items = sel["France"]
    many = [it for c in names[:26] for it in sel[c]]
    R = {}

    # ---------------------------------------------------------------- 0: no cuts
    p_ref = M.first_token_p(many)
    p0 = E.first_token_p(many, [[]])[0]
    R["0 first_token_p, max |mine - models|"] = float(np.abs(p0 - p_ref).max())
    sub = many[:12]
    pn_r, ok_r = M.score(sub)
    pn, ok = E.score(sub, [[]])
    R["0 score, max |pn mine - models|, argmax agreement"] = (float(np.abs(pn[0] - pn_r).max()),
                                                             float((ok[0] == ok_r).mean()))
    W = M.w_ctrl.tolist()
    masks = [[1] * len(w) for w in W]
    R["0 token_loss (no cuts) vs models.ctrl_loss"] = (float(E.token_loss(W, masks, [[]])[0]), M.ctrl_loss())
    assert R["0 first_token_p, max |mine - models|"] < 0.02 and R["0 score, max |pn mine - models|, argmax agreement"][0] < 0.03

    A, _ = tm(lambda: E.attribute(items, pool=2000))
    kr, sr = A["ro"]
    x, last = M._prompts([it["prompt"] for it in items])
    n = x.shape[0]
    z = torch.zeros(n, dtype=torch.long, device="cuda")
    none = torch.full((n,), -1, device="cuda")
    real = torch.zeros_like(x, dtype=torch.bool)
    for j, la in enumerate(last):
        real[j, :la + 1] = True
    run = lambda cs, xx=x, rr=z: E._forward(xx, rr, E._prep([cs]))
    with torch.no_grad():
        base = E._forward(x, none, None, cap=True)
        base2 = E._forward(x, none, None)
    fin, dep = E._last
    R["forward run-to-run spread, max |dlogit|"] = (base2 - base)[real].abs().max().item()

    # ---------------------------------------------------------------- 1: ro cuts vs the model's own readout
    f = int(kr[0, 0])
    with torch.no_grad():
        lg_cf = run([("ro", (f, v)) for v in range(E.V)])
    import seam.reference.unembed as ue
    import seam.sparse as sp
    rn_ue, rn_sp = ue.rms_normalize, sp.rms_normalize
    act = [False]                       # the zeroing acts inside the readout only (not in the blocks)

    def rn_zero(idx, val, gain, eps=0.0):
        out = rn_sp(idx, val, gain, eps)
        return torch.where(idx.long() == f, torch.zeros_like(out), out) if act[0] else out
    orig_ev = type(mod)._fused_evict_densify

    def ev_zero(self):
        self._evict_dep = [(a, torch.where(a.long() == f, torch.zeros_like(b), b), c) for a, b, c in self._evict_dep]
        return orig_ev(self)
    saved_un, saved_ev = mod._unembed, mod._fused_evict_densify

    def un_act(*a, **k):
        act[0] = True
        try:
            return saved_un(*a, **k)
        finally:
            act[0] = False
    ue.rms_normalize, sp.rms_normalize = rn_zero, rn_zero
    mod._fused_evict_densify, mod._unembed = ev_zero.__get__(mod), un_act
    try:
        with torch.no_grad():
            lg_rf = E._forward(x, none, None)
    finally:
        ue.rms_normalize, sp.rms_normalize = rn_ue, rn_sp
        mod._fused_evict_densify, mod._unembed = saved_ev, saved_un
    R["1a ro cut-all-of-f vs f removed in the readout: max |dlogit|, effect"] = (
        (lg_cf - lg_rf)[real].abs().max().item(), (base - lg_rf)[real].abs().max().item())
    v = int(kr[0, 1])
    fs = torch.unique(torch.cat([fin[0].reshape(-1)] + ([dep[0].reshape(-1)] if dep is not None else [])).long())
    with torch.no_grad():
        lg_cv = run([("ro", (int(ff), v)) for ff in fs.tolist()])
    R["1b ro cut-all-into-v: max |logit v| after, before"] = (lg_cv[..., v][real].abs().max().item(),
                                                             base[..., v][real].abs().max().item())

    # ---------------------------------------------------------------- 2: swaps
    vo, vn = ENC.encode_ordinary(" Paris")[0], ENC.encode_ordinary(" Tokyo")[0]
    fs4 = [int(kr[i, 0]) for i in range(kr.shape[0]) if int(kr[i, 1]) == vo][:4]
    f = fs4[0]
    with torch.no_grad():
        c_o = base[..., vo] - run([("ro", (f, vo))])[..., vo]
        c_n = base[..., vn] - run([("ro", (f, vn))])[..., vn]
        sw = run([("sw:ro", (f, vo, vn))])
    exp = base.clone()
    exp[..., vo] += c_n - c_o
    exp[..., vn] += c_o - c_n
    R["2a sw:ro vs formula from ro cuts, full vocab: max |dlogit|, effect"] = (
        (sw - exp)[real].abs().max().item(), (sw - base)[real].abs().max().item(), E.describe("sw:ro", (f, vo, vn)))
    sets = [[("sw:ro", (ff, vo, vn))] for ff in fs4]
    with torch.no_grad():
        lb = E._forward(x[:1].repeat(len(sets), 1), torch.arange(len(sets), device="cuda"), E._prep(sets))
        worst = max((lb[i] - E._forward(x[:1], z[:1], E._prep([sets[i]]))[0])[: last[0] + 1].abs().max().item()
                    for i in range(len(sets)))
    R["2b sw:ro one per row vs alone: max |dlogit|"] = worst
    pool = [it for c in names if c != "France" for it in sel[c][:1]]
    absent = []
    with torch.no_grad():
        for i in range(0, len(pool), 32):
            ch = pool[i:i + 32]
            xc, lc = M._prompts([it["prompt"] for it in ch])
            E._forward(xc, torch.full((xc.shape[0],), -1, device="cuda"), None, cap=True)
            fi, de = E._last
            for j in range(len(ch)):
                if not (bool((fi[0][j, : lc[j] + 1] == f).any())
                        or (de is not None and bool((de[0][j, : lc[j] + 1] == f).any()))):
                    absent.append(ch[j])
        absent = absent[:16]
        xa, _ = M._prompts([it["prompt"] for it in absent])
        za = torch.zeros(xa.shape[0], dtype=torch.long, device="cuda")
        b0 = E._forward(xa, za - 1, None)
        b0b = E._forward(xa, za - 1, None)
        b1 = E._forward(xa, za, E._prep([[("sw:ro", (f, vo, vn))]]))
    R["2c sw:ro on prompts without f: n, max |dlogit|, forward rerun"] = (
        len(absent), (b1 - b0).abs().max().item(), (b0b - b0).abs().max().item())

    # ---------------------------------------------------------------- 3: attribution vs measured
    base_ce = ce_from_p(E.first_token_p(items, [[]])[0]).mean()
    N = kr.shape[0]
    pick = list(range(min(30, N))) + (sorted(set(np.linspace(30, N - 1, 20).astype(int).tolist())) if N > 30 else [])
    P = E.first_token_p(items, [[("ro", tuple(int(t) for t in kr[i]))] for i in pick])
    meas = ce_from_p(P).mean(1) - base_ce
    pred = sr[pick].numpy()
    A2 = E.attribute(items, keys={"ro": kr[pick]})
    R["3 ro: pearson r, sign agreement, n, keys-mode max rel diff"] = (
        float(np.corrcoef(pred, meas)[0, 1]), float((np.sign(pred) == np.sign(meas)).mean()), len(pick),
        float((A2["ro"][1] - sr[pick]).abs().max() / sr[pick].abs().max()))
    assert torch.equal(E.target_token("ro", kr[:5]), kr[:5, 1])

    # ---------------------------------------------------------------- 4: timings (warm: each shape once first)
    def warm_tm(f):
        f()
        return tm(f)[1]
    R["4 attribute, 3 prompts, s"] = warm_tm(lambda: E.attribute(items, pool=2000))
    R["4 attribute, 78 prompts (keys mode), s"] = warm_tm(lambda: E.attribute(many, keys={"ro": kr}))
    scr = (sel["France"] + [sel[c][0] for c in names if c != "France"])[:28]
    one = [[("sw:ro", (int(kr[i, 0]), int(kr[i, 1]), vn))] for i in range(256)] + [[]]
    R["4 first_token_p, 257 single-swap sets x 28 prompts, s"] = warm_tm(lambda: E.first_token_p(scr, one))
    R["4 token_loss, 16 sets x 4 x 1,024 tokens, s"] = warm_tm(lambda: E.token_loss(W, masks, one[:16]))
    nest = [[]] + [sum(one[:k], []) for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)]
    q100 = [it for c in names for it in new[c][:2]][:100]
    R["4 score, 15 nested swap sets x 100 prompts x 71 candidates, s"] = warm_tm(lambda: E.score(q100, nest))
    print("\nRESULTS")
    for k_, v_ in R.items():
        print(f"  {k_}: {v_}")
    # each forward is its own run: the comparisons below hold up to the forward's run-to-run spread, which is one
    # bf16 step of the largest logit when two runs differ at all (one pair of runs may happen to agree exactly)
    ulp = 2.0 ** (np.floor(np.log2(R["1b ro cut-all-into-v: max |logit v| after, before"][1])) - 7)
    spread = max(R["forward run-to-run spread, max |dlogit|"], ulp) + 1e-3
    assert R["1a ro cut-all-of-f vs f removed in the readout: max |dlogit|, effect"][0] <= 2 * spread + 0.25
    assert R["2a sw:ro vs formula from ro cuts, full vocab: max |dlogit|, effect"][0] <= 3 * spread
    assert R["2b sw:ro one per row vs alone: max |dlogit|"] <= spread
    assert R["2c sw:ro on prompts without f: n, max |dlogit|, forward rerun"][1] <= spread
    return R


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    a = ap.parse_args()
    main(load_model("seam:" + a.ckpt, a.val))
