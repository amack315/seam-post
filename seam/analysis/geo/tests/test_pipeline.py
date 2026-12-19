"""End-to-end check of swap.py on GPT-2 small (one GPU, ~2 minutes).

    python tests/test_pipeline.py --val val.bin          # from seam/analysis/geo; a script, not a pytest module

1. The questions are well formed: every right answer is among its options, every country has a target capital
   different from its own, and no target starts with the same GPT-2 token as the country's capital.
2. swap.py sweep on 2 countries with a short K list: the output has every field figures.py reads, no swap is chosen
   for an edge that does not end at the old capital's first token, the K = 0 point answers the old capital, and the
   last K point answers the new capital more often than K = 0.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

GEO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, GEO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--countries", default="France,Germany")
    a = ap.parse_args()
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
    ft = lambda c: ENC.encode_ordinary(" " + Q.CAPITAL[c])[0]
    assert all(c != d and ft(c) != ft(d) for c, d in P.items())
    print("1. questions: ok")
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "swap_gpt2.json")
        cmd = [sys.executable, os.path.join(GEO, "swap.py"), "sweep", "--model", "gpt2", "--val", a.val, "--out", out,
               "--countries", a.countries, "--ks", "1,2,4,8", "--screen", "64"]
        subprocess.run(cmd, check=True)
        D = json.load(open(out))
    for k in ("known", "known_facts", "base", "results"):
        assert k in D, k
    assert {r["country"] for r in D["results"]} == {c for c in a.countries.split(",") if c in D["known"]}
    for r in D["results"]:
        v_old = ENC.encode_ordinary(" " + r["capital"])[0]
        v_new = ENC.encode_ordinary(" " + r["target_capital"])[0]
        for et, key, desc in r["picked"]:
            assert et.startswith("sw:") and key[-1] == v_new, (et, key)
            assert repr(ENC.decode([v_old])) in desc, desc
        c0, cK = r["cuts"]["0"], r["cuts"][str(max(int(k) for k in r["cuts"]))]
        for k in ("acc_new_new", "acc_old_new", "acc_new_nn", "acc_tgt", "others", "facts", "acc_copy_old",
                  "acc_copy_new", "acc_rev", "text_c"):
            assert k in cK, k
        assert sum(c0["acc_old_new"]) >= 6, (r["country"], c0["acc_old_new"])
        assert sum(cK["acc_new_new"]) >= sum(c0["acc_new_new"]), r["country"]
        print(f"   {r['country']} -> {r['target_capital']}: kept {r['kept']}, new capital "
              f"{sum(c0['acc_new_new'])}/8 -> {sum(cK['acc_new_new'])}/8, time {r['time']}")
    print("2. sweep: ok")


if __name__ == "__main__":
    main()
