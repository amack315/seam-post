"""Consolidate worker shards, dedupe across workers, upload to the HF hub.

Every --every seconds: read worker shards not yet consumed, drop samples
whose normalized-code hash was already published, route ~0.5% (by hash) to
the validation split, write data/{train,val}-NNNNN.parquet once a buffer
reaches --rows-per-file, and upload them. State (consumed shards, published
hashes, counters) is kept in STATE_DIR so the loop can restart.

Usage: python upload.py --src OUT --stage STAGE --repo OWNER/NAME [--every 900]
       [--final]  (flush partial buffers and exit)
"""
import argparse
import glob
import json
import os
import pickle
import time

import pyarrow as pa
import pyarrow.parquet as pq

COLS = ["text", "ntok", "style", "name", "hash", "model"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--every", type=int, default=900)
    ap.add_argument("--rows-per-file", type=int, default=400_000)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    api = HfApi()   # token from HF_TOKEN or `huggingface-cli login`
    api.create_repo(a.repo, repo_type="dataset", private=False, exist_ok=True)
    os.makedirs(f"{a.stage}/data", exist_ok=True)
    sp = f"{a.stage}/state.pkl"
    st = pickle.load(open(sp, "rb")) if os.path.exists(sp) else {
        "consumed": set(), "hashes": set(), "nfile": {"train": 0, "val": 0},
        "tok": {"train": 0, "val": 0}, "rows": {"train": 0, "val": 0}, "dups": 0}
    buf = {"train": {c: [] for c in COLS}, "val": {c: [] for c in COLS}}
    bp = f"{a.stage}/buf.pkl"
    if os.path.exists(bp):
        buf = pickle.load(open(bp, "rb"))
    while True:
        new = sorted(f for f in glob.glob(f"{a.src}/gpu*.parquet") if f not in st["consumed"])
        for f in new:
            t = pq.read_table(f).to_pydict()
            for i, h in enumerate(t["hash"]):
                if h in st["hashes"]:
                    st["dups"] += 1
                    continue
                st["hashes"].add(h)
                split = "val" if int(h[:6], 16) % 200 == 0 else "train"
                for c in COLS:
                    buf[split][c].append(t[c][i])
            st["consumed"].add(f)
        todo = []
        for split in ("train", "val"):
            lim = a.rows_per_file if split == "train" else a.rows_per_file // 4
            while len(buf[split]["text"]) >= lim or (a.final and buf[split]["text"]):
                k = min(lim, len(buf[split]["text"]))
                chunk = {c: buf[split][c][:k] for c in COLS}
                buf[split] = {c: buf[split][c][k:] for c in COLS}
                fn = f"data/{split}-{st['nfile'][split]:05d}.parquet"
                pq.write_table(pa.table(chunk), f"{a.stage}/{fn}", compression="zstd")
                st["nfile"][split] += 1
                st["tok"][split] += sum(chunk["ntok"])
                st["rows"][split] += k
                todo.append(fn)
        for fn in todo:
            for attempt in range(5):
                try:
                    api.upload_file(path_or_fileobj=f"{a.stage}/{fn}", path_in_repo=fn,
                                    repo_id=a.repo, repo_type="dataset",
                                    commit_message=f"add {fn}")
                    break
                except Exception as e:  # noqa: BLE001
                    print("upload retry", fn, e, flush=True)
                    time.sleep(30 * (attempt + 1))
        pickle.dump(st, open(sp + ".tmp", "wb")); os.replace(sp + ".tmp", sp)
        pickle.dump(buf, open(bp + ".tmp", "wb")); os.replace(bp + ".tmp", bp)
        rec = {"time": time.time(), "uploaded": todo, "tok": st["tok"], "rows": st["rows"],
               "dups": st["dups"], "buffered": {s: len(buf[s]["text"]) for s in buf}}
        print(json.dumps(rec), flush=True)
        if a.final:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
