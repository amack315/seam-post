"""File-parallel data preparation for long runs.

`train.data prepare` tokenizes through one parent process (it reads each
parquet file, hands documents to a pool and writes the results in order),
which caps it at about 3.3M tokens/s however many cores the machine has (3e9
tokens in 15 min at 96 processes). Here every parquet file is ONE worker's
whole job: download, tokenize (tiktoken's own thread pool), write a part
file, delete the parquet. The parent only concatenates the parts in shard
order, so the output is deterministic given the shard list.

    python -m train.data_parallel --out ../data/fineweb-edu-100bt-30b \
        --name sample-100BT --max-tokens 3e10 --workers 48 \
        --val-from ../data/fineweb-edu-10bt/val.bin

`--val-from` copies an existing val.bin (so val losses stay comparable with
the reference runs, which all read the sample-10BT val split) and DROPS
from the training stream every document whose token sequence equals one of
its documents: the samples of FineWeb-Edu overlap, and a val document left
in train.bin would be trained on. Without it no val split is written.

train.bin ends at the end of the first file that reaches --max-tokens
(whole files, not cut at the cap). Same format as train.data: uint16 GPT-2
BPE, EOT after every document.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from multiprocessing import Pool

import numpy as np

EOT = 50256
_CFG: dict = {}


def _val_hashes(path: str) -> set:
    v = np.fromfile(path, dtype=np.uint16)
    ends = np.flatnonzero(v == EOT)
    out, a = set(), 0
    for e in ends.tolist():
        out.add(hashlib.blake2b(v[a:e + 1].tobytes(), digest_size=12).digest())
        a = e + 1
    return out


def _one(job):
    k, fn = job
    import pyarrow.parquet as pq
    import tiktoken
    from huggingface_hub import hf_hub_download
    c = _CFG
    part = os.path.join(c["parts"], f"{k:05d}.bin")
    done = part + ".json"
    if os.path.exists(done):                 # a rerun skips finished files
        return k, json.load(open(done))
    for attempt in range(6):
        try:
            path = hf_hub_download(c["dataset"], fn, repo_type="dataset",
                                   local_dir=os.path.join(c["dl"], f"{k:05d}"))
            break
        except Exception as e:               # noqa: BLE001
            if attempt == 5:
                raise
            print(f"[{k}] download retry {attempt}: {type(e).__name__}",
                  flush=True)
            time.sleep(10 * (attempt + 1))
    enc = tiktoken.get_encoding("gpt2")
    held = _val_hashes(c["val_from"]) if c["val_from"] else set()
    n = docs = dropped = 0
    pf = pq.ParquetFile(path)
    with open(part + ".tmp", "wb") as f:
        for b in pf.iter_batches(batch_size=4096, columns=["text"]):
            texts = b.column("text").to_pylist()
            for ids in enc.encode_ordinary_batch(texts,
                                                 num_threads=c["threads"]):
                ids.append(EOT)
                a = np.array(ids, dtype=np.uint16).tobytes()
                docs += 1
                if held and hashlib.blake2b(a, digest_size=12).digest() in held:
                    dropped += 1
                    continue
                f.write(a)
                n += len(ids)
    os.replace(part + ".tmp", part)
    shutil.rmtree(os.path.join(c["dl"], f"{k:05d}"), ignore_errors=True)
    r = {"file": fn, "tokens": n, "docs": docs, "dropped_val_docs": dropped}
    json.dump(r, open(done, "w"))
    return k, r


def _init(cfg):
    _CFG.update(cfg)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--name", default="sample-100BT")
    p.add_argument("--max-tokens", type=float, required=True)
    p.add_argument("--workers", type=int, default=48,
                   help="parquet files in flight at once")
    p.add_argument("--threads", type=int, default=4,
                   help="tokenizer threads per file")
    p.add_argument("--files", type=int, default=0,
                   help="shards to process (0 = estimate from the first "
                        "finished file, with a margin)")
    p.add_argument("--val-from", default="")
    args = p.parse_args()

    from huggingface_hub import HfApi
    prefix = (args.name.replace("sample-", "sample/") + "/"
              if args.name.startswith("sample-") else args.name + "/")
    shards = sorted(f for f in HfApi().list_repo_files(
        args.dataset, repo_type="dataset")
        if f.startswith(prefix) and f.endswith(".parquet"))
    print(f"{len(shards)} parquet files under {prefix}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    cfg = {"dataset": args.dataset, "parts": os.path.join(args.out, "_parts"),
           "dl": os.path.join(args.out, "_dl"), "val_from": args.val_from,
           "threads": args.threads}
    os.makedirs(cfg["parts"], exist_ok=True)
    os.makedirs(cfg["dl"], exist_ok=True)

    total, recs, t0 = 0, [], time.time()
    nfiles = args.files or min(len(shards), args.workers)
    with Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool, \
            open(os.path.join(args.out, "train.bin"), "wb") as out:
        k0 = 0
        while total < args.max_tokens and k0 < len(shards):
            jobs = list(enumerate(shards))[k0:k0 + nfiles]
            for k, r in pool.imap(_one, jobs):
                if total >= args.max_tokens:
                    continue                 # finished but not needed
                with open(os.path.join(cfg["parts"], f"{k:05d}.bin"), "rb") as f:
                    shutil.copyfileobj(f, out, 64 << 20)
                # the part is in train.bin now: free its disk
                os.remove(os.path.join(cfg["parts"], f"{k:05d}.bin"))
                os.remove(os.path.join(cfg["parts"], f"{k:05d}.bin.json"))
                total += r["tokens"]
                recs.append(r)
                print(f"file {k + 1}: +{r['tokens']/1e9:.3f}B -> "
                      f"{total/1e9:.2f}B tokens, {r['dropped_val_docs']} val "
                      f"docs dropped, {time.time() - t0:.0f}s", flush=True)
            k0 += nfiles
            if total < args.max_tokens and recs:
                per = total / len(recs)
                nfiles = int((args.max_tokens - total) / per) + 2
    nval = 0
    if args.val_from:
        shutil.copyfile(args.val_from, os.path.join(args.out, "val.bin"))
        nval = os.path.getsize(args.val_from) // 2
    meta = {"dataset": args.dataset, "name": args.name, "dtype": "uint16",
            "eot": EOT, "train": total, "val": nval,
            "val_from": args.val_from, "files": recs}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    shutil.rmtree(cfg["parts"], ignore_errors=True)
    shutil.rmtree(cfg["dl"], ignore_errors=True)
    print(f"done: train {total} val {nval} "
          f"dropped {sum(r['dropped_val_docs'] for r in recs)} "
          f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
