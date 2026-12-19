"""Data pipeline (spec §4): documents concatenated with an end-of-text token,
pre-tokenized to memmapped uint16 `train.bin` / `val.bin`, plus `meta.json`
(tokenizer, vocabulary size, end-of-text id, token counts). Plain causal
masking, no doc-boundary masking. Deterministic given seed. The tokenizer is
`--tokenizer` (train/tokenizers.py: gpt2, tinypython_2k, or a fitted
tokenizer's .json file as `file:<path>`); the trainer reads the vocabulary
size from meta.json. A fitted tokenizer's file is copied into the data
directory and meta.json records its name and sha256 (`tokenizer_file`,
`tokenizer_sha256`), so the directory alone decodes its tokens
(tokenizers.for_data).

Prepare FineWeb-Edu (run once, ~30 GB HF cache + ~20 GB shards):
    python -m train.data prepare --out data/fineweb-edu-10bt
and with a tokenizer fitted by `python -m train.tokenizers fit`:
    python -m train.data prepare --out ../data/fineweb-edu-bpe2k \
        --tokenizer file:../data/tok/fineweb_bpe_2k.json --max-tokens 3e9 \
        --num-proc 96 --dl-workers 12

Prepare a dataset that ships its own train / validation parquet files
(`prepare-files`): every train file's rows are shuffled (seeded by file
index), tokenized and concatenated; the validation files likewise go to
val.bin. Files are processed in parallel and written in name order, so the
output is deterministic. E.g. the synthetic simple-Python corpus:
    python -m train.data prepare-files --dataset aemack/simple-python-synth \
        --tokenizer tinypython_2k --out ../data/simple-python-synth
`--dataset` may also be a local directory: the globs then match file paths
relative to it (.parquet, .jsonl with a `--text-col` field, or .txt files,
one document each), and the files are read in place.

Load:
    loader = ShardSampler("data/fineweb-edu-10bt/train.bin", T=2048, seed=0, rank=r, world=w)
    x, y = loader.sample(batch_size, step)   # deterministic in (seed, rank, step)
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import torch

from train import tokenizers

EOT = 50256  # GPT-2 <|endoftext|>, appended after every document
VAL_EVERY = tokenizers.VAL_EVERY   # every 200th doc -> val shard (held-out, spec §9)
VAL_TOKEN_TARGET = 60_000_000

_tok = "gpt2"   # the tokenizer of `prepare`'s pool workers (_init_tok)
_enc = None
_eot = EOT


def _init_tok(name: str) -> None:
    global _tok, _enc
    _tok, _enc = name, None


def _encode(text: str) -> np.ndarray:
    global _enc, _eot
    if _enc is None:
        _enc, _eot = tokenizers.get(_tok), tokenizers.eot(_tok)
    ids = _enc.encode_ordinary(text)
    ids.append(_eot)
    return np.array(ids, dtype=np.uint16)


def _tok_meta(tok: str, out_dir: str) -> dict:
    """The meta.json entries naming tokenizer `tok`; a fitted tokenizer's
    file is copied into `out_dir` (under its own name) first."""
    m = {"tokenizer": tokenizers.label(tok),
         "vocab_size": tokenizers.vocab_size(tok)}
    if tokenizers.is_fitted(tok):
        import shutil
        src = tok[len(tokenizers.FILE):]
        dst = os.path.join(out_dir, os.path.basename(src))
        if os.path.abspath(dst) != os.path.abspath(src):
            shutil.copyfile(src, dst)
        m.update(tokenizer_file=os.path.basename(src),
                 tokenizer_sha256=tokenizers.sha256(dst))
    return m


def _check_tok(tok: str) -> str:
    """The resolved name of `tok`, loaded once (fail before spawning)."""
    tok = tokenizers.resolve(tok)
    if tokenizers.vocab_size(tok) > 65536:
        raise SystemExit(f"{tok}: more than 65,536 ids, not uint16")
    tokenizers.get(tok)
    return tok


def prepare(out_dir: str, dataset: str, name: str, num_proc: int,
            max_tokens: float = 0.0, dl_workers: int = 6,
            tok: str = "gpt2") -> None:
    """max_tokens > 0 switches to the FILE-PARALLEL capped path:
    the config's parquet files are downloaded concurrently (`dl_workers`
    prefetch ahead) while the process pool tokenizes, each file is deleted
    right after tokenization (transient disk ~= dl_workers x file size, not
    the config's full ~200 GB), and the run stops at the token cap. The doc
    counter and the i % VAL_EVERY val split are global across files, same
    rule as the original path. max_tokens == 0 keeps the original
    non-streaming path, byte-identical for the existing 10BT set.
    `tok` is the tokenizer (gpt2 by default: the output is then the same
    bytes as before the option existed)."""
    tok = _check_tok(tok)
    os.makedirs(out_dir, exist_ok=True)
    tmeta = _tok_meta(tok, out_dir)
    counts = {"train": 0, "val": 0}
    files = {s: open(os.path.join(out_dir, f"{s}.bin"), "wb") for s in counts}

    if max_tokens > 0:
        from concurrent.futures import ThreadPoolExecutor

        import pyarrow.parquet as pq
        from huggingface_hub import HfApi, hf_hub_download

        # config "sample-100BT" lives at repo path sample/100BT/*.parquet
        prefix = (name.replace("sample-", "sample/") + "/"
                  if name.startswith("sample-") else name + "/")
        shards = sorted(f for f in HfApi().list_repo_files(
            dataset, repo_type="dataset")
            if f.startswith(prefix) and f.endswith(".parquet"))
        print(f"{len(shards)} parquet files under {prefix}", flush=True)
        dl_dir = os.path.join(out_dir, "_dl")
        os.makedirs(dl_dir, exist_ok=True)

        def fetch(fn):
            return hf_hub_download(dataset, fn, repo_type="dataset",
                                   local_dir=dl_dir)

        gi = 0
        # The run lanes wait for "done:". Neither pool may be joined after
        # the cap: the executor's exit joins in-flight prefetch downloads
        # (cannot be cancelled; unauthenticated, an hour past the cap on
        # one machine), and Pool's exit (terminate) after leaving imap mid-file
        # hung on another ("file 5/14" with the bins written).
        # So the bins and meta are finished inside the pool block and the
        # process leaves with os._exit.
        ex = ThreadPoolExecutor(dl_workers)
        with Pool(num_proc, initializer=_init_tok, initargs=(tok,)) as pool:
            futs = [ex.submit(fetch, f) for f in shards[:dl_workers]]
            nxt = dl_workers
            done = False
            for k in range(len(shards)):
                if done:
                    break
                path = futs[k].result()
                if nxt < len(shards):
                    futs.append(ex.submit(fetch, shards[nxt]))
                    nxt += 1
                texts = pq.read_table(path, columns=["text"]) \
                    .column("text").to_pylist()
                for ids in pool.imap(_encode, texts, chunksize=256):
                    split = ("val" if (gi % VAL_EVERY == 0
                                      and counts["val"] < VAL_TOKEN_TARGET)
                             else "train")
                    files[split].write(ids.tobytes())
                    counts[split] += len(ids)
                    gi += 1
                    if counts["train"] >= max_tokens:
                        done = True
                        break
                os.remove(path)
                print(f"file {k + 1}/{len(shards)}: train "
                      f"{counts['train']/1e9:.2f}B val "
                      f"{counts['val']/1e6:.0f}M tokens", flush=True)
            ex.shutdown(wait=False, cancel_futures=True)
            _finish(files, counts, out_dir, dataset, name, tok, tmeta)
            import shutil
            shutil.rmtree(dl_dir, ignore_errors=True)
            os._exit(0)
    else:
        from datasets import load_dataset
        ds = load_dataset(dataset,
                          name=None if name in ("", "default") else name,
                          split="train")
        print(f"{len(ds)} documents", flush=True)
        with Pool(num_proc, initializer=_init_tok, initargs=(tok,)) as pool:
            for i, ids in enumerate(pool.imap(_encode, ds["text"],
                                              chunksize=256)):
                split = ("val" if (i % VAL_EVERY == 0
                                  and counts["val"] < VAL_TOKEN_TARGET)
                         else "train")
                files[split].write(ids.tobytes())
                counts[split] += len(ids)
                if i % 200_000 == 0:
                    print(f"doc {i}: train {counts['train']/1e9:.2f}B val "
                          f"{counts['val']/1e6:.0f}M tokens", flush=True)
    _finish(files, counts, out_dir, dataset, name, tok, tmeta)


def _finish(files, counts, out_dir, dataset, name, tok, tmeta):
    for f in files.values():
        f.close()
    meta = {"dataset": dataset, "name": name, "dtype": "uint16",
            "eot": tokenizers.eot(tok), **tmeta, **counts}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: {meta}", flush=True)


def _encode_file(job):
    """One parquet file -> its rows shuffled (seed, file index), tokenized,
    each followed by the end-of-text id, as one uint16 array."""
    dataset, fn, dl_dir, tok, col, seed, idx = job
    if os.path.isdir(dataset):                 # a local directory: read in place
        texts = list(tokenizers.read_texts(os.path.join(dataset, fn), col))
    else:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(dataset, fn, repo_type="dataset",
                               local_dir=dl_dir)
        texts = pq.read_table(path, columns=[col]).column(col).to_pylist()
        os.remove(path)
    perm = np.random.default_rng([seed, idx]).permutation(len(texts))
    enc, eot = tokenizers.get(tok), tokenizers.eot(tok)
    ids = enc.encode_ordinary_batch([texts[i] for i in perm], num_threads=4)
    out = np.empty(sum(len(x) for x in ids) + len(ids), dtype=np.uint16)
    k = 0
    for x in ids:
        out[k:k + len(x)] = x
        out[k + len(x)] = eot
        k += len(x) + 1
    return fn, len(texts), out


def prepare_files(out_dir: str, dataset: str, tok: str, train_glob: str,
                  val_glob: str, col: str, num_proc: int, seed: int,
                  max_tokens: float = 0.0) -> None:
    """Tokenize a dataset whose train and validation splits are separate
    parquet files (matched by `train_glob` / `val_glob` against the repo's
    file list, or against the paths under `dataset` when it is a local
    directory). Row order is shuffled within each file; the sampler draws
    windows at uniformly random offsets, so file order only decides which
    documents sit next to each other, not how often any is drawn.
    max_tokens > 0 stops the train split after the first file that reaches
    it."""
    import fnmatch
    from multiprocessing import get_context

    tok = _check_tok(tok)          # fail before spawning on a bad tokenizer
    if os.path.isdir(dataset):
        files = [os.path.relpath(os.path.join(r, f), dataset)
                 for r, _, fs in os.walk(dataset) for f in fs]
    else:
        from huggingface_hub import HfApi
        files = HfApi().list_repo_files(dataset, repo_type="dataset")
    os.makedirs(out_dir, exist_ok=True)
    tmeta = _tok_meta(tok, out_dir)
    dl_dir = os.path.join(out_dir, "_dl")
    counts, docs = {}, {}
    for split, glob in (("val", val_glob), ("train", train_glob)):
        names = sorted(f for f in files if fnmatch.fnmatch(f, glob))
        if not names:
            raise SystemExit(f"no files match {glob!r} in {dataset}")
        print(f"{split}: {len(names)} files", flush=True)
        jobs = [(dataset, fn, dl_dir, tok, col, seed, i)
                for i, fn in enumerate(names)]
        counts[split] = docs[split] = 0
        # Files are encoded in waves of `nproc` and written in order; the cap
        # is checked between files and ends the split before the next wave
        # is submitted. (Terminating a spawn pool with results still in
        # flight can hang its exit, so nothing is left running at the cap.)
        nproc = min(num_proc, len(jobs))
        done = False
        with open(os.path.join(out_dir, f"{split}.bin"), "wb") as f, \
                get_context("spawn").Pool(nproc) as pool:
            for w in range(0, len(jobs), nproc):
                for fn, n, arr in pool.imap(_encode_file, jobs[w:w + nproc]):
                    if done:
                        continue
                    f.write(arr.tobytes())
                    counts[split] += len(arr)
                    docs[split] += n
                    print(f"  {fn}: {n} docs, {split} "
                          f"{counts[split]/1e9:.3f}B tokens", flush=True)
                    if max_tokens and split == "train" and \
                            counts[split] >= max_tokens:
                        done = True
                if done:
                    break
    import shutil
    shutil.rmtree(dl_dir, ignore_errors=True)
    meta = {"dataset": dataset, "dtype": "uint16", **tmeta,
            "eot": tokenizers.eot(tok), "shuffle_seed": seed,
            "train_glob": train_glob, "val_glob": val_glob,
            "train_docs": docs["train"], "val_docs": docs["val"], **counts}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: {meta}", flush=True)


def data_vocab(data_dir: str) -> int:
    """The vocabulary size a prepared data directory was tokenized with
    (meta.json; GPT-2 when meta.json predates the field). A directory
    WITHOUT meta.json is an error: it is unfinished (prep writes meta.json
    last) or not a prepared directory, and a silent GPT-2 default once
    built a 50,257-token model on tinypython_2k data."""
    path = os.path.join(data_dir, "meta.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: data prep unfinished or not a "
                         "prepared data directory")
    with open(path) as f:
        meta = json.load(f)
    if "vocab_size" in meta:
        return int(meta["vocab_size"])
    return tokenizers.vocab_size(meta.get("tokenizer", "gpt2"))


class ShardSampler:
    """Trivial random-offset sampler over a memmapped uint16 shard (spec §4).

    Offsets are drawn from a generator seeded by (seed, rank); step-indexed
    reseeding makes any step reproducible in isolation (checkpoint resume)."""

    def __init__(self, path: str, T: int, seed: int = 0, rank: int = 0, world: int = 1):
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.T = T
        self.seed = seed
        self.rank = rank
        self.world = world

    def sample(self, batch_size: int, step: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(
            (self.seed * 1_000_003 + step) * 65_537 + self.rank
        )
        offs = torch.randint(0, len(self.tokens) - self.T - 1, (batch_size,), generator=g)
        xs = np.stack([self.tokens[o : o + self.T].astype(np.int64) for o in offs.tolist()])
        ys = np.stack([self.tokens[o + 1 : o + self.T + 1].astype(np.int64) for o in offs.tolist()])
        x = torch.from_numpy(xs)
        y = torch.from_numpy(ys)
        if device != "cpu":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        return x, y


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=str, default="data/fineweb-edu-10bt")
    p.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--name", type=str, default="sample-10BT")
    p.add_argument("--num-proc", type=int, default=64)
    p.add_argument("--max-tokens", type=float, default=0.0,
                   help="> 0: file-parallel capped prep — download parquet "
                        "shards concurrently, stop at this many train tokens")
    p.add_argument("--dl-workers", type=int, default=6)
    p.add_argument("--tokenizer", type=str, default="gpt2",
                   help="gpt2, tinypython_2k, or file:<fitted .json>")
    q = sub.add_parser("prepare-files")
    q.add_argument("--out", type=str, required=True)
    q.add_argument("--dataset", type=str, default="aemack/simple-python-synth")
    q.add_argument("--tokenizer", type=str, default="tinypython_2k",
                   help="gpt2, tinypython_2k, or file:<fitted .json>")
    q.add_argument("--train-glob", type=str, default="data/train-*.parquet")
    q.add_argument("--val-glob", type=str, default="data/val-*.parquet")
    q.add_argument("--text-col", type=str, default="text")
    q.add_argument("--num-proc", type=int, default=32)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--max-tokens", type=float, default=0.0)
    args = ap.parse_args()
    if args.cmd == "prepare-files":
        prepare_files(args.out, args.dataset, args.tokenizer,
                      args.train_glob, args.val_glob, args.text_col,
                      args.num_proc, args.seed, args.max_tokens)
    elif args.cmd == "prepare":
        prepare(args.out, args.dataset, args.name, args.num_proc,
                args.max_tokens, args.dl_workers, args.tokenizer)


if __name__ == "__main__":
    main()
