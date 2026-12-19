"""The tokenizers a data directory can be prepared with.

A prepared data directory records its tokenizer in `meta.json`
(`tokenizer`, `vocab_size`, `eot`); `train.train` reads the vocabulary size
from there, so a model is always built for the tokens it is fed. Directories
prepared before the field existed are GPT-2.

- `gpt2`: tiktoken's GPT-2 BPE, 50,257 tokens, `<|endoftext|>` = 50256.
- `tinypython_2k`: the 2,048-token BPE fitted to Python by OpenAI for
  "Weight-sparse transformers have interpretable circuits" (Gao et al.
  2025; `circuit_sparsity/tiktoken_ext/tinypython.py` in
  github.com/openai/circuit_sparsity). 2,046 merges + 1 + `<|endoftext|>`
  = 2047. The vocabulary files are fetched from OpenAI's public blob
  store, or from `$TINYPYTHON_TOK_DIR` (a directory holding `vocab.bpe` and
  `encoder.json`) on a machine without that access. About 2.4 bytes per token
  on python-edu, 3.4 on short simple files.
- a FITTED tokenizer: a byte-level BPE fitted by this module (`fit`, below)
  to a text corpus, stored as one JSON file (the HuggingFace `tokenizers`
  format). Its name is `file:<path to the JSON>`. A data directory prepared
  with one holds a copy of the file and records in meta.json `tokenizer`
  (a label: the file's stem), `tokenizer_file` (the copy's name inside the
  directory) and `tokenizer_sha256`; `for_data(dir)` returns
  `file:<dir>/<tokenizer_file>` after checking the hash, so the directory
  alone decodes its tokens.

Every tokenizer is a tiktoken `Encoding` (`encode_ordinary`, `encode`,
`encode_ordinary_batch`, `decode`, `n_vocab`, `eot_token`, ...). The
end-of-text token is the last id of each.

FITTING (`python -m train.tokenizers fit`). Byte-level BPE: text is split
into words by GPT-2's pre-tokenization pattern (a word is a run of letters
with its leading space, a run of digits, a run of punctuation, or
whitespace), each word is written as its UTF-8 bytes, and the trainer
starts from the 256 single bytes and repeatedly adds the most frequent
adjacent pair as a new token (ties broken by a fixed rule) until the
vocabulary holds `vocab - 1` tokens; `<|endoftext|>` is then added as id
`vocab - 1`. Any byte sequence encodes (there is no unknown token), and the
result depends only on the text fed in (word counts are summed, so the
fit is the same whatever the thread count), which `fit` reads in a fixed
order: files in name order, documents in file order, up to `--max-chars`
characters. From the FineWeb-Edu hub dataset every 200th document is
skipped, the documents `train.data prepare` holds out as val.bin
(`VAL_EVERY`), so the vocabulary never sees validation text:

    python -m train.tokenizers fit --dataset HuggingFaceFW/fineweb-edu \
        --name sample-10BT --vocab 2048 --max-chars 2e9 \
        --out ../data/tok/fineweb_bpe_2k.json
    python -m train.tokenizers fit --files 'corpus/*.parquet' --vocab 4096 \
        --out tok.json          # local .parquet / .jsonl / .txt files

Fitting runs the HuggingFace `tokenizers` library (Rust, all cores; 64 s
for 6e8 characters of FineWeb-Edu on 4 cores). Encoding with a fitted
tokenizer runs tiktoken on the file's tokens (`load_fitted`): ~7M tokens/s
per process on FineWeb-Edu, 3.0 characters per token at 2,048 ids, 3.5 at
4,096 (GPT-2: 4.6). `tokenizers` is needed only to fit.
"""

from __future__ import annotations

import argparse
import glob as _glob
import hashlib
import json
import os
import time

TINYPYTHON_URL = ("https://openaipublic.blob.core.windows.net/"
                  "circuit-sparsity/tinypython")
TINYPYTHON_PAT = (r"""[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+"""
                  r"""[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+""")

# name -> (vocab_size, eot id)
TOKENIZERS = {"gpt2": (50257, 50256), "tinypython_2k": (2048, 2047)}

GPT2_PAT = (r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+"""
            r"""|\s+(?!\S)|\s+""")     # = tiktoken's gpt2 = HF ByteLevel's
FILE = "file:"                  # prefix of a fitted tokenizer's name
EOT_TEXT = "<|endoftext|>"
VAL_EVERY = 200                 # = train.data.VAL_EVERY (held-out docs)

_cache: dict = {}


def resolve(spec: str) -> str:
    """A tokenizer name from a command-line spec: a registered name, or a
    fitted tokenizer as `file:<path>` or a bare path to an existing .json
    (made absolute, so the name works from any working directory)."""
    if spec in TOKENIZERS:
        return spec
    path = spec[len(FILE):] if spec.startswith(FILE) else spec
    if spec.startswith(FILE) or (spec.endswith(".json")
                                 and os.path.isfile(path)):
        if not os.path.isfile(path):
            raise ValueError(f"tokenizer file {path!r} not found")
        return FILE + os.path.abspath(path)
    raise ValueError(f"tokenizer {spec!r}: one of {sorted(TOKENIZERS)} or "
                     f"{FILE}<fitted tokenizer .json>")


def is_fitted(name: str) -> bool:
    return name.startswith(FILE)


def get(name: str):
    """The tiktoken Encoding for `name` (cached per process)."""
    if name in _cache:
        return _cache[name]
    if is_fitted(name):
        enc = load_fitted(name[len(FILE):])
    elif name not in TOKENIZERS:
        raise ValueError(f"tokenizer {name!r}: one of {sorted(TOKENIZERS)} "
                         f"or {FILE}<path>")
    else:
        import tiktoken
        if name == "gpt2":
            enc = tiktoken.get_encoding("gpt2")
        else:
            from tiktoken.load import data_gym_to_mergeable_bpe_ranks
            d = os.environ.get("TINYPYTHON_TOK_DIR", TINYPYTHON_URL)
            ranks = data_gym_to_mergeable_bpe_ranks(f"{d}/vocab.bpe",
                                                    f"{d}/encoder.json")
            enc = tiktoken.Encoding(
                "tinypython_2k", pat_str=TINYPYTHON_PAT,
                mergeable_ranks=ranks,
                special_tokens={"<|endoftext|>": TOKENIZERS[name][1]})
        assert enc.n_vocab == TOKENIZERS[name][0], (name, enc.n_vocab)
    _cache[name] = enc
    return enc


def vocab_size(name: str) -> int:
    return get(name).n_vocab if is_fitted(name) else TOKENIZERS[name][0]


def eot(name: str) -> int:
    return get(name).eot_token if is_fitted(name) else TOKENIZERS[name][1]


def label(name: str) -> str:
    """The short name recorded in meta.json and checkpoints: the registered
    name, or a fitted tokenizer's file stem."""
    if is_fitted(name):
        return os.path.splitext(os.path.basename(name[len(FILE):]))[0]
    return name


def padded(v: int) -> int:
    """The output matrix's row count: the vocabulary rounded up to 64."""
    return (v + 63) // 64 * 64


def for_vocab(v: int) -> str:
    """The tokenizer of a model with vocabulary size `v` (cfg.vocab_size or
    its padded form): tinypython_2k for 2,048, GPT-2 for everything else
    (50,257 / 50,304, and the small synthetic vocabularies of the tests,
    whose ids decode as GPT-2 tokens as they always did). A fitted
    tokenizer cannot be told from its size: find it with `for_data`."""
    for name, (n, _) in TOKENIZERS.items():
        if name != "gpt2" and int(v) in (n, padded(n)):
            return name
    return "gpt2"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def for_data(data_dir: str) -> str | None:
    """The tokenizer recorded in a prepared data directory's meta.json
    ("gpt2" when meta.json predates the field), None without meta.json.
    For a fitted tokenizer: `file:<data_dir>/<tokenizer_file>`, after
    checking the copy's sha256 against the record."""
    path = os.path.join(data_dir, "meta.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        meta = json.load(f)
    if "tokenizer_file" not in meta:
        return meta.get("tokenizer", "gpt2")
    tf = os.path.join(os.path.abspath(data_dir), meta["tokenizer_file"])
    if not os.path.isfile(tf):
        raise SystemExit(f"{tf} missing: {path} records a fitted tokenizer")
    want = meta.get("tokenizer_sha256")
    if want and sha256(tf) != want:
        raise SystemExit(f"{tf}: sha256 differs from {path}'s record")
    return FILE + tf


# --------------------------------------------------------------------------
# fitted tokenizers

def load_fitted(path: str):
    """The tiktoken Encoding of a fitted tokenizer file: the file's tokens,
    each ranked by its id (= the order the fit created it), GPT-2's
    pre-tokenization pattern, `<|endoftext|>` as the last id. tiktoken
    merges, inside each word, the adjacent pair whose concatenation has
    the lowest rank; the HuggingFace library that fitted the file applies
    its merge list instead, which can split a word differently when a
    token is also the concatenation of a pair other than the one that
    created it (no document of 20,000 FineWeb-Edu ones differed at 2,048
    ids). tiktoken is the encoder here: 5x faster per process, and the
    same code path as the registered tokenizers."""
    import tiktoken
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    added = [a["content"] for a in spec.get("added_tokens") or []]
    if added != [EOT_TEXT]:
        raise ValueError(f"{path}: expected one added token {EOT_TEXT}, "
                         f"found {added}")
    m = spec["model"]
    pre = json.dumps(spec.get("pre_tokenizer"))
    if m.get("type") != "BPE" or "ByteLevel" not in pre:
        raise ValueError(f"{path}: not a byte-level BPE")
    inv = {c: b for b, c in _bytes_to_unicode().items()}
    ranks = {bytes(inv[c] for c in t): i for t, i in m["vocab"].items()}
    v = len(ranks) + 1
    eot_id = spec["added_tokens"][0]["id"]
    if sorted(ranks.values()) != list(range(v - 1)) or eot_id != v - 1:
        raise ValueError(f"{path}: ids not 0..{v - 2} + end-of-text {v - 1}")
    return tiktoken.Encoding(
        label(FILE + path), pat_str=GPT2_PAT, mergeable_ranks=ranks,
        special_tokens={EOT_TEXT: eot_id})


def _bytes_to_unicode() -> dict:
    """GPT-2's byte -> printable character map (the byte-level alphabet the
    HuggingFace ByteLevel pre-tokenizer writes tokens in)."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def read_texts(path: str, col: str = "text"):
    """The documents of one local file, in file order: a .parquet column,
    a .jsonl field, or a whole .txt file as one document."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            yield from pf.read_row_group(rg, columns=[col]) \
                .column(col).to_pylist()
    elif path.endswith((".jsonl", ".json")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)[col]
    else:
        with open(path, encoding="utf-8", errors="replace") as f:
            yield f.read()


def _hub_texts(dataset: str, name: str, col: str, tmp: str):
    """The documents of a hub dataset config's parquet files, in shard
    order, each file downloaded when reached and deleted after."""
    from huggingface_hub import HfApi, hf_hub_download
    prefix = (name.replace("sample-", "sample/") + "/"
              if name.startswith("sample-") else name + "/")
    shards = sorted(f for f in HfApi().list_repo_files(
        dataset, repo_type="dataset")
        if f.startswith(prefix) and f.endswith(".parquet"))
    if not shards:
        raise SystemExit(f"no parquet files under {prefix} in {dataset}")
    for fn in shards:
        p = hf_hub_download(dataset, fn, repo_type="dataset", local_dir=tmp)
        yield from read_texts(p, col)
        os.remove(p)


def corpus(texts, max_chars: float, skip_every: int = 0, batch: int = 1000):
    """Batches of documents from `texts` up to `max_chars` characters (the
    document that crosses the bound is cut there), skipping documents
    whose index is a multiple of `skip_every` (> 0). Yields lists."""
    buf, n = [], 0
    for i, t in enumerate(texts):
        if skip_every and i % skip_every == 0:
            continue
        if max_chars and n + len(t) > max_chars:
            t = t[:int(max_chars - n)]
        buf.append(t)
        n += len(t)
        if len(buf) == batch:
            yield buf
            buf = []
        if max_chars and n >= max_chars:
            break
    if buf:
        yield buf
    corpus.chars = n


def fit(batches, vocab: int):
    """A byte-level BPE `tokenizers.Tokenizer` of exactly `vocab` ids fitted
    to the documents of `batches` (an iterable of lists of str), with
    `<|endoftext|>` as id vocab - 1."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from tokenizers import trainers
    if not 257 <= vocab <= 65536:
        raise ValueError(f"vocab {vocab}: between 257 and 65,536 (uint16)")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False,
                                                 use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(
        vocab_size=vocab - 1, min_frequency=0, show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[])
    tok.train_from_iterator(batches, trainer=tr)
    n = tok.get_vocab_size()
    if n != vocab - 1:
        raise SystemExit(f"the text supports only {n} BPE tokens, fewer than "
                         f"{vocab - 1}: fit on more text")
    tok.add_special_tokens([EOT_TEXT])
    assert tok.token_to_id(EOT_TEXT) == vocab - 1
    return tok


def fit_to_file(batches, vocab: int, out: str) -> dict:
    """`fit`, written to `out` (sorted keys, so equal fits give equal
    files); returns a summary."""
    tok = fit(batches, vocab)
    spec = json.loads(tok.to_str())
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, sort_keys=True, indent=1)
        f.write("\n")
    _cache.pop(FILE + os.path.abspath(out), None)
    return {"out": out, "vocab": vocab, "eot": vocab - 1,
            "sha256": sha256(out)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit", help="fit a byte-level BPE to a text corpus")
    p.add_argument("--out", required=True, help="the tokenizer .json")
    p.add_argument("--vocab", type=int, required=True,
                   help="ids in all, end-of-text included (the last id)")
    p.add_argument("--max-chars", type=float, default=2e9,
                   help="characters of text to fit on (0: all)")
    p.add_argument("--files", nargs="*", default=[],
                   help="local .parquet / .jsonl / .txt files or globs "
                        "(read in sorted name order); else --dataset")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--name", default="sample-10BT")
    p.add_argument("--text-col", default="text")
    p.add_argument("--skip-every", type=int, default=None,
                   help="skip documents whose index is a multiple of this "
                        f"(default {VAL_EVERY} from the hub, the val docs of "
                        "train.data prepare; 0 with --files)")
    q = sub.add_parser("stats", help="bytes and characters per token")
    q.add_argument("--tokenizer", required=True)
    q.add_argument("--files", nargs="+", required=True)
    q.add_argument("--text-col", default="text")
    q.add_argument("--max-chars", type=float, default=1e8)
    a = ap.parse_args()

    def local(patterns):
        paths = sorted({p for g in patterns for p in (_glob.glob(g) or [g])})
        for p in paths:
            if not os.path.isfile(p):
                raise SystemExit(f"{p}: no such file")
        return (t for p in paths for t in read_texts(p, a.text_col))

    if a.cmd == "fit":
        t0 = time.time()
        if a.files:
            texts = local(a.files)
            skip = a.skip_every or 0
        else:
            tmp = os.path.join(os.path.dirname(os.path.abspath(a.out)),
                               "_fit_dl")
            texts = _hub_texts(a.dataset, a.name, a.text_col, tmp)
            skip = VAL_EVERY if a.skip_every is None else a.skip_every
        r = fit_to_file(corpus(texts, a.max_chars, skip), a.vocab, a.out)
        if not a.files:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
        r.update(chars=corpus.chars, seconds=round(time.time() - t0, 1))
        print(json.dumps(r), flush=True)
    else:
        enc = get(resolve(a.tokenizer))
        nc = nb = nt = 0
        t0 = time.time()
        for b in corpus(local(a.files), a.max_chars):
            for t, ids in zip(b, enc.encode_ordinary_batch(b)):
                nc += len(t)
                nb += len(t.encode("utf-8"))
                nt += len(ids)
        print(json.dumps({"chars": nc, "tokens": nt,
                          "chars_per_token": round(nc / nt, 3),
                          "bytes_per_token": round(nb / nt, 3),
                          "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
