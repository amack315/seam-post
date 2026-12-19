"""Fitted byte-level BPE tokenizers (train/tokenizers.py `fit`) and data
directories prepared with one (train/data.py). CPU only, no network: the
corpus is generated here.

    cd seam && python -m pytest -q tests/test_tokenizer_fit.py
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("tokenizers")
pytest.importorskip("tiktoken")

from train import data as D            # noqa: E402
from train import tokenizers as T      # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOCAB = 320

WORDS = ("the of and to in is that for it as with was on be by this are "
         "from at or which an not have their has but they can more its "
         "water energy students learning history system cells plants "
         "café naïve über straße données 日本語 中文 русский язык "
         "ελληνικά 🙂 😀 — “quoted” 1999 2024 3.14 $5 100% e.g. i.e."
         ).split()


def _docs(n: int, seed: int = 0) -> list[str]:
    r = random.Random(seed)
    out = []
    for _ in range(n):
        sents = []
        for _ in range(r.randint(1, 6)):
            w = [r.choice(WORDS) for _ in range(r.randint(3, 14))]
            sents.append(" ".join(w).capitalize() + r.choice(".!?"))
        out.append(" ".join(sents) + r.choice(["", "\n", "\n\n  "]))
    return out


@pytest.fixture(scope="module")
def corpus_txt(tmp_path_factory):
    d = tmp_path_factory.mktemp("corpus")
    path = d / "corpus.txt"
    path.write_text("\n\n".join(_docs(3000)), encoding="utf-8")
    return str(path)


@pytest.fixture(scope="module")
def tok_file(corpus_txt, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("tok") / "tiny_bpe.json")
    T.fit_to_file(T.corpus(T.read_texts(corpus_txt), 0), VOCAB, out)
    return out


def test_fit_is_deterministic(corpus_txt, tok_file, tmp_path):
    # a second fit in this process and a third through the CLI in a fresh
    # process (other hash seeds): the same file, byte for byte
    again = str(tmp_path / "again.json")
    T.fit_to_file(T.corpus(T.read_texts(corpus_txt), 0), VOCAB, again)
    cli = str(tmp_path / "cli.json")
    r = subprocess.run([sys.executable, "-m", "train.tokenizers", "fit",
                        "--files", corpus_txt, "--vocab", str(VOCAB),
                        "--max-chars", "0", "--out", cli],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    ref = open(tok_file, "rb").read()
    assert open(again, "rb").read() == ref
    assert open(cli, "rb").read() == ref
    assert rec["sha256"] == T.sha256(tok_file) and rec["eot"] == VOCAB - 1


def test_vocab_and_eot(tok_file):
    name = T.resolve(tok_file)
    assert name == T.FILE + os.path.abspath(tok_file)
    assert T.resolve(T.FILE + tok_file) == name
    enc = T.get(name)
    assert enc.n_vocab == T.vocab_size(name) == VOCAB
    assert enc.eot_token == T.eot(name) == VOCAB - 1
    assert T.label(name) == "tiny_bpe"
    # every single byte is a token: any byte sequence encodes
    singles = {enc.decode_single_token_bytes(i) for i in range(VOCAB - 1)}
    assert {bytes([b]) for b in range(256)} <= singles
    with pytest.raises(KeyError):
        enc.decode([VOCAB])


def test_roundtrip(tok_file):
    enc = T.get(T.resolve(tok_file))
    r = random.Random(1)
    texts = _docs(200, seed=7) + [
        "", " ", "\n\n\t", "héllo wörld — 日本語のテキスト 🙂🙃",
        "".join(chr(r.randint(1, 0x2FFFF)) for _ in range(500)
                ).encode("utf-8", "replace").decode("utf-8", "replace"),
        "\x00\x01\x7f ​﻿",
    ]
    for t in texts:
        ids = enc.encode_ordinary(t)
        assert enc.decode(ids) == t
        assert enc.decode_bytes(ids) == t.encode("utf-8")
        assert all(0 <= i < VOCAB - 1 for i in ids)
    assert enc.encode_ordinary_batch(texts) == \
        [enc.encode_ordinary(t) for t in texts]
    # the fit compresses its own kind of text
    t = " ".join(_docs(100, seed=3))
    assert len(enc.encode_ordinary(t)) < 0.75 * len(t.encode("utf-8"))


def test_eot_only_when_allowed(tok_file):
    enc = T.get(T.resolve(tok_file))
    eot = enc.eot_token
    t = "the end<|endoftext|>the start"
    assert eot not in enc.encode_ordinary(t)
    assert enc.decode(enc.encode_ordinary(t)) == t
    with pytest.raises(ValueError):
        enc.encode(t)                    # tiktoken: disallowed by default
    ids = enc.encode(t, allowed_special="all")
    assert ids.count(eot) == 1 and enc.decode(ids) == t


def test_resolve_rejects_unknown(tmp_path):
    with pytest.raises(ValueError):
        T.resolve("gpt3")
    with pytest.raises(ValueError):
        T.resolve(T.FILE + str(tmp_path / "missing.json"))


def test_too_little_text_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        T.fit([["ab ab ab"]], 4096)


def _write_jsonl(path, docs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t in docs:
            f.write(json.dumps({"text": t}) + "\n")


def test_prepare_files_roundtrip(tok_file, tmp_path):
    src = tmp_path / "ds"
    train = [_docs(150, seed=10 + k) for k in range(2)]
    val = _docs(40, seed=99)
    for k, docs in enumerate(train):
        _write_jsonl(str(src / "data" / f"train-{k}.jsonl"), docs)
    _write_jsonl(str(src / "data" / "val-0.jsonl"), val)
    out = str(tmp_path / "prepared")
    D.prepare_files(out, str(src), tok_file, "data/train-*.jsonl",
                    "data/val-*.jsonl", "text", num_proc=2, seed=0)

    meta = json.load(open(os.path.join(out, "meta.json")))
    assert meta["tokenizer"] == "tiny_bpe"
    assert meta["tokenizer_file"] == "tiny_bpe.json"
    assert meta["vocab_size"] == VOCAB and meta["eot"] == VOCAB - 1
    copy = os.path.join(out, "tiny_bpe.json")
    assert open(copy, "rb").read() == open(tok_file, "rb").read()
    assert meta["tokenizer_sha256"] == T.sha256(copy)
    assert D.data_vocab(out) == VOCAB

    # the directory alone names a working tokenizer
    name = T.for_data(out)
    assert name == T.FILE + os.path.abspath(copy)
    enc = T.get(name)
    for split, docs in (("train", sum(train, [])), ("val", val)):
        ids = np.fromfile(os.path.join(out, f"{split}.bin"), dtype=np.uint16)
        assert len(ids) == meta[split] and ids[-1] == enc.eot_token
        got = enc.decode(ids.tolist()).split("<|endoftext|>")[:-1]
        assert sorted(got) == sorted(docs)       # rows shuffled per file
        assert meta[f"{split}_docs"] == len(docs)

    # a changed copy is caught
    with open(copy, "a") as f:
        f.write(" ")
    with pytest.raises(SystemExit):
        T.for_data(out)


def test_registered_names_unchanged(tmp_path):
    assert T.resolve("gpt2") == "gpt2" and not T.is_fitted("gpt2")
    assert T.vocab_size("tinypython_2k") == 2048 and T.eot("gpt2") == 50256
    assert T.label("tinypython_2k") == "tinypython_2k"
    assert T.for_vocab(2048) == "tinypython_2k" and T.for_vocab(300) == "gpt2"
    (tmp_path / "meta.json").write_text(json.dumps({"tokenizer": "gpt2"}))
    assert T.for_data(str(tmp_path)) == "gpt2"
    assert T.for_data(str(tmp_path / "nowhere")) is None
