"""Load a SEAM checkpoint (full or inference-only "slim", local path or a
file in a Hugging Face model repo) and either evaluate its validation loss
or show its next-token predictions for a prompt.

    # from seam/ ; needs one GPU with ~80 GB free
    python train/eval_ckpt.py --repo aemack/seam-wide128-20b \
        --file milestones/step_038146_final/ckpt_038146_slim.pt \
        --val ../data/fineweb-edu-10bt/val.bin          # -> val loss (~3.34)
    python train/eval_ckpt.py --ckpt /path/ckpt.pt --prompt "The capital of France is"

In Python:  from train.eval_ckpt import load;  model, ck = load(path)
`model(tokens)` returns {"logits"}, `model(tokens, targets)` {"loss"};
tokens are ids of the checkpoint's tokenizer [batch, T <= cfg.T]: GPT-2
BPE (tiktoken "gpt2", T 1024) for the FineWeb models, tinypython_2k (T 256)
for the Python code model; --prompt picks it by cfg.vocab_size
(train/tokenizers.for_vocab).

What a checkpoint holds: ck["model"] (state dict), ck["config"] (every
SeamConfig field), ck["args"] (the training command line), ck["step"];
full checkpoints add optimizer state and the rewiring bookkeeping (needed
only to resume training; train/slim_ckpt.py makes the slim form). The
model is rebuilt from the config, so the code only has to be new enough to
know the config's fields; this code loads all the published SEAM models.
`--trim` builds the model without the unused read-table rows (same outputs,
fewer parameters; any checkpoint loads either way). `--backend reference`
runs the slow readable path on CPU (same outputs to rounding).
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def load(path: str, backend: str = "cuda", trim: bool = False):
    """(model in eval mode on the backend's device, the checkpoint dict)."""
    from seam.config import SeamConfig
    from seam.model import SeamModel
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    c = {**ck["config"], "backend": backend}
    if trim:
        c["sm_read_core_rows"] = True
    # from_dict: a stored config may name options this code no longer has
    # (seam/config.py _REMOVED; refused unless they are off)
    model = SeamModel.from_state_dict(SeamConfig.from_dict(c), ck["model"])
    if backend == "cuda":
        model = model.cuda()
    return model.eval(), ck


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="")
    p.add_argument("--repo", default="", help="Hugging Face model repo")
    p.add_argument("--file", default="", help="file inside --repo")
    p.add_argument("--to", default="hf_ckpts", help="download directory")
    p.add_argument("--val", default="",
                   help="val.bin (uint16 ids of the model's tokenizer)")
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--prompt", default="")
    p.add_argument("--backend", default="cuda", choices=["cuda", "reference"])
    p.add_argument("--trim", action="store_true")
    a = p.parse_args()
    path = a.ckpt
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(a.repo, a.file, repo_type="model",
                               local_dir=a.to)
    model, ck = load(path, a.backend, a.trim)
    dev = "cuda" if a.backend == "cuda" else "cpu"
    args = ck["args"] if isinstance(ck["args"], dict) else vars(ck["args"])
    print(f"step {ck['step']} | params "
          f"{sum(q.numel() for q in model.parameters()) / 1e6:.1f}M | "
          f"layers {model.cfg.L} | git {ck.get('git_sha')}", flush=True)
    if a.val:
        from train.data import ShardSampler
        vl = ShardSampler(a.val, T=model.cfg.T, seed=args.get("seed", 1337) + 1,
                          rank=0, world=1)
        tot = 0.0
        with torch.no_grad():
            for i in range(a.batches):
                x, y = vl.sample(a.batch_size, i, dev)
                tot += model(x, y)["loss"].item()
        print(f"val loss {tot / a.batches:.4f} over "
              f"{a.batches * a.batch_size * model.cfg.T} tokens (the "
              "training log's own val uses other sequences of the same "
              "file: expect agreement to ~0.01)")
    if a.prompt:
        from train import tokenizers
        # the tokenizer of the validation file's directory when one is
        # given (a fitted vocabulary shares its size with tinypython_2k)
        name = (tokenizers.for_data(os.path.dirname(os.path.abspath(a.val)))
                if a.val else None) \
            or tokenizers.for_vocab(model.cfg.vocab_size)
        enc = tokenizers.get(name)
        ids = torch.tensor([enc.encode_ordinary(a.prompt)], device=dev)
        with torch.no_grad():
            lg = model(ids)["logits"][0, -1].float()
        top = lg.softmax(-1).topk(10)
        print("next token:", ", ".join(
            f"{enc.decode([int(i)])!r} {float(q):.3f}"
            for q, i in zip(top.values, top.indices)))


if __name__ == "__main__":
    main()
