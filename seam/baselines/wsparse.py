"""Weight-sparse transformer baseline ("vanilla weight-sparse"), after Gao et
al. 2025, "Weight-sparse transformers have interpretable circuits" (arXiv
2511.13653) and its code, github.com/openai/circuit_sparsity (Apache-2.0):
`circuit_sparsity/inference/gpt.py` (the model) and `circuit_sparsity/
train.py` (the training rule). Ported to run on SEAM's data files
(train/data.py ShardSampler, tinypython_2k tokens) under DDP.

THE MODEL. A GPT with every weight stored DENSELY and most of it held at
exactly zero:
  - RMSNorm, GELU MLP, biases, untied unembedding, a learned dense
    vocab x vocab bigram table added to the logits. For a large
    vocabulary (`--bigram-rows R`; 50,257 x 50,257 is 2.5B weights) the
    table has R rows instead: the R - `--bigram-shared` most frequent
    tokens of the training file each own a row (an exact bigram row for
    the previous tokens that make up most of the text), every other token
    shares one of the remaining rows by `id % shared` (collisions among
    rare previous tokens only). The table stays dense and outside the
    weight top-k, as theirs;
  - no positional embedding in the residual stream; instead a learned
    `d_pos_emb`-wide position vector (RMS-normed) is concatenated to the
    input of every attention and MLP sublayer ("cat_pos_emb");
  - an attention SINK per head: a virtual key with logit `sink_logit[h]`
    and value 0 in the softmax denominator;
  - activation sparsity: AbsTopK keeps the `afrac` largest-magnitude
    entries of each row at 8 sites (attn_in, q, k, v, attn_out, mlp_in,
    mlp_neuron, mlp_out);
  - weight sparsity: after every optimizer step each weight matrix keeps
    only its largest-magnitude fraction `density` (embeddings,
    unembedding and biases `embed_density`), every attention channel /
    MLP neuron keeping at least `min_alive` weights.

DIFFERENCES FROM THE PUBLIC CODE (same function, faster or safer):
  - The sink: their SDPAWithSink appends a zero key with an explicit mask,
    which falls off the fused-attention path. Here: fused causal attention
    returning the log-sum-exp (flex_attention), output scaled by
    sigmoid(lse - sink_logit), the same value exactly (tested).
  - AbsTopK keeps the top-k as a 0/1 mask (x * mask); same values and
    gradient as their scatter/gather form.
  - bf16 autocast (theirs: fp16 + GradScaler); no gradient checkpointing.
  - The density schedule is written directly in densities (theirs:
    `pfrac` with an expansion factor): layer density linear from 1 to
    `density` between `anneal_start` and `anneal_stop` of training,
    embed/bias density likewise from 1 to `embed_density`; the lr is
    multiplied by sqrt(density / current density), their
    `pfrac_anneal_schedule_lr_with_L0`.
  - Gradient normalisation as their code does it: every gradient divided
    by the global gradient RMS (+1e-5) each step (the paper calls it
    "clip the RMS of the gradient to 1").

    torchrun --nproc_per_node 8 -m baselines.wsparse --data DIR --out OUT ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

SITES = "attn_in,attn_out,mlp_in,mlp_out,mlp_neuron,attn_v,attn_k,attn_q"


@dataclass
class WSConfig:
    vocab_size: int = 2048
    block_size: int = 256
    n_layer: int = 12
    d_model: int = 2400
    n_head: int = 150
    d_head: int = 16
    d_mlp: int = 4096
    d_pos_emb: int = 32
    afrac: float = 0.25
    afrac_loctypes: str = SITES
    sink: bool = True             # always: the attention sink (sink_attention)
    bigram: bool = True           # the bigram logit table (always, in training)
    bigram_rows: int = 0          # 0: one row per token (vocab x vocab)
    bias: bool = True
    # circuit_sparsity GPTConfig field names, for their loaders
    rms_norm: bool = True
    activation_type: str = "gelu"
    residual_activation_type: str = "identity"
    tied_unembed: bool = False
    enable_bigram_table: bool = True
    learnable_bigram_table: bool = True
    tokenizer_name: str = "tinypython_2k"

    @property
    def d_in(self) -> int:
        return self.d_model + self.d_pos_emb


def abstopk(x: torch.Tensor, frac: float) -> torch.Tensor:
    """Keep the k = int(frac * width) largest |x| of each row (last dim)."""
    k = int(frac * x.shape[-1])
    idx = torch.topk(x.abs(), k, dim=-1, sorted=False).indices
    mask = torch.zeros_like(x, dtype=torch.bool).scatter_(-1, idx, True)
    return x * mask


def _flex():
    from torch.nn.attention.flex_attention import (create_block_mask,
                                                   flex_attention)
    return flex_attention, create_block_mask


_BLOCK_MASKS: dict = {}
_FLEX = None


def _batch_bucket(B: int) -> int:
    """Smallest of 1, 2, 4, 8, 16, 32, then multiples of 32, that holds B."""
    if B <= 32:
        return 1 << (B - 1).bit_length()
    return -(-B // 32) * 32


def sink_attention(q, k, v, sink_logit, scale):
    """Causal softmax attention with a per-head sink (a virtual key of logit
    sink_logit[h] and value 0): out = attn(q, k, v) * sigmoid(lse - b).
    q, k, v: [B, H, T, D]."""
    global _FLEX
    B, H, T, D = q.shape
    if _FLEX is None:
        fa, cbm = _flex()
        # the compiled kernel is specialised to each input shape; callers
        # that vary the batch (the circuit searches: chunks, partial last
        # chunks, full-set checks) hit dynamo's recompile limit (8) and fall
        # back to the UNFUSED flex_attention for the rest of the process
        # (wsparse node search 4.7 s / step vs 2.6 for csp).
        # Batch padded to a bucket below + a higher limit: a handful of
        # compiles per process; values unchanged (rows are independent)
        import torch._dynamo as _dyn
        _dyn.config.recompile_limit = max(
            64, getattr(_dyn.config, "recompile_limit", 8))
        _FLEX = (torch.compile(fa, dynamic=False), cbm)
    fa, cbm = _FLEX
    Bp = _batch_bucket(B)
    if Bp != B:                  # zero rows; their outputs are dropped
        pad = (0, 0, 0, 0, 0, 0, 0, Bp - B)
        q, k, v = (torch.nn.functional.pad(t, pad) for t in (q, k, v))
    key = (T, q.device)
    if key not in _BLOCK_MASKS:
        _BLOCK_MASKS[key] = cbm(lambda b, h, qi, ki: qi >= ki, None, None, T, T,
                                device=q.device)
    out, lse = fa(q, k, v, block_mask=_BLOCK_MASKS[key], scale=scale,
                  return_lse=True)
    out, lse = out[:B], lse[:B]
    gate = torch.sigmoid(lse.float() - sink_logit.float().view(1, H, 1))
    return out * gate.unsqueeze(-1).to(out.dtype)


def sink_attention_ref(q, k, v, sink_logit, scale):
    """Their SDPAWithSink: a prepended zero key/value with logit b."""
    B, H, T, D = q.shape
    s = (q.float() @ k.float().transpose(-1, -2)) * scale
    s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool,
                                  device=q.device).tril(), float("-inf"))
    b = sink_logit.float().view(1, H, 1, 1).expand(B, H, T, 1)
    p = torch.softmax(torch.cat([b, s], -1), -1)[..., 1:]
    return (p @ v.float()).to(q.dtype)


class Attention(nn.Module):
    def __init__(self, c: WSConfig):
        super().__init__()
        self.c = c
        w = c.n_head * c.d_head
        self.c_attn = nn.Linear(c.d_in, 3 * w, bias=c.bias)
        self.c_proj = nn.Linear(w, c.d_model, bias=c.bias)
        # named as in circuit_sparsity (attn.attn_imp.sink_logit), so the
        # state dict loads in their GPT
        self.attn_imp = nn.Module()
        self.attn_imp.sink_logit = nn.Parameter(torch.zeros(c.n_head))
        assert c.sink, "the attention always has its sink"

    def forward(self, x):
        c = self.c
        B, T, _ = x.shape
        x = sparsify(c, x, "attn_in")
        q, k, v = self.c_attn(x).split(c.n_head * c.d_head, dim=2)
        k = sparsify(c, k, "attn_k")
        q = sparsify(c, q, "attn_q")
        v = sparsify(c, v, "attn_v")
        q, k, v = (t.view(B, T, c.n_head, c.d_head).transpose(1, 2)
                   for t in (q, k, v))
        y = sink_attention(q, k, v, self.attn_imp.sink_logit,
                           c.d_head ** -0.5)
        y = y.transpose(1, 2).reshape(B, T, c.n_head * c.d_head)
        return sparsify(c, self.c_proj(y), "attn_out")


class MLP(nn.Module):
    def __init__(self, c: WSConfig):
        super().__init__()
        self.c = c
        self.c_fc = nn.Linear(c.d_in, c.d_mlp, bias=c.bias)
        self.c_proj = nn.Linear(c.d_mlp, c.d_model, bias=c.bias)

    def forward(self, x):
        c = self.c
        x = sparsify(c, x, "mlp_in")
        h = sparsify(c, F.gelu(self.c_fc(x)), "mlp_neuron")
        return sparsify(c, self.c_proj(h), "mlp_out")


def sparsify(c: WSConfig, x, site):
    if c.afrac and c.afrac < 1 and site in c.afrac_loctypes.split(","):
        return abstopk(x, c.afrac)
    return x


class Block(nn.Module):
    def __init__(self, c: WSConfig):
        super().__init__()
        self.ln_1 = nn.RMSNorm(c.d_model)
        self.ln_2 = nn.RMSNorm(c.d_model)
        self.ln_p1 = nn.RMSNorm(c.d_pos_emb)
        self.ln_p2 = nn.RMSNorm(c.d_pos_emb)
        self.attn = Attention(c)
        self.mlp = MLP(c)

    def forward(self, x, p):
        x = x + self.attn(torch.cat([self.ln_1(x), self.ln_p1(p)], -1))
        x = x + self.mlp(torch.cat([self.ln_2(x), self.ln_p2(p)], -1))
        return x


class WSGPT(nn.Module):
    def __init__(self, c: WSConfig):
        super().__init__()
        self.c = c
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(c.vocab_size, c.d_model),
            wpe=nn.Embedding(c.block_size, c.d_pos_emb),
            h=nn.ModuleList([Block(c) for _ in range(c.n_layer)]),
            ln_f=nn.RMSNorm(c.d_model)))
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.register_buffer("final_logits_bias",
                             torch.zeros(c.vocab_size))   # theirs; unused
        rows = c.bigram_rows or c.vocab_size
        self.bigram_table = (nn.Parameter(torch.zeros(rows, c.vocab_size))
                             if c.bigram else None)
        if c.bigram and c.bigram_rows:
            # token id -> table row; main() sets it from token counts
            # (bigram_row_map), this default only keeps the model usable
            self.register_buffer("bigram_row",
                                 torch.arange(c.vocab_size) % rows)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.n_layer))
        # their train.py: position table zeroed (it still trains), bigram
        # table small uniform
        with torch.no_grad():
            self.transformer.wpe.weight.zero_()
            if self.bigram_table is not None:
                self.bigram_table.uniform_(0, 0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.transformer.wte(idx)
        p = self.transformer.wpe.weight[:T].unsqueeze(0).expand(B, T, -1)
        for blk in self.transformer.h:
            x = blk(x, p)
        logits = unembed(self.transformer.ln_f(x), self.lm_head.weight).float()
        if self.bigram_table is not None:
            rows = self.bigram_row[idx] if self.c.bigram_rows else idx
            logits = logits + F.embedding(rows, self.bigram_table)
        if targets is None:
            return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)),
                               targets.reshape(-1))


def unembed(h, w):
    """h @ w.T, w = the unembedding [vocab, d]. A vocabulary that is not a
    multiple of 64 (GPT-2's 50,257) is padded with zero rows for the product
    and the logits sliced back: the same values, but cuBLAS (torch 2.14,
    B200) runs the unaligned bf16 shapes on legacy sm75 kernels, ~30% of a
    language step (1,114 ms/step on 8 B200s against 742 ms on an older
    stack). SEAM_WS_PAD_REF=1: unpadded."""
    V = w.shape[0]
    pad = -V % 64
    if pad == 0 or os.environ.get("SEAM_WS_PAD_REF") == "1":
        return F.linear(h, w)
    return F.linear(h, F.pad(w, (0, 0, 0, pad)))[..., :V]


def bigram_row_map(train_bin, vocab, rows, shared, n_tokens=1_000_000_000):
    """(row [vocab] int64, share of token occurrences with a private row):
    the rows - shared most frequent tokens of the first n_tokens of
    train_bin own rows 0.., the others share row (rows - shared) + id %
    shared. Deterministic in the file, so every rank computes the same."""
    import numpy as np
    tok = np.memmap(train_bin, dtype=np.uint16, mode="r")
    n = min(len(tok), n_tokens)
    cnt = np.zeros(vocab, dtype=np.int64)
    for i in range(0, n, 100_000_000):
        cnt += np.bincount(tok[i:min(n, i + 100_000_000)], minlength=vocab)[:vocab]
    order = np.argsort(-cnt, kind="stable")
    own = rows - shared
    row = np.empty(vocab, dtype=np.int64)
    row[order[:own]] = np.arange(own)
    rest = order[own:]
    row[rest] = own + rest % shared
    return torch.from_numpy(row), float(cnt[order[:own]].sum() / cnt.sum())


# ---- weight sparsity ---------------------------------------------------

def sparse_params(model: WSGPT):
    """(name, param, kind, neuron_dim) for every tensor the weight top-k
    holds: kind "layer" (attention / MLP weight matrices) or "embed" (token
    embedding, unembedding, biases); neuron_dim = the dim whose rows are
    the channels / neurons that keep >= min_alive weights (None: no
    minimum). Skipped, as in theirs: the bigram table, the position table,
    norms and the sink logits."""
    out = []
    for n, p in model.named_parameters():
        if n.endswith("c_attn.weight") or n.endswith("mlp.c_fc.weight"):
            out.append((n, p, "layer", 0))      # [out, in]: per output row
        elif n.endswith("c_proj.weight"):
            out.append((n, p, "layer", 1))      # per input column
        elif n in ("transformer.wte.weight", "lm_head.weight") or \
                n.endswith(".bias"):
            out.append((n, p, "embed", None))
    return out


@torch.no_grad()
def apply_weight_topk(model, density, embed_density, min_alive):
    for n, p, kind, ndim in sparse_params(model):
        frac = min(1.0, density if kind == "layer" else embed_density)
        if frac >= 1.0:
            continue
        k = max(1, int(frac * p.numel()))
        score = p.detach().abs().float()
        if ndim is not None and min_alive > 0:
            n_rows = p.shape[ndim]
            if min_alive * n_rows <= k:
                # every neuron's min_alive largest are kept first
                sc = score if ndim == 0 else score.t()
                top = torch.topk(sc, min_alive, dim=1, sorted=False).indices
                sc.scatter_(1, top, float("inf"))
        idx = torch.topk(score.view(-1), k, sorted=False).indices
        mask = torch.zeros(p.numel(), dtype=torch.bool, device=p.device)
        mask[idx] = True
        p.mul_(mask.view_as(p))


def density_at(step, total, start_frac, stop_frac, final):
    """Density at `step`: 1 before start_frac * total, `final` after
    stop_frac * total, linear in density in between (theirs), so the last
    few percent of the anneal remove most of the surviving weights while
    the lr factor sqrt(final / density) rises steeply: in 8e8-token trials
    the loss jumped ~1.3 nats at the end of the anneal and recovered."""
    a, b = start_frac * total, stop_frac * total
    t = min(1.0, max(0.0, (step - a) / max(1.0, b - a)))
    return 1.0 + (final - 1.0) * t


def nonzero_matched(c: WSConfig, ref_d: int, ref_mlp: int, density: float,
                    embed_density: float):
    """(density, embed_density) for config c such that it keeps the same
    number of nonzero weights as the reference shape (residual width ref_d,
    ref_mlp neurons, same everything else) at (density, embed_density):
    per layer for the attention / MLP matrices ("layer"), and in total for
    the token embedding, unembedding and biases ("embed"). Every matrix of
    a kind keeps the same fraction, as at the reference."""
    import dataclasses

    def numel(cfg):
        with torch.device("meta"):
            m = WSGPT(cfg)
        n = {"layer": 0, "embed": 0}
        for _, p, kind, _ in sparse_params(m):
            n[kind] += p.numel()
        return n
    ref = dataclasses.replace(c, d_model=ref_d, n_head=ref_d // c.d_head,
                              d_mlp=ref_mlp)
    a, b = numel(ref), numel(c)
    return (min(1.0, density * a["layer"] / b["layer"]),
            min(1.0, embed_density * a["embed"] / b["embed"]))


# ---- training ----------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--wandb-project", default="")
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--d-model", type=int, default=2400)
    ap.add_argument("--d-head", type=int, default=16)
    ap.add_argument("--d-mlp", type=int, default=4096)
    ap.add_argument("--d-pos-emb", type=int, default=32)
    ap.add_argument("--afrac", type=float, default=0.25)
    ap.add_argument("--bigram-rows", type=int, default=0,
                    help="rows of the bigram table when one row per token "
                         "is too large: frequent tokens own a row, the "
                         "rest share --bigram-shared rows (0: vocab rows)")
    ap.add_argument("--bigram-shared", type=int, default=64)
    ap.add_argument("--density", type=float, default=1 / 214,
                    help="final fraction of nonzero weights per matrix "
                         "(1 = dense)")
    ap.add_argument("--embed-density", type=float, default=None,
                    help="embeddings / unembedding / biases (default 8x "
                         "--density, csp_yolo2's ratio)")
    ap.add_argument("--nonzero-from", default=None, metavar="D,M",
                    help="size the sparsity by a reference shape instead: "
                         "rescale --density and --embed-density so the "
                         "model keeps as many nonzero weights per layer, "
                         "and in its embeddings, unembedding and biases, "
                         "as a model of residual width D and M MLP neurons "
                         "would at those densities (a wider model with the "
                         "same nonzero count)")
    ap.add_argument("--min-alive", type=int, default=4)
    ap.add_argument("--anneal-start", type=float, default=0.01)
    ap.add_argument("--anneal-stop", type=float, default=0.5)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64, help="per GPU")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-tokens", type=float, default=6.6e9)
    ap.add_argument("--halt-step", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.28e-2)
    ap.add_argument("--warmup-frac", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1338)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--sync-check-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/resume.pt if present")
    args = ap.parse_args()

    from train import tokenizers
    from train.data import ShardSampler, data_vocab
    ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local}"
    torch.cuda.set_device(device)
    if ddp:
        dist.init_process_group("nccl")
    master = rank == 0
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    c = WSConfig(vocab_size=data_vocab(args.data), block_size=args.seq_len,
                 tokenizer_name=tokenizers.label(
                     tokenizers.for_data(args.data) or "gpt2"),
                 n_layer=args.layers, d_model=args.d_model,
                 n_head=args.d_model // args.d_head, d_head=args.d_head,
                 d_mlp=args.d_mlp, d_pos_emb=args.d_pos_emb,
                 afrac=args.afrac, bigram_rows=args.bigram_rows)
    model = WSGPT(c).to(device)
    if c.bigram and c.bigram_rows:
        row, cover = bigram_row_map(os.path.join(args.data, "train.bin"),
                                    c.vocab_size, c.bigram_rows,
                                    args.bigram_shared)
        model.bigram_row.copy_(row)
        if master:
            print(f"bigram table: {c.bigram_rows} rows x {c.vocab_size}; "
                  f"{c.bigram_rows - args.bigram_shared} tokens own a row "
                  f"({100 * cover:.1f}% of token occurrences), the other "
                  f"{c.vocab_size - c.bigram_rows + args.bigram_shared} "
                  f"share {args.bigram_shared} rows", flush=True)
    emb_d = args.embed_density if args.embed_density is not None \
        else min(1.0, 8 * args.density)
    if args.nonzero_from:
        ref_d, ref_m = (int(v) for v in args.nonzero_from.split(","))
        args.density, emb_d = nonzero_matched(c, ref_d, ref_m, args.density,
                                              emb_d)
    n_params = sum(p.numel() for p in model.parameters())
    if master:
        nz = sum(p.numel() * (args.density if k == "layer" else emb_d)
                 for _, p, k, _ in sparse_params(model))
        nzl = sum(p.numel() for n, p, k, _ in sparse_params(model)
                  if k == "layer" and n.startswith("transformer.h.0."))
        print(f"params {n_params/1e6:.1f}M | final nonzero ~{nz/1e6:.2f}M, "
              f"~{nzl * args.density / 1e3:.1f}k per layer "
              f"(layer density {args.density:.5f}, embed {emb_d:.4f}) | "
              f"{c}", flush=True)
    fwd = torch.compile(model)
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        fwd = DDP(fwd, device_ids=[local])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           betas=(args.beta1, args.beta2), eps=args.eps,
                           fused=True)
    tok_step = args.batch_size * args.grad_accum * world * args.seq_len
    total = int(args.max_tokens // tok_step)
    stop = min(total, args.halt_step) if args.halt_step else total
    warm = int(args.warmup_frac * total)
    train = ShardSampler(os.path.join(args.data, "train.bin"), args.seq_len,
                         seed=args.seed, rank=rank, world=world)
    val = ShardSampler(os.path.join(args.data, "val.bin"), args.seq_len,
                       seed=12345, rank=rank, world=world)
    os.makedirs(args.out, exist_ok=True)
    run = None
    if master and args.wandb_project:
        import wandb
        run = wandb.init(project=args.wandb_project, name=args.run_name,
                         config={**vars(args), **asdict(c)})
    if master:
        print(f"steps {total} (halt {stop}) | {tok_step} tokens/step = "
              f"{world} GPUs x B={args.batch_size} x accum {args.grad_accum}"
              f" x T={args.seq_len}", flush=True)

    def evaluate():
        model.eval()
        tot = torch.zeros(2, device=device)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            for i in range(args.eval_batches):
                x, y = val.sample(args.batch_size, i, device)
                tot[0] += model(x, y).float()
                tot[1] += 1
        if ddp:
            dist.all_reduce(tot)
        model.train()
        return (tot[0] / tot[1]).item()

    def save(step, final=False):
        if not master:
            return
        d = os.path.join(args.out, "final" if final else f"step_{step:06d}")
        os.makedirs(d, exist_ok=True)
        cfg = asdict(c)
        cfg.update(n_head=c.n_head, flash=True, d_head=c.d_head,
                   afrac=c.afrac, density=args.density, embed_density=emb_d,
                   step=step)
        json.dump(cfg, open(os.path.join(d, "beeg_config.json"), "w"))
        torch.save(model.state_dict(), os.path.join(d, "final_model.pt"))
        if not final:
            # rolling resume point: weights + Adam state + next step (the
            # sampler is a function of the step, so a resumed run sees the
            # same batches); written then renamed, so a stop mid-save keeps
            # the previous one
            tmp = os.path.join(args.out, "resume.pt.tmp")
            torch.save({"model": model.state_dict(),
                        "opt": opt.state_dict(), "step": step}, tmp)
            os.replace(tmp, os.path.join(args.out, "resume.pt"))

    start = 0
    rp = os.path.join(args.out, "resume.pt")
    if args.resume and os.path.exists(rp):
        ck = torch.load(rp, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        del ck
        if master:
            print(f"resumed from {rp} at step {start}", flush=True)
    t0 = time.time()
    params = list(model.parameters())
    for step in range(start, stop):
        dens = density_at(step, total, args.anneal_start, args.anneal_stop,
                          args.density)
        edens = density_at(step, total, args.anneal_start, args.anneal_stop,
                           emb_d)
        lr = args.lr * (step / warm if step < warm else
                        max(0.0, 1 - (step - warm) / max(1, total - warm)))
        lr *= math.sqrt(args.density / dens)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for micro in range(args.grad_accum):
            x, y = train.sample(args.batch_size,
                                step * args.grad_accum + micro, device)
            sync = (micro == args.grad_accum - 1) or not ddp
            ctx = fwd.no_sync() if (ddp and not sync) else _null()
            with ctx, torch.autocast("cuda", torch.bfloat16):
                loss = fwd(x, y) / args.grad_accum
            loss.backward()
            loss_acc += loss.detach()
        # their gradient rule: divide by the global gradient RMS
        with torch.no_grad():
            gn = torch.linalg.vector_norm(torch.stack(
                [torch.linalg.vector_norm(p.grad.float()) for p in params
                 if p.grad is not None]))
            n_el = sum(p.numel() for p in params if p.grad is not None)
            rms = gn / math.sqrt(n_el)
            for p in params:
                if p.grad is not None:
                    p.grad.div_(rms + 1e-5)
        opt.step()
        apply_weight_topk(model, dens, edens, args.min_alive)
        if args.wd:
            with torch.no_grad():
                for p in params:
                    if p.dim() > 1 and p is not model.bigram_table:
                        p.mul_(1 - args.wd * lr)
        if step % args.log_every == 0 or step == stop - 1:
            if ddp:
                dist.all_reduce(loss_acc, op=dist.ReduceOp.AVG)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / (args.log_every if step else 1)
            t0 = time.time()
            if master:
                print(f"step {step:6d} | loss {loss_acc.item():.4f} | gnorm "
                      f"{gn.item():.3g} | lr {lr:.3g} | density {dens:.5f} |"
                      f" {dt*1000:.0f} ms | {tok_step/dt/1e3:.0f}k tok/s",
                      flush=True)
                if run:
                    run.log({"loss": loss_acc.item(), "grad_norm": gn.item(),
                             "lr": lr, "density": dens, "ms_per_step": dt * 1e3,
                             "tok_s": int(tok_step / dt),
                             "tokens": (step + 1) * tok_step},
                            step=step)
        if args.sync_check_every and ddp and \
                step % args.sync_check_every == 0:
            with torch.no_grad():
                h = torch.stack([p.float().sum() for p in params]).double()
                hs = [torch.zeros_like(h) for _ in range(world)]
                dist.all_gather(hs, h)
                if master and any(not torch.equal(hs[0], x) for x in hs[1:]):
                    print(f"SYNC MISMATCH at step {step}", flush=True)
        if (step + 1) % args.eval_every == 0 or step == stop - 1:
            v = evaluate()
            if master:
                print(f"step {step + 1:6d} | val loss {v:.4f}", flush=True)
                if run:
                    run.log({"val_loss": v, "tokens": (step + 1) * tok_step},
                            step=step)
        if args.ckpt_every and (step + 1) % args.ckpt_every == 0:
            save(step + 1)
    save(stop, final=True)
    # on EVERY rank: evaluate() all-reduces over the ranks' validation
    # samples. Called on the master alone the "final val loss" would be
    # the master's 1/world share of the sample (it read ~0.015 below the
    # last periodic evaluation in two runs). The periodic numbers are the
    # ones comparable with SEAM's.
    v = evaluate()
    if master:
        print(f"final val loss {v:.4f}", flush=True)
        if run:
            # without finish() the process exits with the run still open and
            # wandb marks it "crashed"
            run.log({"final_val_loss": v}, step=stop)
            run.finish()
    if ddp:
        dist.destroy_process_group()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
