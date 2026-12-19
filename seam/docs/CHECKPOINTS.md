# The released models and how to open them

Four models are on Hugging Face: the two SEAM models and the two
weight-sparse transformer baselines they are compared with. Each was
trained by one script in `scripts/` (`docs/TRAINING.md`,
`docs/baselines/weight_sparse/TRAINING.md`).

| repository | model | data | final validation loss | script |
|---|---|---|---|---|
| `aemack/seam-wide128-20b` | SEAM, 12 layers, 2.43B parameters | 20B tokens of FineWeb-Edu, GPT-2 tokenizer | 3.339 | `scripts/train_seam_language.sh` |
| `aemack/seam-code-6.6e9` | SEAM, 12 layers, 522M parameters | 6.6B tokens of `aemack/simple-python-synth`, `tinypython_2k` tokenizer | 1.016 | `scripts/train_seam_code.sh` |
| `aemack/wsparse-language-2e10` | weight-sparse transformer, 12 layers, 2,400 wide, 861M stored parameters | as the SEAM language model | 3.579 | `scripts/train_wsparse_language.sh` |
| `aemack/wsparse-wide-code-6.6e9` | weight-sparse transformer, 12 layers, 3,520 wide, 1.13B stored parameters | as the SEAM code model | 1.079 | `scripts/train_wsparse_code.sh` |

The SEAM model of the circuits analysis is the code model, and its
baseline the code baseline (`analysis/circuits/README.md`); the geo
analysis uses the two language models (`analysis/geo/README.md`).

## What each repository holds

**`aemack/seam-wide128-20b`** (SEAM, language):

| file | what it is |
|---|---|
| `milestones/step_038146_final/ckpt_038146_slim.pt` | the final model, inference-only (18.1 GB) |
| `milestones/step_038146_final/ckpt_038146.pt`, and `ckpt_038146.pt` at the top level | the final model, full (103 GB) |
| `ckpt_034000.pt`, `ckpt_036000.pt` | full checkpoints at steps 34,000 and 36,000 (103 GB each) |
| `milestones/step_012000/ckpt_012000_slim.pt`, `milestones/step_026000/ckpt_026000_slim.pt` | inference-only checkpoints at steps 12,000 and 26,000 |
| `meta_tables*.pt` | the learned token categories at that step (`supports`, `values`, `meta_ids`) |
| `metrics.jsonl` | the training log (`docs/TRAINING.md`, "Logging"); each milestone folder has the log up to its step |
| `milestones/step_038146_final/head_report.json` | per layer and head, the attention's induction scores on validation text |

**`aemack/seam-code-6.6e9`** (SEAM, code): inference-only checkpoints
every 2,000 steps (`milestones/step_002000/` to `step_012000/`, 4.4 GB
each) and the final model in `milestones/step_012588_final/`, both
inference-only (`ckpt_012588_slim.pt`, 4.4 GB) and full
(`ckpt_012588.pt`, 24 GB), each folder with its `meta_tables*.pt` and
`metrics.jsonl`, and the final one with `head_report.json`.

**`aemack/wsparse-language-2e10`** (weight-sparse, language):
`final_model.pt` (the weights, 3.5 GB), `beeg_config.json` (the model's
configuration), `train.log`, `README.md`.

**`aemack/wsparse-wide-code-6.6e9`** (weight-sparse, code):
`final/final_model.pt` (4.5 GB), `final/beeg_config.json`, `train.log`,
`README.md`.

All four repositories are public.

## SEAM checkpoints

**Full or inference-only.** A full checkpoint can resume training: it
carries the optimizer state and the rewiring bookkeeping (candidate
connections and their evidence). An
inference-only ("slim") checkpoint keeps only what a forward pass reads:
weights, wiring tables, embedding tables, the configuration. It gives the
same outputs and cannot be resumed from. `train/slim_ckpt.py` makes one
from a full checkpoint. Both models were trained without the wiring
freeze (`docs/ARCHITECTURE.md` section 8), so every full checkpoint,
the final ones included, carries the bookkeeping (103 GB and 24 GB).

**Opening one.** The model is rebuilt from the configuration stored in
the file, so any checkpoint opens with this repository's code. From
`seam/`, on a machine with one large GPU (the geo analysis runs the
language model on one 141 GB H200):

```bash
python train/eval_ckpt.py --repo aemack/seam-wide128-20b \
  --file milestones/step_038146_final/ckpt_038146_slim.pt \
  --prompt "The capital of France is"
```

prints the model's ten most likely next tokens. The tokenizer is chosen
from the model's vocabulary size: GPT-2's for the language model,
`tinypython_2k` for the code model. Add `--val
../data/fineweb-edu-10bt/val.bin` (or `../data/simple-python-synth/val.bin`
for the code model; both come from the data scripts) for a validation
loss over 8 batches of 8 sequences; the training log's own validation
uses other sequences of the same file, so expect agreement to about
0.01. `--ckpt PATH` opens a local file. Without a GPU, `--backend
reference` runs the readable implementation on CPU: the same outputs up
to rounding, slowly, and with at least the checkpoint's size in memory.

In Python:

```python
from train.eval_ckpt import load
model, ck = load("ckpt_038146_slim.pt")        # backend="reference" for CPU
out = model(tokens)            # tokens: ids of the model's tokenizer, shape [batch, T <= 1024 (code: 256)]
out["logits"]                  # [batch, T, vocabulary]; model(tokens, targets)["loss"]
ck["config"], ck["args"], ck["step"]           # how it was built and trained
```

### Looking inside

Everything in the model is addressed by feature id (glossary and section
4.2 of `docs/ARCHITECTURE.md`): ids below `m_core` (131,072; code model
32,768) are core features (token features first, in the order of
`ck["model"]["embed_supports"]`; the category features are listed in
`ck["model"]["meta_ids"]`; the rest are free features), and ids from
`m_core` up are per-head copies. Per layer `i` the state dict holds,
under `blocks.i.`:

| name | shape (language model; code model in brackets) | what it is |
|---|---|---|
| `adj_track[:, :8]`, `gadj` | [1,179,648 [294,912], 8] | the gate: each feature's 8 target features and their weights (a checkpoint written after the wiring freeze holds `adj` instead of `adj_track`) |
| `a1s`, `g1s` | [1,179,648 [294,912], 128] | the drive table: the neurons each feature drives, and the weights |
| `push_b`, `push_w` | [4,096, 32] | the push table: the features each neuron pushes onto, and the weights |
| `ws_A` | [128, 128] | the workspace's per-layer matrix (`ws_E`, `ws_R`, `ws_s` at the top level) |
| `wq_adj`, `wq_g` | [131,072 [32,768], 16] | the query table of attention |
| `v_diag` | [131,072 [32,768]] | the value weights |
| `head_A`, `w_out`, `w_pos` | small | the channel-mixing matrices and the positional heads |
| `gamma_mlp`, `gamma_attn`, `gamma_pos`, `gamma_p` | scalars | per-layer output scales |

`model(tokens, diagnostics=True)["diagnostics"]` returns per-layer
summaries of a forward pass.

In the code: `train/eval_ckpt.py` (loading; `--repo`/`--file` download
from Hugging Face), `train/slim_ckpt.py` (making an inference-only file).

## Weight-sparse checkpoints

A weight-sparse model is a directory with `final_model.pt` (a PyTorch
state dict) and `beeg_config.json` (the configuration, in the field
names of OpenAI's `circuit_sparsity` loaders, plus a few extra fields).
From `seam/`:

```python
import dataclasses, json, torch
from baselines import wsparse as W

d = "final"                                    # the directory holding the two files
cfg = json.load(open(f"{d}/beeg_config.json"))
c = W.WSConfig(**{f.name: cfg[f.name] for f in dataclasses.fields(W.WSConfig) if f.name in cfg})
model = W.WSGPT(c)
model.load_state_dict(torch.load(f"{d}/final_model.pt", map_location="cpu", weights_only=True))
model = model.cuda().eval()
logits = model(tokens)                         # [batch, T, vocabulary]; model(tokens, targets) -> the loss
```

The attention runs as a compiled GPU kernel; `W.sink_attention =
W.sink_attention_ref` switches to the plain implementation (the same
values), which the analyses use because it does not recompile for every
input shape. The language model's tokens are GPT-2's (`vocab_size`
50,257, with a 2,048-row bigram table whose token-to-row map is stored in
the state dict as `bigram_row`); its `beeg_config.json` carries
`"tokenizer_name": "tinypython_2k"`, a label written by the training
program that does not apply to it. The code model's tokens are
`tinypython_2k`'s (`train.tokenizers.get("tinypython_2k")`).

In the code: `baselines/wsparse.py` (`WSConfig`, `WSGPT`, and `save`
inside `main`, which writes the two files); `analysis/geo/wsparse_model.py`
and `analysis/circuits/search/circuit_gpt.py` (`load_model`) load them
the same way.
