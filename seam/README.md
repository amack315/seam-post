# SEAM: Sparse Edge, Associative Memory-based transformer

A language model (it predicts the next token of text, like GPT-2) built
from sparse, named pieces instead of dense matrices:

* each position's hidden state is a list of at most 128 **features** (ids
  from a dictionary of 1,179,648, each meant to mean one thing) with
  values, instead of a dense vector;
* every large weight is a **wiring diagram**: each feature connects to a
  few others (8 to 128, depending on the table) with a weight, and which
  ones it connects to is itself learned during training;
* **attention is a memory looked up by feature id**, and every feature it
  brings in is labelled by which of 8 heads brought it in, so the model can
  learn patterns like "find the last time this token appeared and copy what
  came next" (induction).

Work per token and parameter count grow with (features x connections), not
with the square of a hidden width, and every internal quantity is a named
feature that can be inspected. The one dense hidden computation is
deliberately small: a 128-wide linear "workspace" inside each MLP.

Where to read next:

* `docs/ARCHITECTURE.md`: what the model computes, in plain words first,
  with a glossary of every term used in these docs.
* `docs/TRAINING.md`: how to train it: the configuration of the released
  models (the recipe), the optimizers, the training loop, logging,
  checkpoints and operations.
* `docs/CHECKPOINTS.md`: the released models on Hugging Face and how to
  open each one.
* `docs/baselines/weight_sparse/TRAINING.md`: the model SEAM is compared
  against, a transformer with most weights held at zero, and how it was
  trained.
* `analysis/circuits/README.md`: how small the circuits (small sets of
  parts that still do one task) inside SEAM and inside two weight-sparse
  transformers are, on 14 Python tasks.
* `analysis/geo/README.md`: making a model answer another country's
  capital (Brussels for France) by swapping a few of its last-hop
  connections without breaking anything else, in SEAM, GPT-2 small and a
  weight-sparse transformer.

## The model at a glance

For one position, one layer (details and definitions in
`docs/ARCHITECTURE.md`; numbers of the language model):

```
stream       up to 128 (feature id, value) pairs, sorted by id:
             64 "core" slots (the position's own features) + 64 "attention" slots (features
             brought in from earlier positions, each labelled by a head)

embedding    the current token's feature + up to 18 category features shared between tokens;
             which categories a token belongs to is learned during training (at most 19 features)

attention    positional heads   copy features from 1..32 positions back, weighted per head
             keys               the position's 32 strongest features
             values             4 of those features, scored by a learned weight per feature
             queries            64 lookups built from the keys through a learned wiring table W_Q
             memory             per sequence, (key feature -> value features) with a learned decay
             output             the best retrieved values, labelled by head, merged into the attention slots

MLP          gate               each feature votes for 8 targets (itself, or a head-labelled copy its core
                                feature, + 7 "free" features): WHERE to write
             neurons            each feature drives 128 of 4,096 neurons; the 256 most driven fire, and
                                each pushes onto 32 free features: WHAT to write
             workspace          a 128-wide linear summary of the stream adds to every selected output
             output             the 64 best targets merged into the core slots; new features are
                                created only in free ids, never in a token's or category's id

readout      the final features -> an 8,192-wide vector -> logits, plus a direct vote from retrieved tokens
```

Between training steps, every wiring table (the gate, the drive and push
tables of the neurons, `W_Q`) swaps weak connections for better
candidates it has been measuring (rewiring); prices on over-used targets
keep any one target from collecting most of the connections. The token
categories are learned the same way, with nothing taken from another
model.

## The released models

| model | data | parameters | training | validation loss | Hugging Face |
|---|---|---|---|---|---|
| SEAM, language | 20B tokens of FineWeb-Edu, GPT-2 tokenizer | 2.43B | 38,146 steps, 14.7 h on 8 B200s | 3.339 | `aemack/seam-wide128-20b` |
| SEAM, code | 6.6B tokens of `aemack/simple-python-synth`, 2,048-token Python tokenizer | 522M | 12,588 steps, 3.4 h on 8 B200s | 1.016 | `aemack/seam-code-6.6e9` |

Both are 12 layers deep and trained with the same configuration; the code
model has a smaller dictionary (294,912 ids), 128 learned token
categories, and 256-token sequences processed as one attention chunk,
32 per GPU per micro-batch (the same 65,536 tokens per micro-batch;
`docs/TRAINING.md`, "The two released runs"). The two weight-sparse baselines are in
`docs/baselines/weight_sparse/TRAINING.md`.

## Layout

```
seam/            the model package
  config.py        SeamConfig: every shape and setting, validation, the analytic parameter count
  model.py         SeamModel: tables, embedding, blocks, readout, rewiring entry points
  heads.py         head-labelled attention: positional heads, values and decay, queries, the memory
                   scan, the decode (readable reference of every step; fast paths in kernels/)
  reference/       block.py (one layer), the readable MLP, the readout
  embedding.py     the embedding tables; meta_rewire.py: learning the token categories
  push_mlp.py      the MLP's push table: starting wiring, evidence, rewiring with the in-degree cap
  workspace.py     the MLP's linear workspace
  gate_rewire.py, sm_rewire.py, qk_rewire.py
                   rewiring of the gate, the drive table and W_Q
  swap_test.py     the swap rule shared by every table; rw_race.py: nomination; rw_price.py: prices
  wiring_freeze.py dropping the rewiring bookkeeping once no table can swap (optional; off in the
                   released runs and their scripts)
  hash.py, sparse.py, init.py   parity codes, sparse-stream primitives, initializers
  kernels/         Triton and CUDA kernels (CUDA sources in kernels/cuda/, built on first use)
  attention.py     helpers the attention and readout use (decay, chunk-boundary eviction, densify),
                   and the single-channel attention without heads (an option)
  sm_read.py       an option the released models do not use (docs/ARCHITECTURE.md section 12)
train/           train.py (the loop), optim.py (MasterAdamW, EdgeAdam), tiers.py, data.py and
                 data_parallel.py (data preparation), tokenizers.py, sync_check.py, eval_ckpt.py
                 (opening a checkpoint), slim_ckpt.py
baselines/       wsparse.py: the weight-sparse transformer baseline
scripts/         data preparation and the training command of each released model
analysis/        circuits/ and geo/: the two analyses (README.md in each); prune_lib.py (used by circuits)
tests/           pytest; double-precision references pin every kernel
bench/           rank_check.py (every GPU holds the same wiring), wsparse_check.py (the baseline
                 against OpenAI's reference implementation)
```

## Running

```bash
pip install -e '.[data]'               # plus torch >= 2.4 with CUDA, triton; nvcc for the CUDA extensions
pytest                                 # on CPU the reference paths; with a GPU every kernel against
                                       # its reference (builds the extensions first)
bash scripts/prepare_data_language.sh  # FineWeb-Edu: the validation file and the 30B-token training file
bash scripts/train_seam_language.sh    # 8 GPUs, ~15 h on B200s
bash scripts/prepare_data_code.sh      # simple-python-synth
bash scripts/train_seam_code.sh        # 8 GPUs, ~3.5 h on B200s
```

All commands run from `seam/`. The training scripts resume from the
newest checkpoint when rerun, and log to Weights & Biases when
`WANDB_PROJECT` is set. `docs/TRAINING.md` explains every flag they pass.

`--backend reference` is the pure-PyTorch path the kernels are tested
against (it runs on CPU), useful to read and to evaluate a checkpoint
without a GPU, not something to train with.

## Correctness protocol

Every fast kernel has a slow, simple, double-precision reference (an
"oracle") and a test comparing the two: the same chosen features exactly,
the same values up to fp32 rounding, gradients included. A change to any
kernel or to numerics must pass `pytest` on a GPU before it trains, and a
change to rewiring must also pass `bench/rank_check.py` on several GPUs
(every GPU must hold bit-identical wiring). A change to any setting listed
under "Rules that define the model" in `docs/ARCHITECTURE.md` changes
what the model computes, not just how fast. Training on GPUs is not
bitwise reproducible from run to run (some gradient sums add in a varying
order), so GPU-level comparisons are against the spread of two runs of
the same settings.
