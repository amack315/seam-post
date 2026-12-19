# The weight-sparse transformer baseline

SEAM is compared against one outside model: an ordinary transformer in
which most weights are held at exactly zero. It follows Gao et al. 2025,
"Weight-sparse transformers have interpretable circuits" (arXiv
2511.13653) and OpenAI's public code for that paper
(`github.com/openai/circuit_sparsity`). Their released model is called
csp_yolo2; this baseline has the same design and is trained here, on the
same data files as SEAM, so the two can be compared on loss and on
circuit size.

This page describes that baseline and how the two released baselines
were trained. SEAM's own training is in `docs/TRAINING.md`.

## What the model is

A GPT-style transformer (attention layers and MLP layers adding into one
dense vector per token, the "residual stream") with these properties:

* **Weight sparsity.** Every weight matrix is stored in full, but after
  every optimizer step all but its largest-magnitude entries are set to
  zero. The share that survives is the *density*. The default final
  density is 1 weight in 214 for the attention and MLP matrices, and 8
  times that for the embeddings, the output matrix and the biases. Every
  attention channel and MLP neuron keeps at least 4 weights.
* **Activation sparsity.** At 8 places in every layer (the inputs and
  outputs of attention and of the MLP, the query, key and value vectors,
  and the MLP neurons) only the quarter of entries with the largest
  magnitude are kept; the rest are set to zero.
* **Bigram table.** A learned table added directly to the output scores:
  one row per previous token, one column per next token. It is dense and
  is not subject to the weight sparsity. With a small vocabulary it has
  one row per token. With a large vocabulary that would be too many
  weights (50,257 x 50,257 = 2.5 billion for GPT-2's), so the table can
  be given fewer rows: the most frequent tokens of the training file
  each own a row, and all other tokens share a small number of rows
  (`id % shared`). The frequent tokens then have an exact row and only
  rare previous tokens collide.
* **Position.** No position vector is added to the residual stream.
  Instead a small learned position vector (32 wide) is appended to the
  input of every attention and MLP layer.
* **Attention sink.** Each head has one extra, virtual key with a learned
  score and a value of zero, so a head can attend to "nothing".
* RMS normalization, GELU MLPs, biases, and an output matrix that is not
  tied to the embedding.

The default size is 12 layers, residual width 2,400, 150 attention heads
of width 16, and 4,096 MLP neurons per layer.

## How it is trained

* **Density schedule.** Training starts with every weight allowed
  (density 1). Between 1% and 50% of training the density falls in a
  straight line to its final value. For the first half of training the
  model is therefore much denser than its final form, and its loss in
  that half says nothing about the sparse model. The loss rises as the
  last weights are removed and then falls again for the rest of
  training.
* **Learning rate.** The product of two factors. The first ramps up over
  the first 1% of steps to the base rate and then falls in a straight
  line to zero at the last step. The second is the square root of (final
  density / current density): small while the model is dense, 1 once the
  density has reached its final value. The effective rate is therefore
  low and slowly rising through the first half, peaks when the density
  schedule ends, and decays to zero from there.
* **Optimizer.** AdamW (weight decay 0.1, betas 0.9 and 0.95, epsilon
  0.1). Before each step every gradient is divided by the root mean
  square of all gradients.
* **Precision and scale.** 16-bit (bf16) arithmetic; one process per GPU,
  gradients averaged across GPUs.

Both released baselines use a base learning rate of 2.56e-2, chosen on
synthetic Python and not tuned for English text.

## The two released baselines

Each is trained on the same data file, with the same tokens per step
(524,288), number of steps and seed (1338) as the SEAM model it is
compared with, on 8 GPUs.

| | code baseline | language baseline |
|---|---|---|
| script | `scripts/train_wsparse_code.sh` | `scripts/train_wsparse_language.sh` |
| compared with | the SEAM code model | the SEAM language model |
| data, tokenizer | `aemack/simple-python-synth`, `tinypython_2k` (2,048 tokens) | FineWeb-Edu (the 30B-token file), GPT-2 (50,257 tokens) |
| sequence length; sequences per GPU x micro-batches | 256; 64 x 4 | 1,024; 16 x 4 |
| residual width; heads of 16; MLP neurons | 3,520; 220; 6,016 | 2,400; 150; 4,096 |
| nonzero weights | those of the 2,400-wide model (`--nonzero-from 2400,4096`: about 201k per layer) | 1 in 214 per layer matrix |
| bigram table | 2,048 x 2,048 | 2,048 rows (`--bigram-rows 2048`): 1,984 frequent tokens own a row, the rest share 64 |
| stored parameters | 1.13B | 861M |
| training tokens; steps | 6.6e9; 12,588 | 2e10; 38,146 |
| wall time on 8 B200s | 12,129 s (3.4 h) | 30,065 s (8.4 h) |
| final validation loss | 1.079 | 3.579 |
| published as | `aemack/wsparse-wide-code-6.6e9` | `aemack/wsparse-language-2e10` |

`docs/CHECKPOINTS.md` describes the published files and how to load
them.

### Sizing the code baseline against SEAM

The code baseline is sized so that its training takes **as long as
SEAM's on the same GPUs**, while keeping **the same number of nonzero
weights** as the default 2,400-wide model. Wider is the only change: the
residual stream and the MLP grow together (`--d-mlp` = 4,096 x width /
2,400), heads stay 16 wide, and `--nonzero-from 2400,4096` lowers the
density so that every layer keeps the default model's 201k nonzero
weights and the embeddings, output matrix and biases keep theirs. The
same quarter of the activations is kept, so the weights a token actually
uses (about 50k per layer) stay the same; a wider model spreads them over
more channels and neurons.

Every weight is still stored and multiplied in full, zeros included, so a
wider model takes longer per step. `scripts/wsparse_timing.sh` times a
list of widths on the training machine (at the final density and in the
middle of the density schedule); the width whose projected training
time, plus the evaluations and checkpoints, equals SEAM's is the one
trained: 3,520, which trained in 12,129 s against SEAM's 12,267 s.

The language baseline is the default 2,400-wide model. It is not sized
to SEAM's training time: it trained in 30,065 s, against 52,950 s for
the SEAM language model.

## Commands

All commands run from `seam/`, after the data scripts
(`scripts/prepare_data_code.sh`, `scripts/prepare_data_language.sh`;
`docs/TRAINING.md`, "Ops"); the model takes its vocabulary size from the
data directory's `meta.json`.

```bash
bash scripts/train_wsparse_code.sh        # the code baseline
bash scripts/train_wsparse_language.sh    # the language baseline
```

Each runs `torchrun --nproc_per_node 8 -m baselines.wsparse` with the
settings of the table above. Rerunning a script continues from
`<out>/resume.pt` when it exists. A finished run writes
`<out>/final/final_model.pt` and `<out>/final/beeg_config.json` (the
model's configuration in the field names OpenAI's loaders use).

Options that change the model or the schedule:

| Option | Default | Meaning |
|---|---|---|
| `--layers`, `--d-model`, `--d-head`, `--d-mlp` | 12, 2400, 16, 4096 | size |
| `--afrac` | 0.25 | share of activations kept at each of the 8 places |
| `--density` | 1/214 | final share of nonzero weights per matrix |
| `--nonzero-from D,M` | off | rescale `--density` and `--embed-density` to keep the nonzero weights of a D-wide model with M neurons |
| `--embed-density` | 8 x `--density` | the same for embeddings, output matrix, biases |
| `--min-alive` | 4 | fewest weights any channel or neuron keeps |
| `--anneal-start`, `--anneal-stop` | 0.01, 0.5 | the part of training over which density falls |
| `--bigram-rows`, `--bigram-shared` | 0, 64 | rows of the bigram table (0: one per token) and how many of them are shared |
| `--lr`, `--warmup-frac`, `--wd`, `--eps` | 1.28e-2, 0.01, 0.1, 0.1 | optimizer (the released runs pass `--lr 2.56e-2`) |

## Reference numbers

Final validation loss (natural-log units per token), one run each, seed
1338, each model scored by its own training program on its data's
validation file. Losses on different tokenizers are not comparable with
each other.

| Model | Python code, 6.6B tokens | English text, 20B tokens |
|---|---|---|
| SEAM | 1.016 (522M parameters) | 3.339 (2.43B parameters) |
| Weight-sparse baseline | 1.079 (3,520 wide, 1.13B stored parameters) | 3.579 (2,400 wide, 861M stored parameters) |

Read the English comparison with these limits in mind. The baseline is
untuned on language (its learning rate was chosen on code), is not
matched to SEAM in stored parameters or in training time, and has a
bigram table that SEAM does not. Its loss was still falling at the end of
training (about 0.01 per 500 steps over the last 2,000) while SEAM's was
flat. The two training programs draw their validation windows
differently from the same file, and the windows were not checked to be
identical.

## Checks

`python bench/wsparse_check.py` (one GPU; `PYTHONPATH=.` from `seam/`)
verifies that the attention sink gives the same values and gradients as
OpenAI's form, that a small model loaded into OpenAI's own model class
gives the same output scores (this part needs a checkout of
`circuit_sparsity` on `PYTHONPATH`; `--skip-ref` skips it), that the
weight pruning keeps exactly the intended number of weights, and that
the padded output matrix (below) gives the same output scores. `--bench`
adds timings.

## In the code

* `baselines/wsparse.py`: the model (`WSGPT`), the pruning
  (`apply_weight_topk`), the density schedule (`density_at`), the
  nonzero-count matching (`nonzero_matched`), the bigram row assignment
  (`bigram_row_map`), the output product (`unembed`: a 50,257-token
  output matrix is padded to a multiple of 64 rows for speed, same
  values) and the training loop. Its docstring lists the places where it
  differs from OpenAI's code without changing what is computed.
* `bench/wsparse_check.py`: the checks above.
* `scripts/train_wsparse_code.sh`, `scripts/train_wsparse_language.sh`:
  the launch commands of the two released baselines;
  `scripts/wsparse_timing.sh`: the width timings.
* `train/tokenizers.py`: the tokenizers; `train/data.py`: data
  preparation.
