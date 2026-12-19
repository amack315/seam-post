# SEAM: Sparse Edge, Associative Memory-based transformer

SEAM is a language model (it predicts the next token of text, like GPT-2)
whose every internal quantity is a named feature. At each position, its
hidden state is not a dense vector but a short list of at most 128
features, each an id from a large dictionary (1.18 million in the
language model) with a value; a feature means one thing, such as "the
current token is *cat*", "a token like *dog* or *cat*", or something the
network has given a meaning itself. Everything not in the list is
exactly zero.

Every large weight is a wiring diagram instead of a matrix: each feature
connects to a few others (8 to 128, depending on the table) with a
learned weight, and which ones it connects to is itself learned during
training, by swapping weak connections for better candidates between
training steps. Attention is a memory looked up by feature id: earlier
positions store features under their key features, later positions look
them up, and every retrieved feature is labelled by which of 8 heads
brought it in. Work per token and parameter count grow with the number of
features times connections, not with the square of a hidden width, and
any part of the model can be read off by name. The one dense hidden
computation is deliberately small: a 128-wide linear "workspace" inside
each MLP layer.

This repository holds the code to train SEAM and the weight-sparse
transformer it is compared with (after Gao et al. 2025, "Weight-sparse
transformers have interpretable circuits"), and two analyses that compare
them: how small the circuits for 14 Python tasks are, and whether a
model can be made to answer another country's capital by swapping a few
of its connections.

## What is in this repository

| path | what it is |
|---|---|
| `seam/README.md` | the project's own introduction: the model at a glance, the layout of the code |
| `seam/docs/ARCHITECTURE.md` | what SEAM computes, in plain words first, with a glossary |
| `seam/docs/TRAINING.md` | how SEAM is trained: the configuration of the released models, the optimizers, the loop, operations |
| `seam/docs/CHECKPOINTS.md` | the released models and how to open each one |
| `seam/docs/baselines/weight_sparse/TRAINING.md` | the weight-sparse transformer baseline and how it was trained |
| `seam/seam/` | the model (PyTorch, with Triton and CUDA kernels) |
| `seam/train/` | the training program, data preparation, tokenizers, checkpoint tools |
| `seam/baselines/wsparse.py` | the weight-sparse transformer baseline |
| `seam/scripts/` | data preparation and the training command of each released model |
| `seam/analysis/circuits/` | circuit search on 14 Python tasks: SEAM against weight-sparse transformers |
| `seam/analysis/geo/` | the capital-swap experiment: SEAM, GPT-2 small and the weight-sparse baseline |
| `seam/tests/`, `seam/bench/` | tests of every kernel against a double-precision reference; multi-GPU and baseline checks |
| `datagen/` | the generator of the `aemack/simple-python-synth` dataset |

## Released models and datasets

All on Hugging Face (`seam/docs/CHECKPOINTS.md` lists the files of each
model and how to load it):

| model | what it is | final validation loss |
|---|---|---|
| `aemack/seam-wide128-20b` | SEAM, 12 layers, 2.43B parameters, 20B tokens of FineWeb-Edu (GPT-2 tokenizer) | 3.339 |
| `aemack/seam-code-6.6e9` | SEAM, 12 layers, 522M parameters, 6.6B tokens of synthetic Python (2,048-token tokenizer) | 1.016 |
| `aemack/wsparse-language-2e10` | weight-sparse transformer, 12 layers, 861M stored parameters, the same 20B tokens | 3.579 |
| `aemack/wsparse-wide-code-6.6e9` | weight-sparse transformer, 12 layers, 1.13B stored parameters, the same 6.6B tokens, sized to train as long as SEAM's code model | 1.079 |

| dataset | what it is |
|---|---|
| `aemack/simple-python-synth` | short, simple synthetic Python files, the code models' training data (made by `datagen/`) |
| `aemack/seam-circuit-tasks` | the prompts of the 14 circuit tasks |
| `aemack/seam-circuits` | every result of the circuit search |

The language models are trained on FineWeb-Edu
(`HuggingFaceFW/fineweb-edu`), prepared by `seam/scripts/prepare_data_language.sh`.

## Quick start

Everything runs from `seam/`.

```bash
cd seam
pip install -e '.[data]'      # plus PyTorch (>= 2.4, with CUDA) and Triton; nvcc builds the CUDA kernels on first use
pytest                        # on CPU: the reference paths; on a GPU: every kernel against its reference
```

Prepare the data (written to `data/` at the repository root):

```bash
bash scripts/prepare_data_language.sh   # FineWeb-Edu: the validation file and the 30B-token training file
bash scripts/prepare_data_code.sh       # aemack/simple-python-synth
```

Train each model (8 GPUs each; rerunning a script resumes it; set
`WANDB_PROJECT` to log to Weights & Biases):

```bash
bash scripts/train_seam_language.sh     # ~15 h on 8 B200s
bash scripts/train_seam_code.sh         # ~3.5 h
bash scripts/train_wsparse_language.sh  # ~8.5 h
bash scripts/train_wsparse_code.sh      # ~3.5 h
```

Open a released model:

```bash
python train/eval_ckpt.py --repo aemack/seam-wide128-20b \
  --file milestones/step_038146_final/ckpt_038146_slim.pt --prompt "The capital of France is"
```

Run the analyses (each README has its inputs, commands, hardware and
results):

* `seam/analysis/circuits/README.md`: for each of 14 Python next-token
  tasks, the smallest part of each model that still does the task, in
  SEAM's code model, our weight-sparse baseline and OpenAI's released
  weight-sparse model.
* `seam/analysis/geo/README.md`: can a model be made to answer another
  country's capital (Brussels for France) by swapping a few of its
  last-hop connections, without breaking anything else; SEAM's language
  model, GPT-2 small and the weight-sparse language baseline.

## Hardware

Training was done on 8 NVIDIA B200 GPUs per run. The SEAM language model
takes about 127 GB of memory per GPU, so it needs GPUs of the B200 / H200 class;
the number of GPUs is part of the configuration (SEAM's optimizer updates
some rows after every micro-batch, so the split of a step into
micro-batches changes the run). A SEAM language-model checkpoint is
103 GB and a save briefly needs two, so keep about 250 GB of free disk
for checkpoints, plus about 100 GB for the data. The analyses need less:
the circuits analysis runs one task per GPU (an H200 for SEAM), the geo
analysis a machine with 4 H200s.

## Correctness

Every fast kernel has a slow, simple, double-precision reference
implementation that defines what the model computes, and a test comparing
the two: the same chosen features exactly, the same values up to fp32
rounding, gradients included (`pytest` on a GPU runs them all). Rewiring
must leave every GPU with bit-identical wiring, which
`seam/bench/rank_check.py` checks on several GPUs and the training loop
re-checks every 100 steps. GPU training is not bitwise reproducible from
run to run (some gradient sums add in a varying order), so a retrained
model reads close to, not exactly, the released numbers.
