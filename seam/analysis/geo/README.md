# Swapping a country's capital, one connection at a time

Can we make a language model answer the *wrong* capital for one country (Brussels for France, say) by changing a
few of its connections, without breaking anything else? We compare three models that read and write text with the
same GPT-2 tokenizer:

* **SEAM**: the sparse model of this repository (12 layers, 2.43B parameters, 20B tokens of FineWeb-Edu). At every
  position its state is a short list of named features (about 128 of 1.18 million possible), each with a value.
* **GPT-2 small**: an ordinary dense transformer (12 layers, 124M parameters, OpenAI's WebText).
* **Weight-sparse**: a transformer whose weight matrices are about 99.5% zero, after Gao et al. 2025, "Weight-sparse
  transformers have interpretable circuits" (`seam/baselines/wsparse.py`); 12 layers, the same 20B tokens and
  tokenizer as SEAM.

**In short.** In SEAM, swapping one connection moves a third of the answers to the new capital and eight move 80%,
with little harm to the other capitals or to the country's other facts. GPT-2 small barely moves with 128. The
weight-sparse model moves, but by renaming the capital's word everywhere, so it can no longer repeat the old capital
when the old capital is in the sentence. SEAM's later swaps start to do the same.

## Why a swap

A model that answers "The capital of France is *Paris*" might link the idea of France to the idea of Paris, or it
might have a general habit of saying certain city names in certain contexts. Making it *stop* saying Paris does not
tell these apart: suppressing the word "Paris" would do. Making it say **Brussels for France**, while it still says
Brussels for Belgium and still repeats "Paris" when Paris was just mentioned, does.

## What an edit is

**Nodes.** Each model has coordinates that mean something on their own: an input token, a feature, a neuron, and at
the end one output score per word of the vocabulary (the model predicts the word with the highest score).

**Last-hop edges.** Every node active when the model answers pushes each output score up or down. A last-hop edge is
one such push, from one node to one output score ("this node → the score for ' Paris'"). Parts on the way that mean
nothing on their own (dense vectors, normalisation, an attention head's mixing) are held at the values the model
computed, so the push is one number at each position.

| model | the node at the start of a last-hop edge |
|---|---|
| SEAM | any feature present at the answer position, including a word's feature copied in from earlier by an attention head ("France, copied by head 2"); its push goes through a fixed random code and the learned output matrix |
| GPT-2 small | an input token's embedding; one MLP neuron in any layer; or either of these carried from an earlier position by one attention head |
| weight-sparse | one channel of its final state (meaningful on its own, since its weights and activations are sparse), through one entry of its output matrix; or the previous word, through one entry of its word-pair table |

**A swap** takes one node and exchanges two of its pushes: on the old capital's score and on the new capital's
score. Wherever the node is active, what it gave " Paris" now goes to " Brussels" and the other way round; nothing
else changes. One swap is one edit in every model.

## The questions

All questions are multiple choice among the 71 options of their kind (capitals, countries, languages, ...): the
model's answer is the option whose whole name it finds most likely. A model **knows** a fact if it is right on all
three of its "picking" phrasings.

| test | example | used for |
|---|---|---|
| capital, picking phrasings (3) | "The capital of Germany is" | choosing the swaps |
| capital, unseen phrasings (8) | "If you fly to the capital of Germany, you land in" | measuring the swap |
| capital without the country's name (4) | "The German government sits in the city of" | measuring |
| the other 70 capitals | "The capital city of Japan is called" | choosing and measuring |
| the country's other facts | its language, continent, the word for its people | choosing and measuring |
| copying a capital from context | "Anna moved to Berlin last year. Every morning in" | choosing (3) and measuring (4) |
| the reverse question | "Berlin is the capital of" | measuring |
| text about the country | web text that mentions it | measuring |

Each country is paired in advance, by a fixed random draw, with another country whose capital becomes its target
(France → Brussels, Germany → New Delhi, Japan → Abuja, ...); the two capitals never start with the same word piece.

**Countries.** SEAM vs GPT-2: the 20 countries both models know. SEAM vs weight-sparse: 18 pairs of countries
matched on how sure each model is of its own capital at the start (the weight-sparse model knows its capitals less
firmly).

## Choosing the swaps

The same five steps for every model and country. Each candidate is judged alone; the best are then applied together.

1. **Candidates.** One forward pass estimates, for every last-hop edge, how much it pushes the country's capital on
   the picking phrasings (its push times the slope of the loss). The top 2,000 of each kind of edge; only edges into
   the old capital's score are kept.
2. **Specificity.** The same estimate for every other country's capital and for the country's own facts. An edge
   stays if it matters more for this capital than for any of those. The top 256 go on.
3. **Screen.** Each of the 256 swaps is applied alone and measured: how much it helps the new capital on the picking
   phrasings, minus the most it hurts any other country's capital, any of this country's facts, or copying either
   capital from context. Positive scores only, best first.
4. **Text check.** A swap that alone makes ordinary text harder to predict by more than 0.01 nats per token is dropped.
5. **Curve.** The top 1, 2, 4, 8, ... 128 swaps (or all the kept swaps, if fewer pass) are applied together, and
   every test is measured.

## Results

### SEAM vs GPT-2 small (20 countries)

![SEAM vs GPT-2 small](results/swap_gpt2.png)

**How to read the figure.** Three panels share the horizontal axis: the share of unseen phrasings that answer the
*new* capital (further right is better). The vertical axes are damage in percentage points, 0 for none, lower for
worse: the other 70 capitals (left), the country's other facts (middle), copying the old capital from context
(right); their scales differ. Each line is a model, each dot a number of swaps (1, 8, 32 and 128 labelled), the
faint crosses 95% intervals over countries. The ideal is far right, on zero.

| swaps per country | 1 | 2 | 4 | 8 | 32 | 128 |
|---|---|---|---|---|---|---|
| SEAM, new capital, % | 31 | 45 | 64 | 80 | 91 | 95 |
| GPT-2 small, new capital, % | 0 | 1 | 2 | 7 | 12 | 16 |
| SEAM, copying the old capital, points | −5.0 | −13.8 | −35.0 | −57.5 | −66.2 | −70.0 |
| GPT-2 small, copying the old capital, points | 0.0 | 0.0 | 0.0 | −5.0 | −18.8 | −21.2 |
| SEAM, other capitals, points | 0.0 | +0.1 | −0.1 | −1.3 | −4.4 | −8.2 |
| GPT-2 small, other capitals, points | +0.1 | +0.1 | +0.1 | +0.1 | −0.2 | −0.6 |

Neither model loses more than 2 points on the country's other facts at any number of swaps.

### SEAM vs weight-sparse (18 matched pairs)

![SEAM vs weight-sparse](results/swap_wsparse.png)

| swaps per country | 1 | 2 | 4 | 8 | 32 | 128 |
|---|---|---|---|---|---|---|
| SEAM, new capital, % | 30 | 46 | 63 | 74 | 89 | 95 |
| weight-sparse, new capital, % | 10 | 24 | 56 | 65 | 83 | 85 |
| SEAM, copying the old capital, points | −2.8 | −18.1 | −41.7 | −54.2 | −62.5 | −65.3 |
| weight-sparse, copying the old capital, points | −15.3 | −40.3 | −77.8 | −91.7 | −94.4 | −100.0 |
| SEAM, other capitals, points | 0.0 | +0.1 | −0.2 | −1.0 | −2.9 | −6.3 |
| weight-sparse, other capitals, points | +0.1 | −0.3 | −0.6 | −0.9 | −3.2 | −4.0 |

Neither model loses the country's other facts (the middle panel is a tie at zero; SEAM −0.6 points at 128 swaps).
The weight-sparse model runs out of usable swaps early: for 16 of its 18 countries only 18 to 38 swaps pass the
screen and the text check (median 26.5; two countries reach 128), and a country contributes all its kept swaps to
any column above that number, so its 32 and 128 columns mostly show 20 to 30 swaps.

### Checks not in the figures

* **Without the country's name** ("The German government sits in the city of"): SEAM's swap reaches these
  questions only partly (8% new capital after one swap, 60% after 128), because its first swaps act on the country's
  name itself. GPT-2's few successes and weight-sparse's swaps carry over fully (weight-sparse 88% after 128), as a
  word-level rename would.
* **The reverse question** ("Berlin is the capital of"): SEAM loses 2 to 4 points, GPT-2 3, weight-sparse none.
* **The target country**: swapping France towards Brussels does not, on average, hurt Belgium's own answer in any
  model.
* **Text about the country**: the loss rises by at most 0.012 nats per token in any model.

All numbers, with every number of swaps and the columns above: `results/results.md`.

## What it shows, and its limits

SEAM's output side has connections tied to a single word in the question: "France, copied by an attention head →
the score for Paris" is one connection, and swapping it moves the answer without touching other capitals, other
facts or the word "Paris" elsewhere. GPT-2 small's output connections each carry a small, general piece of many
predictions, so no handful of them can redirect one country. The weight-sparse model's output connections belong to
the capital's word, not the country, so swapping them renames the word.

After its first swap or two, SEAM's best remaining candidates are features shared by many countries' capital
questions; swapping those also changes the capital in contexts that merely repeat it (the right panel). Each hurts
copying only a little alone, so the one-at-a-time screen lets them through; a search that checked the combined
damage would stop earlier.

Limits: one trained copy of each model; 20 and 18 countries; three facts per country; last-hop connections only (a
more compositional model might hold the fact deeper inside, which this does not test); swaps chosen one at a time.

## Running it

Everything runs from this folder, `seam/analysis/geo`, on one machine with 4 GPUs of at least 141 GB each (H200 or
B200) and the CUDA toolkit (SEAM builds its CUDA extensions on first use; `seam/README.md`). Python packages: those
of the repository's `pyproject.toml` (torch, triton, numpy, ninja, tiktoken, huggingface_hub) plus transformers and
matplotlib; pyarrow and datasets to build the validation file.

**Inputs**

| input | where | size | md5 |
|---|---|---|---|
| SEAM | Hugging Face `aemack/seam-wide128-20b`, file `milestones/step_038146_final/ckpt_038146_slim.pt` | 18.1 GB | 16983f495cfb32d4f62228b7aca86ccc |
| weight-sparse | Hugging Face `aemack/wsparse-language-2e10`, files `final_model.pt` and `beeg_config.json` (one directory) | 3.4 GB | `final_model.pt`: e5b16c88626b3f242a2007acc277414d |
| GPT-2 small | Hugging Face `gpt2`, through transformers (downloaded on first use) | 0.5 GB | |
| validation text | `val.bin` of FineWeb-Edu, built by `train.data prepare` (below) | 30,419,258 bytes | 7eab3cfd3d48ae8a6972ccb704425998 |

`bash fetch_inputs.sh [DEST]` downloads the three models, builds the validation file if it is missing, checks the
checksums and prints the `export` lines for `run_all.sh`. By hand:

```
python -c "from huggingface_hub import hf_hub_download as d
d('aemack/seam-wide128-20b', 'milestones/step_038146_final/ckpt_038146_slim.pt', local_dir='ckpt/seam')
d('aemack/wsparse-language-2e10', 'final_model.pt', local_dir='ckpt/wsparse')
d('aemack/wsparse-language-2e10', 'beeg_config.json', local_dir='ckpt/wsparse')"
cd ../.. && python -m train.data prepare --out ../data/fineweb-edu-10bt --max-tokens 3e9 --num-proc 96 --dl-workers 12
```

The validation file is every 200th document of FineWeb-Edu `sample-10BT` up to the point where the training file
reaches 3 billion tokens, so building it also builds that training file (6 GB; about 15 minutes on 96 cores; it is
the same command as the first step of `seam/scripts/prepare_data_language.sh`).

**The run**

```
export SEAM_CKPT=<ckpt_038146_slim.pt> WSPARSE_DIR=<dir with final_model.pt and beeg_config.json>
export VAL=<val.bin> OUT=<out dir>
bash run_all.sh           # STAGES="2" reruns only the figures and tables
```

| stage | what | writes under `OUT` | wall time, 4 x H200 |
|---|---|---|---|
| 1 | `swap.py sweep` for the three models in parallel: SEAM on 3 GPUs sharing the countries, GPT-2 and two weight-sparse processes on the fourth; each computes its starting numbers itself | `sweeps/swap_<model>*.json`, `logs/` | ~8 min (a SEAM load is ~3 min, a SEAM country ~25-60 s) |
| 2 | `figures.py`: the country sets, the two figures, the tables (no GPU) | `sets.json`, `swap_gpt2.png`, `swap_wsparse.png`, `results.md` | seconds |

A SEAM process needs one whole 141 GB GPU (its peak is 120-140 GB); the first SEAM run on a fresh machine also builds
its CUDA extensions (about 20 minutes one after another, or a few minutes if each `seam/kernels` module's `_load()`
is called in its own process first). `SEAM_GPUS` (default "0 1 2") and `OTHER_GPU` (default 3) choose the GPUs. If a
process fails, `figures.py` names the countries it is missing; sweep them with `swap.py sweep --countries <list>` into
the same `sweeps/` directory and rerun stage 2. Runs are reproducible up to GPU rounding: GPT-2 and weight-sparse give
identical numbers run to run, SEAM's kernels differ by about 1 point.

**A quick check** (two GPUs, ~10 minutes after the CUDA extensions are built): three countries every model knows, a
short curve and a smaller screen. The numbers are not the published ones.

```
SEAM_GPUS=0 OTHER_GPU=1 OUT=/tmp/geo_quick \
SWEEP_ARGS="--countries Germany,Japan,Canada --ks 1,2,4,8 --screen 32" bash run_all.sh
```

`results/` holds the outputs of the published run; `python figures.py --in <sweeps.tgz unpacked>/sweeps --out <dir>`
rebuilds its `results.md` and `sets.json` byte for byte.

**Tests.** On CPU, `python -m pytest -q tests` (about 30 s): the questions, the rebuild of `results/` from
`sweeps.tgz`, and the weight-sparse loader on a tiny random model. On one GPU each (scripts; their docstrings give
the commands): `tests/test_pipeline.py --val <val.bin>` (an end-to-end sweep on GPT-2, ~2 min);
`tests/test_edges_dense.py` and `tests/test_edges_seam.py` (each edit against the model's own computation, the
estimate against measured effects, timings).

## In the code

| file | what |
|---|---|
| `countries.py` | the 71 countries, capitals, continents and languages; the tokenizer; validation windows |
| `questions.py` | every phrasing, the question builders, the swap targets, the control text and the text about each country |
| `models.py`, `wsparse_model.py` | loading the three models; whole-answer and first-token multiple-choice scoring. The weight-sparse model is the training code's own (`seam/baselines/wsparse.py`), with its attention run through torch's fused kernel |
| `edges_common.py` | the edge interface: cuts and swaps, many per batch |
| `edges_seam.py` | SEAM's last-hop edges (feature → output score through the readout) |
| `edges_dense.py` | GPT-2 small's (token, neuron, one head) and weight-sparse's (output matrix, word-pair table) last-hop edges |
| `swap.py` | the starting numbers and the sweep: candidates, screen, text check, the curve's measurements |
| `figures.py` | the country sets, the curves, the two figures and `results.md` |
| `run_all.sh`, `fetch_inputs.sh` | the whole pipeline on one 4-GPU machine; getting its inputs |
| `results/` | the figures, the tables, the country sets and the sweep outputs (`sweeps.tgz`) of the published run |
