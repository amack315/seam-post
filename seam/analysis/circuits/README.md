# Circuits in SEAM and two weight-sparse transformers, on 14 Python tasks

For each of 14 Python next-token tasks and each of three models, this pipeline finds the smallest part of the model
that still does the task on every kind of prompt (its **circuit**), and scores it on prompts it was never fitted on.
The repository holds the code; the prompts, every result, every circuit and the final table are on Hugging Face.

Models: **SEAM** (`aemack/seam-code-6.6e9`); **our weight-sparse transformer** (`aemack/wsparse-wide-code-6.6e9`,
a standard transformer with mostly-zero weights, residual width 3,520, trained on the same data for as long
as SEAM on the same GPUs, `docs/baselines/weight_sparse/TRAINING.md`); **OpenAI's weight-sparse** `csp_yolo2` (Gao et
al. 2025, whose authors released the tasks' original prompts).

## Terms

* **Task.** A Python snippet that stops where the next token is decided by the code before it (`for i, x in` →
  ` enumerate` or ` range`). Two possible answers.
* **Margin, loss.** For a prompt with right token r and wrong token w, margin d = z_r − z_w (the difference of the two
  output logits) and loss ℓ = log(1 + e^(−d)).
* **Kinds of prompt.** OpenAI released 32 prompts per task. We add variants, written per task, that change exactly what
  a shortcut could rely on: other names, a decoy of the other answer, more distance, other surface forms. Each variant
  is a kind (`prompts/`). The loss of a kind, L_g, is the mean loss of its prompts.
* **Fitting / held-out prompts.** The search sees only fitting prompts (those the full model gets right; a seeded 30%
  of them, the **split**, is set aside from training and acceptance). Held-out prompts are the same kinds with names
  and values never used in fitting.
* **Node.** A part that can be kept or switched off. SEAM: one feature at one layer, or one MLP neuron. Transformers:
  one channel at one place in a layer.
* **Switching off.** A SEAM feature is removed as if never written, with every normalisation held at the full model's
  scale on the same prompt (a division by size s uses max(s, s′), s′ the circuit's own size, so removing features
  never enlarges the rest); a neuron or transformer channel is held at its average over ordinary code.
* **Edge.** One weight connecting two kept nodes. **Identity link:** a link that passes a value on unchanged with no
  weight (the residual stream; in SEAM a feature kept at two consecutive layers, or an attention feature carried from
  the layer before). Edges are reported without and with identity links.
* **Pass mark.** Every kind of fitting prompt keeps its mean loss ≤ T = max(0.15, the full model's worst kind + 0.05).

## The method

The same settings for every task and all three models (`pipeline/run_task.sh` runs every step).

1. **Node search.** A keep score τ per node, mask m = 1[τ > 0] forward with the gradient of a sigmoid backward. 600
   steps, each on 16 prompts of every kind, minimising J = P + λ·(kept nodes), where P = (mean_g L_g⁴)^(1/4) is the
   order-4 power mean of the kinds' losses (bad kinds weigh most) and λ = 10⁻³·min(1, t/300), set to 0 at any step
   whose P is above the target (the gate). Adam at learning rate 0.01, τ clamped to [−1, 1]. Every 10 steps the
   current circuit is checked on all fitting prompts and the smallest passing one is kept; an exact clean-up then
   removes nodes while it still passes (blocks of the lowest-ranked by a first-order estimate, then single nodes). The
   node search works to T_node = L* + 0.75·(T − L*), L* the full model's worst kind; the edge search gets the rest.
2. **Edge search.** Nodes fixed, one mask per connection between kept nodes (SEAM: a feature's input to a neuron, a
   feature's input to the gate, a neuron's output to a feature, each feature-to-feature pair through the workspace;
   transformers: each nonzero weight). Three starts, 600 steps each: the node search's rule on the edge masks (M), and
   a budget rule keeping the B connections of largest accumulated importance −∂L/∂m, signed (S) or in magnitude (A),
   B shrinking 1% per step while the last exact check passed and growing 1% otherwise (SEAM's gate connections are
   left to the removal pass). Each ends in a 10-minute exact removal pass.
3. **Extended removal.** The smallest passing start gets up to two 30-minute removal passes (X, X2), stopped early if
   the accuracy on the split drops by more than 0.02.
4. **Score.** The smallest passing circuit among M, S, A, X, X2 is scored on the held-out prompts next to the full model.

The circuits kept during training (the snapshots) must pass with a 2% margin (worst kind ≤ 0.98 T_node, or ≤ 0.98 T
for the edges) in SEAM's node search and in both edge searches; the transformers' node search uses the pass mark
itself. A node circuit is also preferred only if it answers at least 80% of the split right.

This follows Gao et al. (2025) (learned masks, size penalty, loss target); the per-kind pass mark, power mean, gated
penalty, snapshot, node / edge split and the edge search's starts and passes are ours. The docstrings of
`search/circuit_run.py` and `search/edge_stage.py` give every detail.

## Results

Geometric means over the 14 tasks:

| Model | Nodes | Edges | Edges with identity links |
|---|---:|---:|---:|
| SEAM | 445 | 506 | 753 |
| Our weight-sparse transformer | 849 | 511 | 930 |
| OpenAI's csp_yolo2 | 593 | 385 | 609 |

SEAM has the fewest nodes on 9 of 14 tasks, the fewest edges on 5, the fewest edges with identity links on 5.
Per task, with held-out accuracy: `final_table.md` on Hugging Face (`pipeline/collate.py` builds it).

Limits. A circuit that matches the model on the kinds of prompt the search saw does not necessarily compute the
answer the way the model does. On hand-written prompts with code structures outside the fitting kinds (five tasks;
the prompts are `closeup/<task>/probes.json` on Hugging Face), our weight-sparse transformer's node circuits answer
differently from the full model on 10 of 44 (enumerate_range), 11 of 44 (set_or_string_fixedvarname), 8 of 51
(if_ternary), 21 of 41 (while_return_true) and 20 of 48 (var_swap) prompts, 70 of 228 in all (`faithfulness.py`, run
by every transformer job). On var_swap, whose held-out prompts use unseen variable names, all circuits fall short of
SEAM's and our weight-sparse model's accuracy.

## On Hugging Face

| Repository | What the pipeline does with it |
|---|---|
| `aemack/seam-code-6.6e9` (model) | downloads SEAM: `milestones/step_012588_final/ckpt_012588_slim.pt` (4.4 GB) and `meta_tables.pt` |
| `aemack/wsparse-wide-code-6.6e9` (model) | downloads our weight-sparse transformer: `final/final_model.pt` (4.5 GB), `final/beeg_config.json` |
| `openai/circuit-sparsity` (model) | downloads csp_yolo2's weights, `model.safetensors` (1.7 GB); its config is read from OpenAI's public blob store, and its code is github.com/openai/circuit_sparsity |
| `aemack/seam-circuit-tasks` (dataset) | downloads the prompts: `originals/tasks.jsonl`, `varied/fitting.jsonl`, `varied/heldout.jsonl` |
| `aemack/simple-python-synth` (dataset) | downloads `data/train-00000.parquet` (67 MB), ordinary code for the transformers' channel averages |
| `aemack/seam-circuits` (dataset) | downloads `inputs/codefinal_means.pt` (SEAM's calibration means, made by `search/calib_seam.py`) and `closeup/<task>/probes.json` (the hand-written probes); holds every job's outputs `<model>/<task>/` (node and edge results and masks for every start and pass) and `final_table.md`; `collate.py` reads it. Jobs upload to a dataset only when `HF_REPO` is set |

## Running it

A box with GPUs of at least 141 GB (SEAM jobs; a transformer job needs ~30 GB) and this repository. Inputs and outputs
go under `$WORK` (default `/workspace`); `run_task.sh` lists every location it reads (`WORK`, `OUT`, `PROMPTS`,
`CK`, `CSP_SRC`) and uploads each job's folder only when `HF_REPO` is set.

```bash
bash seam/analysis/circuits/pipeline/setup_box.sh
```

```bash
mkdir -p /workspace/pipe && printf "seam var_swap_beeg\ncsp var_swap_beeg\n" > /workspace/pipe/jobs.txt
```

```bash
bash seam/analysis/circuits/pipeline/run_queue.sh 0 1 2 3 4 5 6 7
```

```bash
python seam/analysis/circuits/pipeline/collate.py --local /workspace/pipe
```

One `<model> <task>` per line of `jobs.txt`, longest first, one job per listed GPU. `collate.py` builds the final
table from a local output folder (`--local`) or from Hugging Face (`--repo`, default `aemack/seam-circuits`).
`SMOKE=1` runs every step of a job in a few minutes (20 training steps, 15-second removal passes), to check that the
pipeline runs; its circuits mean nothing. For SEAM, 20 node-search steps remove no node, and an edge search over the
whole model does not fit on a GPU: put a node circuit in the job's folder first, e.g. the published one
(`seam/<task>/codefinal_<task>.json` and `codefinal_<task>_fixed.pt` of `aemack/seam-circuits`, into
`$OUT/seam/<task>/`); the job then skips the node search and runs the edge searches from it.

A SEAM job takes 1.5–3.5 h on an H200. A transformer job needs no more than a ~30 GB GPU with fast fp32 arithmetic:
the searches run in fp32 without tensor cores, where an RTX PRO 6000 (~$1/h) is faster than an H200; our
weight-sparse transformer's 14 jobs took 2.7–5.4 h each on RTX PRO 6000s. GPU runs are not bitwise reproducible, so
reruns give circuits of similar, not equal, size. The weight-sparse transformers' margins are sensitive to rounding
(their top-k selections at every layer turn rounding differences into changes of up to ~5% of a margin), so the
transformer searches use deterministic dense matrix products: the same circuit always gets the same verdict within a
run.

The numbers above come from a full run of this method. The code in this folder was checked end to end with `SMOKE=1`
on all three models, not re-run in full.

## In the code

| Where | What |
|---|---|
| `pipeline/` | `setup_box.sh`, `run_task.sh` (one job), `run_queue.sh`, `pick_best.py` (chooses between starts), `upload_hf.py`, `collate.py`, `faithfulness.py` (node circuit against the full model on the hand-written probes) |
| `prompts/` | one variant module per task in `variants/` with its rationale; rules in `prompts/README.md`; `build.py` rebuilds the published prompts |
| `search/circuit_run.py`, `circuit_opt.py`, `circuit_lib.py`, `frozen_norm.py`, `circ_kernels.py`, `calib_seam.py` | SEAM node search, the masked model, the calibration means |
| `search/edge_stage.py` | SEAM edge search |
| `search/circuit_gpt.py`, `edge_stage_gpt.py` | the same for the transformers (`csp_tasks.py`: loading OpenAI's model, extracting their prompts) |
| `search/check_frozen_norm.py`, `search/circuit_ablate_check.py`, `search/tests/` | checks of the masked models against the full ones (`pytest search/tests`; on a machine without a GPU set `SEAM_CIRC_REF=1`, which uses the reference path instead of the GPU kernels; the csp test needs a circuit_sparsity checkout on `PYTHONPATH`) |
