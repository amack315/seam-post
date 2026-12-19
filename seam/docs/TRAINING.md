# Training SEAM

`train/train.py` is the whole training program: data loading, the model,
the optimizers, rewiring between steps, a guard against numerical
blow-ups, logging and checkpoints. The scripts in `scripts/` run it with
the exact configuration of the two released SEAM models:

| script | what it does |
|---|---|
| `scripts/prepare_data_language.sh` | makes the FineWeb-Edu data files (GPT-2 tokens) and checks their sizes |
| `scripts/prepare_data_code.sh` | makes the Python data file (`aemack/simple-python-synth`, 2,048-token Python tokenizer) |
| `scripts/train_seam_language.sh` | trains the language model (8 GPUs) |
| `scripts/train_seam_code.sh` | trains the code model (8 GPUs) |

Terms used here are defined in the glossary of `docs/ARCHITECTURE.md`.
The weight-sparse transformer that SEAM is compared with has its own page,
`docs/baselines/weight_sparse/TRAINING.md`.

## The recipe

**The recipe** is the configuration both released SEAM models were
trained with. In plain words:

* **Attention:** head-labelled attention with 8 heads
  (`docs/ARCHITECTURE.md` section 4); every core feature has a copy per
  head (`--m-head` = `--m-core`). The embedding holds only the current
  token and its categories; positional heads bring in the previous 32
  tokens. Keys are a position's 32 strongest features; 64 queries per
  position are built through the learned wiring table `W_Q`. The 4 values
  a position stores are its strongest core features after one learned
  weight per feature, and the memory's decay is read from a 128-wide
  summary of the position's keys (`--value-sel diag --value-diag-scale 5
  --d 128`).
* **No negative values:** every selection that writes the stream keeps
  the largest values, not the largest magnitudes, and writes nothing
  negative (`--pos-sel all`; `docs/ARCHITECTURE.md` section 1, "Values
  are never negative").
* **Embedding:** one feature per token plus up to 18 category features
  ("meta features") that tokens share, in a random id order (section 2).
  Which categories a token belongs to is learned during training: a
  candidate joins on trial at a small value and is kept or dropped by the
  same swap test as the rest of the wiring (section 10). Nothing is taken
  from another model.
* **MLP** (section 5): a gate that routes each feature to 8 targets (the
  feature itself, or for a head-labelled copy its core feature, plus 7
  free features); 4,096 neurons per layer, each feature driving 128 of
  them, the 256 most strongly driven firing at a position; each neuron
  writes onto 32 free features through the *push table*, and no feature
  receives more than 32 push edges in a layer; a linear *workspace* of
  width 128 adds a dense function of the whole stream to the value of
  every output the gate selects. The MLP creates new features only in
  free ids, never in a token's or category's id.
* **Readout:** 8,192 wide (`--unembed-d 8192`; section 7).
* **Starting wiring:** uniform. The drive table's targets are uniform
  random neurons, the gate's and `W_Q`'s non-fixed targets uniform
  random features (free features for the gate), and each neuron's push
  targets are drawn from the features that drive it, with token and
  category features among them redrawn as random free features.
* **Rewiring:** one rule for every wiring table (the gate, `W_Q`, the
  drive table and the push table): measure candidate connections, swap
  when the swap test predicts a gain, stop swapping at 75% of the run.
  Prices keep the in-degrees of the gate, `W_Q` and the drive table
  close to a Zipf profile and those of the push table flat (section 8).
* **Optimizer:** one rule for every row table: EdgeAdam on the gate,
  `W_Q`, the drive table and the push table, all on the visit tiers
  ("Optimizers" and "Visit tiers" below); each edge weight's update per
  step is capped at 5 (in units of the learning rate; `--edge-upd-clip
  5`). Dense parameters use AdamW.
* **Discarded steps:** a step is thrown away, with no change to the
  model, when the norm of its gradient is 10,000 or more or is more than
  100 times the median of the last 64 applied steps (`--nan-skip
  --skip-gnorm-x 100`; "The loop, per step").
* **Kernels:** the MLP picks each position's neurons, and looks up its
  connections, with its sort-free kernels (`--sm-agg bitmap --sm-lookup
  bitmap-fused`). They make the same selections as the program's default
  kernels and compute the same values up to single-precision rounding,
  faster.

### The two released runs

Both runs use the recipe at 12 layers and 524,288 tokens per step, split
into 8 micro-batches of 65,536 tokens, on 8 GPUs, with seed 1338. They
differ in the data and in the sizes that follow from it.

| | language model | code model |
|---|---|---|
| script | `scripts/train_seam_language.sh` | `scripts/train_seam_code.sh` |
| data | FineWeb-Edu, the 30B-token file (`fineweb-edu-100bt-30b`) | `aemack/simple-python-synth` (6.67B training tokens) |
| tokenizer | GPT-2 (50,257 tokens) | `tinypython_2k` (2,048 tokens) |
| sequence length; attention chunk | 1,024; 512 | 256; 256 (`--seq-len 256 --c-chunk 256 --kv-evict-every 256`) |
| sequences per GPU per micro-batch | 8 | 32 |
| core features; meta features | 131,072; 2,048 | 32,768; 128 (`--m-core 32768 --m-head 32768 --embed-metas 128`) |
| parameters | 2.43B | 522M |
| training tokens; steps | 2e10; 38,146 | 6.6e9; 12,588 |
| wall time on 8 B200s | 52,950 s (14.7 h), about 1.4 s per step | 12,267 s (3.4 h), about 1.0 s per step |
| steps discarded by the guard | 5 | 1 |
| final validation loss (nats per token) | **3.339** | **1.016** |
| published as | `aemack/seam-wide128-20b` | `aemack/seam-code-6.6e9` |

Wall times are the runs' total recorded times, evaluations, checkpoints
and start-up included. Validation losses are on each data set's own
validation file and are not comparable across the two tokenizers. Two
runs of the same script do not give bit-identical models (some gradient
sums on the GPU add in a varying order), so a rerun reads close to, not
exactly, these numbers. `docs/CHECKPOINTS.md` describes the published
checkpoints.

The language model's command (`scripts/train_seam_language.sh` holds it,
with the data and output paths as settings; `--resume` there makes a
rerun continue from the newest checkpoint):

```bash
torchrun --nproc_per_node 8 -m train.train \
  --data ../data/fineweb-edu-100bt-30b --out out/seam-language-2e10 \
  --max-tokens 2e10 --batch-size 8 --grad-accum 8 --seed 1338 \
  --warmup 200 --eval-every 100 --ckpt-every 2000 --nan-skip --no-checkpoint \
  --skip-gnorm-x 100 --spike-report 3 \
  --layers 12 --m-core 131072 --m-head 131072 --d 128 --unembed-d 8192 \
  --embed-win 1 --embed-order random \
  --embed-metas 2048 --embed-meta-k 18 --meta-rewire --meta-keep 16 --meta-tenure \
  --attn-heads 8 --pool-split --head-attn-in 0.02 --qk-rewire --qk-k 64 --qk-delta 16 --qk-adj-init random \
  --evict-dump --evict-fused --value-sel diag --value-diag-scale 5 --pos-sel all \
  --mlp gated_sparse --mlp-delta 8 --mlp-out push --ws-rank 128 \
  --sm-nh 4096 --sm-ncap 256 --sm-delta 128 --sm-track 256 --sm-a1-init uniform \
  --sm-agg bitmap --sm-lookup bitmap-fused --sm-race-every 4 \
  --push-indeg-cap 32 --push-price-kind util --push-free-only 1 \
  --gate-adj-init random --gate-free-only 1 --gate-admit-every 1 --gate-props 24 --gate-opt edge \
  --rw-race --rw-worthless-t 1.0 --rw-grace-steps 32 --rw-stats-every 32 \
  --rw-price-kind zipf --rw-price-s 1 --rw-price-beta 2 --rw-price-tables a1,gate,wq \
  --lr 1.4e-3 --edge-lr 5.6e-3 --qk-lr 4e-3 --gate-lr 0.005 --edge-upd-clip 5 \
  --tiers --qk-tiers --push-tiers
```

The scripts also pass the learned categories' remaining settings at
their default values (`--meta-src acs --meta-z0 4.0 --meta-cap 64
--meta-admit 1 --meta-start 96 --meta-size-cap 768 --meta-t0 2`, and two
that the recipe does not read: `--meta-zswap 5.5` and `--m 262144`, the
dictionary size of attention without heads). The code model's command
is the same with the data, the sizes and the lengths of the table above
(`--max-tokens 6.6e9 --batch-size 32 --seq-len 256 --c-chunk 256
--kv-evict-every 256 --m-core 32768 --m-head 32768 --embed-metas 128
--eval-every 200`).

What the less obvious flags mean:

| flags | meaning |
|---|---|
| `--no-checkpoint` | no activation checkpointing of the attention scan (faster; the recipe's batch fits without it) |
| `--embed-win 1` | the embedding holds the current token only |
| `--embed-metas 2048 --embed-meta-k 18` | 2,048 category features; 18 slots for them in each token's row |
| `--meta-rewire --meta-tenure --meta-keep 16` | learn which categories a token belongs to; judge a candidate on trial by the swap test; at most 16 established categories per token, so 2 or more slots stay free for trials ("The learned token categories" below has every setting) |
| `--nan-skip --skip-gnorm-x 100` | discard a step whose gradient norm is 10,000 or more, or more than 100 times the recent median |
| `--spike-report 3` | print which tensors carry the gradient on a step whose gradient norm is 3 times its running median (logging only; changes nothing) |
| `--qk-rewire` | rewire `W_Q` |
| `--evict-dump --evict-fused` | keep evicted values in the readout's side channel (`docs/ARCHITECTURE.md` section 6) |
| `--mlp gated_sparse --mlp-delta 8 --sm-delta 128 --sm-track 256 --sm-nh 4096 --sm-ncap 256` | the MLP: 8 gate targets per feature, 128 driven neurons per feature (the drive width) with 256 tracked slots per feature for rewiring (the 128 live edges and 128 candidates), 4,096 neurons per layer, at most 256 firing per position |
| `--mlp-out push --push-indeg-cap 32` | the neurons write through the push table (32 targets per neuron, the default `--push-c 32`); no feature receives more than 32 push edges per layer |
| `--gate-free-only 1 --push-free-only 1` | every gate edge except the fixed first one, and every push edge, targets a free feature, at the start and in rewiring |
| `--ws-rank 128` | the linear workspace, 128 wide (`docs/ARCHITECTURE.md` section 5) |
| `--sm-a1-init uniform --gate-adj-init random --qk-adj-init random` | uniform starting wiring for the drive table, the gate and `W_Q` |
| `--rw-price-kind zipf --rw-price-s 1 --rw-price-beta 2 --rw-price-tables a1,gate,wq` | prices on the drive table, the gate and `W_Q` that keep their in-degrees near a Zipf profile (`docs/ARCHITECTURE.md` section 8) |
| `--push-price-kind util` | flat prices on the push table (with the same strength, 2) |
| `--gate-opt edge` | the gate on EdgeAdam ("Optimizers") |
| `--tiers --qk-tiers --push-tiers` | per-row update frequency for the drive table and the gate, for `W_Q`, and for the push table ("Visit tiers" below) |
| `--gate-admit-every 1 --gate-props 24 --rw-worthless-t 1.0 --rw-grace-steps 32 --rw-race --sm-race-every 4` | rewiring: admit new candidates at every check, 24 nomination buckets, replace candidates with weak evidence, 32-step grace, the sampling method for nominations, nominations for the drive and push tables on 2 of 8 micro-batches |
| `--attn-heads 8 --m-core 131072 --m-head 131072` | 8 heads; 131,072 core features, each with a copy per head (1,179,648 ids in total) |
| `--qk-k 64 --qk-delta 16` | 64 queries per position; 16 `W_Q` targets per feature |
| `--pool-split --head-attn-in 0.02` | keys weigh core and attention features equally; queries from attention features start 50x weaker (`docs/ARCHITECTURE.md` 4.6) |
| `--sm-agg bitmap --sm-lookup bitmap-fused` | the MLP's sort-free kernels: same selections, same values up to rounding, faster |
| `--value-sel diag --value-diag-scale 5` | value scores = pool coefficient times one learned weight per core feature, entering the score as `1 + 5 v`, so a step at `--lr` moves the score 5 times as fast as a plain weight would (`docs/ARCHITECTURE.md` 4.3, step 3) |
| `--d 128` | width of the pool summary the decay reads |
| `--pos-sel all` | the selections that write the stream rank by the value instead of its magnitude and write no negative value: the MLP's neuron cap, the MLP's output selection, and the merges into the attention slots plus the stored value coefficients |
| `--rw-stats-every 32` | log rewiring statistics every 32 steps (logging only) |
| `--seq-len 256 --c-chunk 256 --kv-evict-every 256` | (code model) 256-token sequences, processed by attention as one chunk. The sequence length must be a multiple of the chunk, or the attention falls back to a much slower path |

Everything else is a default. Several of the program's defaults are not
the recipe (for example `--attn-heads 0`, `--mlp-out read`,
`--value-sel wv`, `--gate-opt adam`; `docs/ARCHITECTURE.md` section 12),
so a run started by hand must pass every flag above.

The fast kernels (the CUDA sources under `seam/kernels/cuda/`: the
attention scan, the positional and query heads, the decode, the
selections, the MLP and its push table, the evicted values, the loss, the
edge tables' optimizer and rewiring steps) are compiled with nvcc on
first use (about a minute each, around twenty-five in all); the
workspace's kernels are Triton. A run on several GPUs spends about five
minutes before its first step: every process builds the token tables on
one processor core.

### The learned token categories

`docs/ARCHITECTURE.md` section 10 describes the mechanism. Every setting,
with the recipe's value (all but `--embed-metas`, `--embed-meta-k`,
`--meta-rewire`, `--meta-tenure` and `--meta-keep` are the program's
defaults):

| flag | value | meaning |
|---|---|---|
| `--embed-metas`, `--embed-meta-k` | 2048 (code model: 128), 18 | number of meta features; slots per token |
| `--meta-init` | seed | each meta starts with one frequent token |
| `--meta-rewire` | on | learn the memberships |
| `--meta-src` | acs | which evidence nominates candidates (section 10.3) |
| `--meta-every`, `--meta-start` | 8, 96 | steps between checks; first check |
| `--meta-z0` | 4.0 | score at which a candidate goes on trial |
| `--meta-admit`, `--meta-cap`, `--meta-size-cap` | 1, 64, 768 | nominees per token per check; new members per meta per check; members per meta in all |
| `--meta-e0`, `--meta-grace` | 0.4, 32 | a trial's value (x the token's own); steps before it is judged |
| `--meta-tenure`, `--meta-keep` | on, 16 | judge trials by the swap test; established memberships per token at most |
| `--meta-t0` | 2 | standard errors of a trial's gradient needed to promote it ("larger") or to remove it ("smaller") |
| `--meta-decay` | 0.9 | what is kept of the evidence sums at each check |

Each check prints a line starting `[meta @step]` (nominated, promoted,
swapped out, removed, established and on trial, memberships held, share
of tokens with a full row, largest and median meta) and the same numbers
go to `metrics.jsonl` and wandb as `meta/*`. The memberships are saved
as `meta_tables_<step>.pt` at every evaluation and `meta_tables.pt` at
the end (`supports`, `values`, `meta_ids`). Checkpoints carry the
evidence tables, so a resumed run makes the same memberships as one that
never stopped, provided the checkpoint interval (`--ckpt-every`) is a
multiple of the check interval (`--meta-every`).

### The micro-batch size is part of the recipe

Each training step processes 524,288 tokens, accumulated over several
*micro-batches* (forward and backward passes) before the optimizer step.
With `--tiers`, frequently used rows are updated after every micro-batch
rather than once per step ("Visit tiers" below), so the micro-batch size
changes what training does: 8 micro-batches of 65,536 tokens (the recipe:
8 GPUs x 8 sequences of 1,024 tokens, or 8 GPUs x 32 sequences of 256,
with `--grad-accum 8`) and 4 micro-batches of 131,072 tokens are
different runs. To reproduce a result, match both the number of sequences
per micro-batch (GPUs x `--batch-size`) and `--grad-accum`, not just
their product. `train.py` prints and logs both values.

## Optimizers (`train/optim.py`)

Different kinds of parameters need different optimizers. Ordinary dense
parameters use AdamW. Edge weights are visited irregularly (an edge gets a
gradient only when its source is active and its target is selected),
which breaks standard Adam, so every edge table uses EdgeAdam (below).

| parameters | optimizer | lr flag |
|---|---|---|
| embedding values, `W_U`, the value weights `v_diag`, gains, gammas, decay head, `evict_alpha`, the workspace's `E`, `R`, `A_l`, `s_h` | `MasterAdamW` (fp32 masters, wd 0.1 on `W_U`, none on the workspace) | `--lr` |
| drive table `g1s` | `EdgeAdam` | `--edge-lr` |
| push table `push_w` | `EdgeAdam` (rows = neurons) | `--edge-lr` |
| gate `gadj` | `EdgeAdam` (`--gate-opt edge`) | `--gate-lr` |
| `W_Q` weights | `EdgeAdam` (`--qk-opt edge`, the default) | `--qk-lr` |
| attention head parameters `A`, `W_out`, `W_pos` | `MasterAdamW` | `--lr` |

**EdgeAdam** is the optimizer for every edge table. An edge `i -> n` gets a
gradient only on steps where `i` fires and `n` is selected, so per-
coordinate Adam variance decays to nothing between visits and every update
degenerates to `lr * sign(g)`. EdgeAdam factors the second moment over the
edge's endpoints, `v[i -> n] = R_i C_n / G` (row scale, target scale, global
normalizer, all exponential moving averages on the activation clock),
keeps a per-edge first moment, and bias-corrects by per-row visit counts.
A re-wired edge inherits `R_i C_n` at birth and starts with zero
momentum. Updates are self-normalized, so these parameters are not
covered by gradient clipping. Because `v` is a separable prior rather
than the edge's own second moment, the normalized update `m / sqrt(v)` is
not bounded the way per-coordinate Adam's is: an edge whose gradient far
exceeds its row x target prior could move many `lr` in one step.
`--edge-upd-clip 5` clamps it to `+-5` per edge. For the push table a row
is a neuron and a target a feature; for the gate a row is a feature and a
target a core feature.

**Learning rate**: 200 warmup steps, then a cosine decay to 10% of the
peak; every optimizer reads the same schedule, each at its own peak (the
flags above).

## Visit tiers (`--tiers`, `train/tiers.py`)

**In plain words.** Some features are used by almost every token, others
rarely. A step's gradient for a common feature averages over ~100,000
uses, far more than it needs, while a rare feature's averages over a
handful. With tiers, common features' rows are updated more often (after
every micro-batch, or every 2 or 4), rare ones once per step, so each row
gets updates of useful size.

**Precisely.** One step averages gradients over the whole batch, a
horizon set by the NOISIEST rows: a hub feature's step gradient averages
~1e5 token visits (far above its critical batch), a tail row's a handful.
`--tiers` makes the accumulation horizon a per-row quantity. Rows are
assigned horizons of 1, 2, 4 or 8 MICRO-BATCHES (`--tier-set`) from an
exponential moving average of their visit counts (`--tier-nmin` visits
per update per layer; `--tier-cap` rows per fast tier; re-tiered every
`--tier-every` steps, decided on the first GPU and broadcast); fast rows
step on interior micro-batch gradients (already averaged across GPUs); a
horizon of `2 x grad_accum` accumulates across two steps.

Which tables ride the tiers. One tier map over feature rows serves the
drive table and the gate (`--tiers`). `--qk-tiers` adds `W_Q`: its rows
are the core features, the first rows of the same map, and a row's tier
is its core feature's own visit count (an approximation: the head-labelled
copies of a feature in the pool also train its `W_Q` row). The push
table's rows are neurons, so `--push-tiers` gives it a tier map of its
own, counted from the kept-neuron lists, with the same horizons and
rules.

Because horizons are in micro-batches, the micro-batch size (`GPUs x
batch_size x sequence length` tokens) and `--grad-accum` are
hyperparameters of a tiered run (see "The micro-batch size is part of the
recipe" above): at accum 8 a tier-1 row takes eight updates per step on
65k-token gradients, at accum 4 four updates on 131k-token gradients, and
the tail tier's horizon is 8 micro-batches either way, i.e. one step at
accum 8 and two at accum 4. The cost of a finer cadence is one full
gradient all-reduce and one optimizer micro-step per micro-batch.

## The loop, per step

1. `grad_accum` micro-batches of forward + backward under DDP (PyTorch's
   multi-GPU data parallelism); after each interior backward, the due
   tier rows micro-step.
2. Global gradient clip (dense parameters only). **Skip guard**
   (`--nan-skip`): the step is discarded if the global norm is
   non-finite or `>= 1e4`, or if any gradient of the parameters outside
   the dense optimizer (`gadj`, the edge tables) has `max|g| >= 1e6`.
   Spikes can be huge but finite (1e19), and every fp32 square downstream
   (Adam's `v`, the evidence `ev2`) would overflow on them; on a skip the
   stateful squares are scrubbed together with their paired first moments
   (never alone: a zeroed second moment under a live momentum is a 1e8x
   update). More than 10 skips in 200 steps aborts. `--skip-gnorm-x 100`
   also discards a step whose global norm is more than 100 times the
   median of the last 64 applied steps (active after 32 applied steps),
   and restores the membership rule's evidence sums
   (`seam/meta_rewire.py`) to their state before that step. The reason:
   a spike of a few hundred times the usual norm passes the fixed bound,
   and if it is applied the running statistics that sit outside the
   gradient clip (the edge tables' optimizer state, the membership
   rule's sums of squared gradients) take it at full size and keep it
   for hundreds of steps.
3. `MasterAdamW.step`, then the tier accumulators, then every row optimizer.
4. Between steps: `qk_rewire_step` (every `qk_refresh_batch` steps) and
   `rewire_step` (the refresh of the gate, then of the drive table and the
   push table, each batched over layers); every re-targeted edge gets zero
   momentum in its EdgeAdam. Every 8 steps, the check of the learned
   token categories.
5. **Sync check** (`--sync-check-every`, default 100, and the last step):
   every GPU fingerprints every parameter and every buffer that must
   agree (exact integer sums over the bit patterns; the evidence and
   nomination reservoirs are local to each GPU by design and skipped,
   `train/sync_check.py`), the fingerprints are gathered, and any
   difference stops the run on every GPU, naming the tensors. DDP keeps
   parameters identical only through identical updates; this catches
   anything written outside them that drifts.

## Logging

`out/<run>/metrics.jsonl` (every `--log-every` steps: loss, lr, grad norm,
tokens per second, per-layer diagnostics; every evaluation: `val_loss`;
every refresh: swap counts and the MLP's instruments) and, with
`--wandb`, most of it to Weights & Biases (the scripts turn it on when
`WANDB_PROJECT` is set).

The validation loss is the average over 8 batches of `--eval-batch`
sequences on every GPU (`--eval-batch` defaults to the training batch),
drawn from fixed positions of the validation file that depend on the
GPU's index. Two runs therefore read the same validation tokens only at
the same `--eval-batch` and the same number of GPUs; `--eval-world 8`
makes a run on fewer GPUs read the tokens an 8-GPU run would. At the
released settings an evaluation reads 524,288 tokens.

* Every `--log-every` steps: `loss` (one GPU's share of that step, so
  noisy), `lr`, `grad_norm`, `tok_s`, `ms_per_step`, and per layer
  `gate_fill`, `churn`, `wq_drift`, `mlp_new`. To wandb only:
  `gpu_mem_gb`, `residual_rms`, and `gnorm_max` and `gnorm_max_step`,
  the largest gradient norm of any step since the previous row and the
  step it happened on, and `gnorm_med`, the median the discard rule
  compares against.
* For every discarded step: `skip/gnorm`, `skip/relative` (1 when the
  relative bound caught it) and the running count `nan/skips`.
* Every 32 steps the rewiring statistics of each wiring table (`gate_rw/*`,
  `qk_rw/*`, `a1_rw/*`, `push_rw/*`: swap rate, rows with a significant
  candidate, predicted gain, weight of new edges, and each table's
  in-degree profile, `*_rw/indeg_*`); every 8 steps the learned-category
  statistics (`meta/*`).
* Every evaluation: `val_loss`, the induction and context scores
  (`eval/*`), `hub/*`, and the firing census `feat/*`. The census counts,
  over the validation positions of that evaluation, how often each
  feature id is in the stream with a nonzero value after the embedding
  (`emb`) and after each layer (`l0`...): `feat/unseen/<layer>` is the
  share of ids never seen there, `feat/rare/<layer>` the share seen at
  under a tenth of the average rate of their kind (core features and
  per-head copies are averaged separately), `feat/reached_by/<layer>` the
  share seen in that layer or an earlier one, `feat/never_any` (also
  `_core`, `_head`) the share seen in no layer, and `feat/rare_any` the
  share seen somewhere but rare everywhere. It is a statement about a
  sample, not about the wiring: a feature nothing points at is always
  unseen, but an unseen feature may merely fire less than about once in
  500,000 positions. Each evaluation also prints the validation loss
  split by where the target token last occurred (`ctx near/far/new`:
  within 32 positions, further back, not in the context).

Per-layer diagnostics: `gate_fill` (fraction of live decode slots), `churn`
(attention's support turnover), `wq_drift` (RMS of the off-identity query
gains), `mlp_new` (MLP output features not in its input). MLP instruments
at refresh cadence: `sm_driven`, `sm_integ` (neurons with >= 2 active
inputs), `sm_cover`/`sm_dead`, `sm_lin_share` (how much of the value is
still the linear term), `push_hit` (the share of the kept neurons' push
weight that lands on outputs the gate selected), `sm_free_share`
(fraction of MLP output entries that are free features). At evaluation:
`hub/indeg1k_l{i}`, the share of gate edges pointing at the top-1024 ids.

The wandb configuration carries every `SeamConfig` field and command-line
flag plus `git_sha`, `tokens_per_step`, `total_steps` and `world_size`.
`git_sha` is `git rev-parse HEAD`, or the contents of a `GIT_SHA` file in
the working directory or repository root when the checkout has no `.git`
(write it with `git rev-parse HEAD > GIT_SHA` before copying a tree
without its history to a training machine). A run resumed with `--resume`
continues the same wandb run (its id is kept in `out/<run>/wandb_id`).

## Checkpoints and resume

`ckpt_<step>.pt` (every `--ckpt-every` steps and at the end; only the
newest is kept) holds the model state dict, every optimizer's state, the
tier map, the random-number state, the configuration, the command-line
arguments and `git_sha`. `--resume` picks the newest in `--out`. The
disk-space guard deletes the previous checkpoint before saving when the
new one would not fit.

Most of a checkpoint is rewiring bookkeeping: per table and layer the
tracked ids, their evidence `ev` and `ev2`, the nomination reservoirs and
grace counters, for every row of the drive table and the gate. The
released runs' checkpoints are 103 GB (language) and 24 GB (code), from
the first to the last. During a save the old and the new checkpoint both
exist, so leave room for two.

**The wiring freeze** (`docs/ARCHITECTURE.md` section 8) is an optional
saving that `train/train.py` applies by default and the training scripts
switch off (`SEAM_POSTFREEZE_REF=1`), because the released models were
trained without it. With it, the bookkeeping is dropped once no edge can
be swapped (75% of the run); what the model computes does not change
(every layer's output bit for bit; gradients within the GPU's run-to-run
noise). Checkpoints written after it carry no bookkeeping, the gate
wiring travels as `blocks.<l>.adj` itself, and they load into a freshly
built model (resume, evaluation) without any flag. For the language
model such a checkpoint would be about a third of the size (about 33 GB,
computed from the memory it frees, about 65 GB per GPU, not measured),
and steps after it were about 15% faster in a test on 2 H200s (not
measured on the 8-B200 configuration). To use it, remove
`SEAM_POSTFREEZE_REF=1` from the script.

**Resuming before 75% of the run is approximate.** A run resumed once
no edge can be swapped any more (the last quarter) continues as it would
have. A run resumed earlier continues correctly but is not the run it would have been: right after
the resume the wiring changes faster than it should (in a 2-GPU test,
about 50% more edges swapped at the first step after the resume, fading
over the following steps; final loss within run-to-run noise). The
likely cause is that each GPU keeps its own running evidence for the swap
test between checks, and the checkpoint saves only the first GPU's copy.

`train/slim_ckpt.py` makes an inference-only checkpoint (weights, wiring,
embedding tables, configuration); `docs/CHECKPOINTS.md` describes the
published checkpoints and how to open one.

`--halt-step N` stops a run after step `N` while keeping the schedule of
`--max-tokens` (the same warmup, cosine and swap anneal); the scripts
pass a value past the last step, so it changes nothing there.

## Ops

* **Data.** `scripts/prepare_data_language.sh` first prepares the first
  3e9 tokens of FineWeb-Edu "sample-10BT" (`python -m train.data
  prepare`, about 15 minutes on 96 cores), whose `val.bin` is the
  validation file of the language models (30,419,258 bytes, md5
  7eab3cfd3d48ae8a6972ccb704425998), then the 30B-token training file
  (`python -m train.data_parallel`: the first 40 parquet files of
  "sample-100BT", 30,089,373,643 tokens, one worker per file, a few
  minutes). The second copies the first one's `val.bin` and drops from
  training every document equal to a validation document. The training
  stream depends on the file's length (the sampler draws offsets over
  the whole file), so a file of a different size is a different run: the
  script checks the sizes. `scripts/prepare_data_code.sh` tokenizes
  `aemack/simple-python-synth` with the `tinypython_2k` tokenizer
  (`python -m train.data prepare-files`), shuffling each parquet file's
  rows with a fixed seed. Every prepared directory records its tokenizer
  and vocabulary size in `meta.json`, and the trainer sizes the embedding
  and the output matrix from it. Both scripts need `pip install -e
  '.[data]'` and access to the Hugging Face Hub.
* **Hardware.** 8 GPUs of the B200 / H200 class. The language model
  takes about 127 GB per GPU (read with nvidia-smi on one GPU at the
  same 8 sequences per GPU). The number of GPUs is part
  of the configuration (the micro-batch split above). Disk: keep room for
  two checkpoints (about 250 GB for the language model) plus the data
  (about 100 GB for the language files, 15 GB for the code file).
* **On several GPUs**, set `OMP_NUM_THREADS=16` before `torchrun` (the
  scripts do). The launcher otherwise limits each GPU's process to one
  processor thread, and the start-up (the token tables) then takes much
  longer.
* **CUDA extensions** build with nvcc on first use (about 1 minute per
  extension, cached under `seam/kernels/cuda/.torch_ext_build*` or
  `TORCH_EXTENSIONS_DIR`). Triton autotunes on the first call per
  process and GPU architecture (about 30 s). Killing a process while it
  builds an extension leaves a `lock` file in that build directory, and
  every later process that needs the extension then waits on it forever
  at step 0 with the GPUs idle: delete such locks (`find
  seam/kernels/cuda -name lock`) when no build is running.
* **Check every GPU** of a new machine before a long run (create a CUDA
  context on each device); a dead GPU shows up as a hang at start-up.
* **Disk.** A full disk stops a run when it saves; size the disk for two
  checkpoints, or pass `--no-final-ckpt` to skip the final one.
* **Scripts run as `python bench/x.py`** put `bench/` (not `seam/`) on
  the import path; set `PYTHONPATH=.` from `seam/` so that `import seam`
  loads this tree.

## Verifying a change

1. `pytest` on CPU: configuration, model construction and backward
   through the reference paths, rewiring on the reference path,
   checkpoint round trip, the fp64 attention oracle, unembed and eviction.
2. `pytest` on a GPU: every fused kernel against its reference, bitwise
   on supports and at fp32 rounding on values; the tier contract; a small
   model taking training steps on CUDA; the push table against its
   reference (`tests/test_push_mlp.py`, `tests/test_push_ops.py`), the
   workspace (`tests/test_workspace.py`), the prices
   (`tests/test_rw_price.py`).
3. Any change to rewiring or to what a refresh reads:
   `PYTHONPATH=. torchrun --nproc_per_node=8 bench/rank_check.py` (and
   `--frozen`) must report ALL RANK-IDENTICAL. DDP never re-syncs
   parameters or buffers, so a value local to one GPU that reaches a
   weight or a decision (a float sum whose order depends on GPU atomics,
   say) splits the GPUs silently; in a run, the sync check (loop step 5)
   stops it.
4. A short training run against the released run's validation curve
   (`metrics.jsonl` in the model's Hugging Face repository) at the same
   step: GPU training is not bitwise reproducible, so compare against
   the size of the difference between two runs of the same settings,
   not against zero.
