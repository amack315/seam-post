#!/bin/bash
# Weight-sparse transformer baseline on language (published as aemack/wsparse-language-2e10; the baseline
# the geo analysis compares SEAM's language model with). baselines/wsparse.py: a GPT whose weight matrices
# are held mostly at zero (after Gao et al. 2025, "Weight-sparse transformers have interpretable circuits").
#
# 12 layers, residual width 2,400 (150 heads of 16), 4,096 MLP neurons, a quarter of the activations kept
# at every sparsified site, 1 weight in 214 nonzero at the end of training, 861M stored parameters. The
# GPT-2 vocabulary would make the bigram table 50,257 x 50,257, so it has 2,048 rows: the 1,984 most
# frequent tokens of the training file own a row, the others share 64 rows. Trained on the same data,
# tokens per step, steps and seed as scripts/train_seam_language.sh: 2e10 tokens of FineWeb-Edu (the
# 30B-token file of scripts/prepare_data_language.sh), 524,288 tokens per step = 8 GPUs x 16 sequences x
# 4 micro-batches x 1,024 tokens, 38,146 steps, seed 1338. The original run took 30,065 s (8.4 h) on 8 B200
# GPUs and ended at validation loss 3.579.
#
# Run from seam/. Resumable: rerun the script and it continues from out/<name>/resume.pt.
# Weights & Biases logging is off unless WANDB_PROJECT is set (and `wandb login` done).
# The final weights are written to out/<name>/final/ (final_model.pt + beeg_config.json).
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0}
DATA=${DATA:-../data/fineweb-edu-100bt-30b}
NAME=${NAME:-wsparse-language-2e10}
WANDB_ARGS=()
if [ -n "${WANDB_PROJECT:-}" ]; then WANDB_ARGS=(--wandb-project "$WANDB_PROJECT"); fi
mkdir -p out

# NPROC changes the number of GPUs, for tests only: the released run used 8 (other counts change the run).
torchrun --nproc_per_node "${NPROC:-8}" -m baselines.wsparse \
  --data "$DATA" --out "out/$NAME" --run-name "$NAME" --resume "${WANDB_ARGS[@]}" \
  --max-tokens 2e10 --batch-size 16 --grad-accum 4 --seq-len 1024 --seed 1338 --eval-every 500 \
  --ckpt-every 2000 --bigram-rows 2048 --lr 2.56e-2 \
  "$@" 2>&1 | tee -a "out/$NAME.log"
