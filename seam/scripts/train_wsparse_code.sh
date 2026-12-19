#!/bin/bash
# Weight-sparse transformer baseline on code (published as aemack/wsparse-wide-code-6.6e9; the baseline the
# circuits analysis compares SEAM's code model with). baselines/wsparse.py: a GPT whose weight matrices are
# held mostly at zero (after Gao et al. 2025, "Weight-sparse transformers have interpretable circuits").
#
# 12 layers, residual width 3,520 (220 heads of 16), 6,016 MLP neurons, a quarter of the activations kept
# at every sparsified site, a 2,048 x 2,048 bigram table. The number of nonzero weights is that of a
# 2,400-wide model with 4,096 neurons at 1 weight in 214 (--nonzero-from 2400,4096: ~201k per layer); the
# width was chosen so that training takes as long as SEAM's code model on the same GPUs
# (scripts/wsparse_timing.sh). Trained on the same data, tokens per step, steps and seed as
# scripts/train_seam_code.sh: 6.6e9 tokens of aemack/simple-python-synth (scripts/prepare_data_code.sh),
# 524,288 tokens per step = 8 GPUs x 64 sequences x 4 micro-batches x 256 tokens, 12,588 steps, seed 1338.
# The original run took 12,129 s (3.4 h) on 8 B200 GPUs and ended at validation loss 1.079.
#
# Run from seam/. Resumable: rerun the script and it continues from out/<name>/resume.pt.
# Weights & Biases logging is off unless WANDB_PROJECT is set (and `wandb login` done).
# The final weights are written to out/<name>/final/ (final_model.pt + beeg_config.json).
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0}
DATA=${DATA:-../data/simple-python-synth}
NAME=${NAME:-wsparse-wide-code-6.6e9}
WANDB_ARGS=()
if [ -n "${WANDB_PROJECT:-}" ]; then WANDB_ARGS=(--wandb-project "$WANDB_PROJECT"); fi
mkdir -p out

# NPROC changes the number of GPUs, for tests only: the released run used 8 (other counts change the run).
torchrun --nproc_per_node "${NPROC:-8}" -m baselines.wsparse \
  --data "$DATA" --out "out/$NAME" --run-name "$NAME" --resume "${WANDB_ARGS[@]}" \
  --max-tokens 6.6e9 --batch-size 64 --grad-accum 4 --seed 1338 --eval-every 200 --ckpt-every 2000 \
  --d-model 3520 --d-mlp 6016 --nonzero-from 2400,4096 --lr 2.56e-2 \
  "$@" 2>&1 | tee -a "out/$NAME.log"
