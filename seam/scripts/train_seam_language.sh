#!/bin/bash
# SEAM language model (published as aemack/seam-wide128-20b; the model the geo analysis reads).
#
# 12 layers, 2.43B parameters, trained on 2e10 tokens of FineWeb-Edu (the 30B-token file of
# scripts/prepare_data_language.sh), 524,288 tokens per step = 8 GPUs x 8 sequences x 8 micro-batches
# x 1,024 tokens, 38,146 steps, seed 1338. The original run took 52,950 s (14.7 h) on 8 B200 GPUs and
# ended at validation loss 3.339.
#
# Hardware: 8 GPUs with ~130 GB of memory each (B200 / H200 class). The number of GPUs is part of the
# configuration: the visit tiers (--tiers) count in micro-batches, so 8 GPUs x 8 sequences x 8
# micro-batches is not interchangeable with another split of the same 524,288 tokens.
# Disk: a training checkpoint is ~103 GB; the newest one is kept and a save briefly needs two, so keep
# ~250 GB free under out/ (with FREEZE=1, checkpoints after 75% of the run are ~33 GB).
#
# Run from seam/. Resumable: rerun the script and it continues from the newest out/<name>/ckpt_*.pt.
# Weights & Biases logging is off unless WANDB_PROJECT is set (and `wandb login` done).
# The first step compiles the CUDA extensions (~1 min each) and autotunes the Triton kernels.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0}
# The released runs were trained without the wiring freeze (seam/wiring_freeze.py), which the code now
# applies by default at 75% of the run; FREEZE=1 turns it on (less memory and time, the same forward pass).
if [ "${FREEZE:-0}" = 1 ]; then unset SEAM_POSTFREEZE_REF; else export SEAM_POSTFREEZE_REF=1; fi
DATA=${DATA:-../data/fineweb-edu-100bt-30b}
NAME=${NAME:-seam-language-2e10}
WANDB_ARGS=()
if [ -n "${WANDB_PROJECT:-}" ]; then WANDB_ARGS=(--wandb --wandb-project "$WANDB_PROJECT"); fi
mkdir -p out

# NPROC changes the number of GPUs, for tests only: the released run used 8 (other counts change the run).
torchrun --nproc_per_node "${NPROC:-8}" -m train.train \
  --data "$DATA" --out "out/$NAME" --run-name "$NAME" --resume "${WANDB_ARGS[@]}" \
  --max-tokens 2e10 --halt-step 38147 --batch-size 8 --grad-accum 8 --seed 1338 \
  --warmup 200 --eval-every 100 --ckpt-every 2000 --nan-skip --no-checkpoint \
  --skip-gnorm-x 100 --spike-report 3 \
  --layers 12 --m 262144 --m-core 131072 --m-head 131072 --d 128 --unembed-d 8192 \
  --embed-win 1 --embed-order random \
  --embed-metas 2048 --embed-meta-k 18 --meta-rewire --meta-src acs --meta-z0 4.0 --meta-zswap 5.5 \
  --meta-cap 64 --meta-admit 1 --meta-start 96 --meta-size-cap 768 --meta-keep 16 --meta-tenure --meta-t0 2 \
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
  --tiers --qk-tiers --push-tiers \
  "$@" 2>&1 | tee -a "out/$NAME.log"
