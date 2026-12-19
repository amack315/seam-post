#!/bin/bash
# wsparse_timing.sh DATA SEQ BATCH ACCUM WIDTH... : step time of the weight-sparse baseline at each residual
# width, on all 8 GPUs of this machine, with the MLP widened in proportion (d_mlp = 4096 x width / 2400,
# rounded to 32) and the number of nonzero weights held at the 2,400-wide model's
# (--nonzero-from 2400,4096). This is how the code baseline's width was chosen (3,520 wide, 6,016 neurons;
# scripts/train_wsparse_code.sh) so that its training takes as long as SEAM's code model on the same
# 8 GPUs (docs/baselines/weight_sparse/TRAINING.md). For the code baseline:
#     bash scripts/wsparse_timing.sh ../data/simple-python-synth 256 64 4 2400 3072 3456 3712
#
# Two timings per width, each the median of the logged step times after 30 warm-up steps:
#   final  the density already at its final value (the second half of training),
#   mid    density 0.5 (the anneal: the weight top-k keeps half of every matrix).
# The first 1% of training runs dense with no top-k at all; it is counted at the "mid" time.
# Prints: width d_mlp final_ms mid_ms avg_ms, where avg = 0.5 x (final + mid), the per-step time averaged
# over the density schedule. Wall-clock overhead (evaluations, checkpoints, start-up) is not included.
# Run from seam/. Logs go to $OUT (default /tmp/wsparse_timing).
set -u
DATA=$1; SEQ=$2; B=$3; A=$4; shift 4
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0}
OUT=${OUT:-/tmp/wsparse_timing}; mkdir -p "$OUT"
EXTRA=${EXTRA:-}
med() { grep -o "[0-9]* ms |" "$1" | awk '{print $1}' | tail -n +31 | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}'; }
for W in "$@"; do
  M=$(( (4096 * W / 2400 + 16) / 32 * 32 ))
  for MODE in final mid; do
    if [ $MODE = final ]; then D="--nonzero-from 2400,4096 --anneal-start 0 --anneal-stop 1e-9"
    else D="--density 0.5 --embed-density 0.5 --anneal-start 0 --anneal-stop 1e-9"; fi
    torchrun --master_port 29890 --nproc_per_node 8 -m baselines.wsparse --data "$DATA" --out "$OUT/run" \
      --d-model $W --d-mlp $M $D --seq-len $SEQ --batch-size $B --grad-accum $A --max-tokens 1e10 --halt-step 70 \
      --log-every 1 --eval-every 100000 --eval-batches 1 --ckpt-every 0 $EXTRA > "$OUT/w${W}_$MODE.log" 2>&1
    eval "T_$MODE=$(med "$OUT/w${W}_$MODE.log")"
  done
  echo "$W $M $T_final $T_mid $(( (T_final + T_mid) / 2 ))"
done
