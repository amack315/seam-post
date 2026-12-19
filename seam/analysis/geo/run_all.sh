#!/bin/bash
# The whole swap experiment on one machine with 4 GPUs of >= 141 GB (README.md, "Running it"). Every stage can be
# rerun alone: STAGES="2".
#
#   export SEAM_CKPT=<path>/ckpt_038146_slim.pt WSPARSE_DIR=<dir with final_model.pt + beeg_config.json>
#   export VAL=<path>/val.bin OUT=<out dir>
#   bash run_all.sh
#
# Optional: SWEEP_ARGS is passed to every swap.py sweep (e.g. SWEEP_ARGS="--countries France,Japan --ks 1,2,4
# --screen 32" for a quick smoke test; the published run uses the defaults).
#
# stage 1: the sweeps, all in parallel. SEAM on the GPUs in SEAM_GPUS (default "0 1 2"), one process per GPU (a SEAM
#          process needs a whole 141 GB GPU), sharing the countries through a queue directory; GPT-2 small and two
#          weight-sparse processes (also sharing a queue) on OTHER_GPU (default 3). Each process loads its model and
#          computes the starting numbers itself.
# stage 2: the country sets, the two figures and the tables (figures.py; no GPU).
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
cd "$HERE"
: "${SEAM_CKPT:?set SEAM_CKPT}"; : "${WSPARSE_DIR:?set WSPARSE_DIR}"; : "${VAL:?set VAL}"; : "${OUT:?set OUT}"
export PYTHONPATH="$(readlink -f "$HERE/../..")${PYTHONPATH:+:$PYTHONPATH}"     # the seam/ tree
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STAGES=${STAGES:-"1 2"}
SEAM_GPUS=${SEAM_GPUS:-"0 1 2"}
OTHER_GPU=${OTHER_GPU:-3}
PY=${PY:-python}
SWEEP_ARGS=${SWEEP_ARGS:-}
mkdir -p "$OUT/sweeps" "$OUT/logs"
has() { [[ " $STAGES " == *" $1 "* ]]; }
log() { echo "$(date -u +%T) $*"; }

if has 1; then
  rm -rf "$OUT/queue_seam" "$OUT/queue_wsparse"
  pids=()
  for g in $SEAM_GPUS; do
    CUDA_VISIBLE_DEVICES=$g $PY swap.py sweep --model "seam:$SEAM_CKPT" --val "$VAL" --queue "$OUT/queue_seam" \
      --out "$OUT/sweeps/swap_seam_$g.json" $SWEEP_ARGS > "$OUT/logs/seam_$g.log" 2>&1 & pids+=($!)
  done
  CUDA_VISIBLE_DEVICES=$OTHER_GPU $PY swap.py sweep --model gpt2 --val "$VAL" \
    --out "$OUT/sweeps/swap_gpt2.json" $SWEEP_ARGS > "$OUT/logs/gpt2.log" 2>&1 & pids+=($!)
  for i in 0 1; do
    CUDA_VISIBLE_DEVICES=$OTHER_GPU $PY swap.py sweep --model "wsparse:$WSPARSE_DIR" --val "$VAL" \
      --queue "$OUT/queue_wsparse" --out "$OUT/sweeps/swap_wsparse_$i.json" $SWEEP_ARGS > "$OUT/logs/wsparse_$i.log" 2>&1 & pids+=($!)
  done
  log "stage 1: ${#pids[@]} sweep processes started; logs in $OUT/logs"
  fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ $fail = 0 ] || { log "stage 1: a sweep process failed (see $OUT/logs)"; exit 1; }
  log "stage 1: done"
fi
if has 2; then
  log "stage 2: country sets, figures, tables"
  $PY figures.py --in "$OUT/sweeps" --out "$OUT" > "$OUT/logs/figures.log"
  log "stage 2: $OUT/swap_gpt2.png, $OUT/swap_wsparse.png, $OUT/results.md"
fi
log "done"
