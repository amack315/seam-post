#!/bin/bash
# run_task.sh GPU MODEL TASK: the whole circuit search for one model (seam | wsparse | csp) and one task, on one GPU.
# Outputs go to $OUT/<model>/<task>/; with HF_REPO set (e.g. HF_REPO=<user>/seam-circuits) the folder is then
# uploaded to that Hugging Face dataset under <model>/<task>/ (needs write access). Needs the inputs setup_box.sh
# downloads.
#
# THE METHOD (../README.md explains it):
#  1. NODE SEARCH to 75% of the loss allowance (--node-budget 0.75): learned keep scores, a pass mark per kind of
#     prompt, the order-4 power mean of the kinds' losses, a size penalty switched off above the target, a snapshot
#     every 10 steps, then an exact clean-up.
#     Transformers, on the five tasks with hand-written probes ($WORK/probes/<task>.json): faithfulness.py counts the
#     probes on which the node circuit answers differently from the full model.
#  2. EDGE SEARCH, three starts on the node circuit, each ending in an exact removal pass ($EDGE_SECS s):
#       M = the node search's rule on edge masks;  S / A = budget mode (keep the top B by accumulated signed / absolute
#       first-order importance; B shrinks 1% per step while the exact check on all fitting prompts passes).
#     SEAM masks drive, gate, push and workspace edges (gate edges only in the removal pass of S / A); the
#     transformers mask every nonzero weight between kept channels.
#  3. EXTENDED REMOVAL: the smallest passing start gets up to two removal passes ($EXT_SECS s each), stopped early when
#     the accuracy on the node search's 30% split (mean over kinds) drops more than 0.02 below where the first began;
#     the second runs only if the first hit its time cap.
#
# Locations (environment variables, defaults in brackets):
#   WORK     where setup_box.sh put the inputs [/workspace]
#   OUT      outputs [$WORK/pipe]
#   PROMPTS  fitting.jsonl, heldout.jsonl, originals.jsonl [$WORK/prompts]
#   CK       checkpoints [$WORK/ck]
#   CSP_SRC  checkout of github.com/openai/circuit_sparsity [$WORK/circuit_sparsity]
#   HF_REPO  Hugging Face dataset to upload to [none: no upload]
# SMOKE=1: a few-minute run of every step (20 mask-training steps, 15 s removal passes) to check that the pipeline
# runs end to end; its circuits mean nothing.
G=$1; M=$2; T=$3
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SEAM=$(cd "$HERE/../../.." && pwd)                  # the seam/ tree
S=$HERE/../search; P=$HERE
WORK=${WORK:-/workspace}
OUT=${OUT:-$WORK/pipe}; PROMPTS=${PROMPTS:-$WORK/prompts}; CK=${CK:-$WORK/ck}
CSP_SRC=${CSP_SRC:-$WORK/circuit_sparsity}; HF_REPO=${HF_REPO:-}
F=$PROMPTS/fitting.jsonl; H=$PROMPTS/heldout.jsonl; O=$PROMPTS/originals.jsonl
D=$OUT/$M/$T; mkdir -p $D
cd "$SEAM"
export OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$G
if [ "${SMOKE:-0}" = 1 ]; then
  STEPS=20; NODE_SECS=15; FINAL_SECS=15; EDGE_SECS=15; EXT_SECS=15
else
  STEPS=600; NODE_SECS=90; FINAL_SECS=900; EDGE_SECS=600; EXT_SECS=1800
fi
COMMON="--ks 1e-3 --steps $STEPS --anneal 0.5 --lr 0.01 --polish-secs $NODE_SECS --final-polish-secs $FINAL_SECS \
  --bs 32 --group-p 4 --group-k 16 --snap-every 10 --task-file $F --tasks $T --node-budget 0.75"
BUD="--opt sgd --sgd-lr 1 --budget-rate 0.01"
log() { echo "$(date -u +%H:%M) $M $T $*" >> $OUT/progress.log; }
log start

if [ $M = seam ]; then
  export PYTHONPATH=$SEAM SEAM_EVICT_PADDED=1 SEAM_CIRC_SELSTE=1
  SC=$CK/code/milestones/step_012588_final/ckpt_012588_slim.pt
  cp $WORK/codefinal_means.pt $D/codefinal_means.pt
  [ -f $D/codefinal_${T}_fixed.pt ] || python $S/circuit_run.py --ckpt $SC --tag codefinal $COMMON --out $D \
    > $D/node.log 2>&1
  log node done
  EA="--ckpt $SC --tag codefinal --task-file $F --task $T --heldout $H --kinds drive,ws,gate,push --snap-every 10"
  edge() {  # edge NAME args...: one edge search in its own folder (node circuit, node json and means copied in)
    local N=$1; shift; local E=$D/edge_$N; mkdir -p $E
    cp $D/codefinal_${T}_fixed.pt $D/codefinal_${T}.json $D/codefinal_means.pt $E/
    [ -f $E/codefinal_${T}_edges.json ] || python $S/edge_stage.py $EA --out $E "$@" > $E/edge.log 2>&1
    log edge $N done
  }
  edge M --steps $STEPS --polish-secs $EDGE_SECS
  edge S --steps $STEPS $BUD --gate-train 0 --polish-secs $EDGE_SECS
  edge A --steps $STEPS $BUD --gate-train 0 --rank abs --polish-secs $EDGE_SECS
  read B BARGS <<< "$(python $P/pick_best.py seam $D M S A)"
  if [ -n "$B" ]; then
    edge X --steps 0 $BARGS --init-edges $D/edge_$B/codefinal_${T}_edges.pt --polish-secs $EXT_SECS --val-stop 1 \
      --val-acc-drop 0.02
    REF=$(python $P/pick_best.py ref $D/edge_X/codefinal_${T}_edges.json $EXT_SECS)
    [ -n "$REF" ] && edge X2 --steps 0 $BARGS --init-edges $D/edge_X/codefinal_${T}_edges.pt --polish-secs $EXT_SECS \
      --val-stop 1 --val-acc-drop 0.02 --val-acc-ref $REF
  fi

else
  export PYTHONPATH=$SEAM:$CSP_SRC
  if [ $M = wsparse ]; then MA="--model wsparse --ckpt $CK/wsparse/final --tag wsparse"; NA=""; EP=1
  else export CSP_SAFETENSORS=$CK/csp_hf/model.safetensors
       MA="--model csp --ckpt csp_yolo2 --tag csp"; NA="--cal docs"; EP=0; fi
  [ -f $D/${M}_${T}.json ] || python $S/circuit_gpt.py $MA $NA --eot-prefix $EP \
    --train $WORK/data/simple-python-synth/train.bin $COMMON --out $D > $D/node.log 2>&1
  log node done
  # the node circuit on the hand-written probes of the five close-up tasks (faithfulness.py)
  PR=$WORK/probes/$T.json
  [ -f $PR ] && [ ! -f $D/faithfulness.json ] && python $P/faithfulness.py $MA --task $T --dir $D --probes $PR \
    > $D/faithfulness.log 2>&1
  E="python $S/edge_stage_gpt.py $MA --out $D --task-file $F --task $T --heldout $H --orig-file $O --eot-prefix $EP --snap-every 10"
  edge() {  # edge NAME args...: one edge search, results <model>_<task>_edges_NAME.{json,pt}
    local N=$1; shift
    [ -f $D/${M}_${T}_edges_$N.json ] || $E "$@" --out-name ${M}_${T}_edges_$N > $D/edge_$N.log 2>&1
    log edge $N done
  }
  edge M --steps $STEPS --polish-secs $EDGE_SECS
  edge S --steps $STEPS $BUD --rank signed --polish-secs $EDGE_SECS
  edge A --steps $STEPS $BUD --rank abs --polish-secs $EDGE_SECS
  read B RANK <<< "$(python $P/pick_best.py gpt $D/${M}_${T}_edges M S A)"
  if [ -n "$B" ]; then
    edge X --steps 0 --init-edges $D/${M}_${T}_edges_$B.pt --rank $RANK --polish-secs $EXT_SECS --val-stop 1 \
      --val-acc-drop 0.02
    REF=$(python $P/pick_best.py ref $D/${M}_${T}_edges_X.json $EXT_SECS)
    [ -n "$REF" ] && edge X2 --steps 0 --init-edges $D/${M}_${T}_edges_X.pt --rank $RANK --polish-secs $EXT_SECS \
      --val-stop 1 --val-acc-drop 0.02 --val-acc-ref $REF
  fi
fi

log searches done
if [ -n "$HF_REPO" ]; then
  python $P/upload_hf.py $D $HF_REPO $M/$T >> $OUT/upload.log 2>&1 && log uploaded
fi
