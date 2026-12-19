#!/bin/bash
# run_queue.sh G0 [G1 ...]: run_task.sh for the "<model> <task>" lines of $OUT/jobs.txt, one job per listed GPU,
# from a shared counter ($OUT/next, flock). List the longest jobs first. OUT defaults to $WORK/pipe (WORK: /workspace);
# every other variable run_task.sh reads (WORK, PROMPTS, CK, CSP_SRC, HF_REPO, SMOKE) is passed through.
WORK=${WORK:-/workspace}; OUT=${OUT:-$WORK/pipe}; export WORK OUT; HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p $OUT
[ -f $OUT/next ] || echo 0 > $OUT/next
worker() {
  while true; do
    L=$(flock $OUT/lock bash -c "n=\$(cat $OUT/next); l=\$(sed -n \"\$((n+1))p\" $OUT/jobs.txt); [ -n \"\$l\" ] && echo \$((n+1)) > $OUT/next; echo \"\$l\"")
    [ -z "$L" ] && break
    bash $HERE/run_task.sh $1 $L
  done
}
for G in "$@"; do worker $G & done
wait
