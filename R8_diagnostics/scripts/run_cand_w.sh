#!/bin/bash
# R8 candidate dump worker; usage: run_cand_w.sh <wait_for_first:0|1> run1 run2 ...
cd /home/wds/workspace/dfg_pose/pcpe_r8_20261130
W=$1; shift
if [ "$W" = 1 ]; then while pgrep -f "tag clean_s901 --out out" >/dev/null; do sleep 20; done; fi
export PCPE_EVAL_SEED=901
for run in "$@"; do for c in clean gauss16; do
 tag=${c}_s901; [ -f out/$run/$tag/summary.json ] && continue
 if [ $c = gauss16 ]; then export PCPE_NOISE=gauss PCPE_SIGMA=16; else unset PCPE_NOISE PCPE_SIGMA; fi
 /home/wds/miniconda3/envs/densefusion18/bin/python -u scripts/cand_rt.py --run $run --tag $tag --out out >> logs/cand_$run.log 2>&1 || { echo "FAIL $run $tag" >> logs/queue.log; exit 2; }
 echo "$(date +%F_%T) done $run $tag" >> logs/queue.log
done; done
echo "$(date +%F_%T) WORKER_DONE $*" >> logs/queue.log
