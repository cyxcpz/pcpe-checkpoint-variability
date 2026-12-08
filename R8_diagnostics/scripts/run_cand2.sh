#!/bin/bash
# R8 reduced list: 3 weak + 4 strong cohort-A models (time budget). Waits for the orphaned first run.
cd /home/wds/workspace/dfg_pose/pcpe_r8_20261130
while pgrep -f "tag clean_s901 --out out" >/dev/null; do sleep 20; done
export PCPE_EVAL_SEED=901
for run in C3_on_s2 C3_on_s3 C3_off_s5 C3_on_s1 C3_off_s1 C3_on_s4 C3_off_s2; do for c in clean gauss16; do
 tag=${c}_s901; [ -f out/$run/$tag/summary.json ] && continue
 if [ $c = gauss16 ]; then export PCPE_NOISE=gauss PCPE_SIGMA=16; else unset PCPE_NOISE PCPE_SIGMA; fi
 /home/wds/miniconda3/envs/densefusion18/bin/python -u scripts/cand_rt.py --run $run --tag $tag --out out >> logs/cand.log 2>&1 || { echo "FAIL $run $tag" >> logs/queue.log; exit 2; }
 echo "$(date +%F_%T) done $run $tag" >> logs/queue.log
done; done
echo "$(date +%F_%T) CAND_ALL_DONE" >> logs/queue.log
