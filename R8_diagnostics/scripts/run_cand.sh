#!/bin/bash
# R8: C3 10 models x {clean,gauss16} x seed 901; forward inference only.
set -u
R=/home/wds/workspace/dfg_pose/pcpe_r8_20261130;PY=/home/wds/miniconda3/envs/densefusion18/bin/python
cd $R; mkdir -p logs; exec 9>cand.lock; flock -n 9 || { echo locked; exit 1; }
export PCPE_EVAL_SEED=901
for run in C3_on_s2 C3_on_s3 C3_off_s5 C3_on_s1 C3_off_s1 C3_on_s4 C3_off_s2 C3_on_s5 C3_off_s3 C3_off_s4; do for c in clean gauss16; do
 tag=${c}_s901; [ -f out/$run/$tag/summary.json ] && continue
 if [ $c = gauss16 ]; then export PCPE_NOISE=gauss PCPE_SIGMA=16; else unset PCPE_NOISE PCPE_SIGMA; fi
 $PY -u scripts/cand_rt.py --run $run --tag $tag --out out >> logs/cand.log 2>&1 || { echo "FAIL $run $tag" >> logs/queue.log; exit 2; }
 echo "$(date +%F_%T) done $run $tag" >> logs/queue.log
done; done
echo "$(date +%F_%T) CAND_ALL_DONE" >> logs/queue.log
