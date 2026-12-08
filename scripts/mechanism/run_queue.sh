#!/bin/bash
# 10 models x seeds 901-905 x {clean, gauss16}; resumable; stops on first failure.
set -u
R=/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122;PY=/home/wds/miniconda3/envs/densefusion18/bin/python
cd $R; exec 9>queue.lock; flock -n 9 || { echo locked; exit 1; }
SMOKE=${SMOKE:-0}
for s in 901 902 903 904 905; do for run in C3_on_s1 C3_off_s1 C3_on_s2 C3_off_s2 C3_on_s3 C3_off_s3 C3_on_s4 C3_off_s4 C3_on_s5 C3_off_s5; do for c in clean gauss16; do
 tag=${c}_s$s; [ -f out/$run/$tag/summary.json ] && [ $SMOKE = 0 ] && continue
 if [ $c = gauss16 ]; then export PCPE_NOISE=gauss PCPE_SIGMA=16; else unset PCPE_NOISE PCPE_SIGMA; fi
 export PCPE_EVAL_SEED=$s
 if [ $SMOKE = 1 ]; then $PY -u scripts/mech_eval.py --run $run --tag $tag --out smoke --limit 30 >> logs/smoke.log 2>&1 || { echo FAIL $run $tag; exit 2; }; continue; fi
 $PY -u scripts/mech_eval.py --run $run --tag $tag --out out >> logs/$run.log 2>&1 || { echo "FAIL $run $tag" >> logs/queue.log; exit 2; }
 echo "$(date +%F_%T) done $run $tag" >> logs/queue.log
done; [ $SMOKE = 1 ] && exit 0; done; done
echo "$(date +%F_%T) ALL_DONE" >> logs/queue.log
