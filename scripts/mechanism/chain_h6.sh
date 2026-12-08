#!/bin/bash
# Waits for main queue ALL_DONE, then runs H6 interventions (5 ON x 2 modes x 3 conditions, seed 901).
R=/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122;PY=/home/wds/miniconda3/envs/densefusion18/bin/python;cd $R
until grep -q ALL_DONE logs/queue.log 2>/dev/null; do grep -q FAIL logs/queue.log 2>/dev/null && { echo "main queue failed" >> logs/h6.log; exit 2; }; sleep 60; done
[ -f analysis/c_radius.json ] || $PY scripts/calc_c.py >> logs/h6.log 2>&1 || exit 3
C=$(python3 -c "import json;print(json.load(open('analysis/c_radius.json'))['c'])")
export PCPE_EVAL_SEED=901
for run in C3_on_s1 C3_on_s2 C3_on_s3 C3_on_s4 C3_on_s5; do for mode in robust_radius band_trunc; do for cond in clean gaussrms_zed2 gaussrms_phoxi; do
  tag=${mode}_${cond}; [ -f h6/$run/$tag/summary.json ] && continue
  case $cond in clean) unset PCPE_NOISE PCPE_SIGMA;; gaussrms_zed2) export PCPE_NOISE=gauss PCPE_SIGMA=22.2778125;; gaussrms_phoxi) export PCPE_NOISE=gauss PCPE_SIGMA=35.86133333333333;; esac
  $PY -u scripts/intervene_eval.py --run $run --mode $mode --tag $tag --c $C --out h6 >> logs/h6.log 2>&1 || { echo "FAIL $run $tag" >> logs/h6.log; exit 4; }
done; done; done
echo "$(date +%F_%T) H6_DONE" >> logs/h6.log
