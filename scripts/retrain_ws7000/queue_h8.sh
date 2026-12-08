#!/bin/bash
# H8: after all H7 trainings finish, mech_eval clean+gauss16 seed 901 for 20 models (4 parallel)
R=$HOME/pcpe_retrain;cd $R;PY=$HOME/miniconda3/envs/ml/bin/python;mkdir -p logs h8
until [ $(ls runs/H7_*/TRAIN_DONE.json 2>/dev/null | wc -l) -ge 20 ]; do sleep 300; done
one(){ run=$1;v=$(echo $run|cut -d_ -f2)
 for c in clean gauss16; do [ -f h8/$run/${c}_s901/summary.json ] && continue
  if [ $c = clean ]; then H7_VARIANT=$v PCPE_EVAL_SEED=901 $PY -u scripts/mech_eval_h8.py --run $run --tag ${c}_s901 --out h8 >> logs/h8_$run.log 2>&1
  else H7_VARIANT=$v PCPE_NOISE=gauss PCPE_SIGMA=16 PCPE_EVAL_SEED=901 $PY -u scripts/mech_eval_h8.py --run $run --tag ${c}_s901 --out h8 >> logs/h8_$run.log 2>&1; fi || echo "$(date +%F_%T) FAIL h8 $run $c" >> logs/h8.log
 done; echo "$(date +%F_%T) done h8 $run" >> logs/h8.log; }
for r in runs/H7_*; do run=$(basename $r); while [ $(jobs -rp|wc -l) -ge 4 ]; do sleep 20; done; one $run & done
wait; echo "$(date +%F_%T) H8_ALL_DONE" >> logs/h8.log
