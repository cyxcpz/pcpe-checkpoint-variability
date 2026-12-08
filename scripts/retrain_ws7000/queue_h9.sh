#!/bin/bash
# H9 (PROTOCOL_H9.md): co training (5) + continuation of H7 on/off (10), then H7-style eval + H8 mech eval seed 901
R=$HOME/pcpe_retrain;cd $R;PY=$HOME/miniconda3/envs/ml/bin/python;mkdir -p logs h8
evals(){ run=$1;v=$2
  for n in 1 2 3; do sd_e=$((900+n))
   for c in "clean|" "gauss16|16" "gaussclip_kinect|18.798127793391185" "gaussrms_zed2|22.2778125" "gaussrms_phoxi|35.86133333333333" "gaussrms_kinect|68.96144876325089"; do
    tag=${c%%|*}_n$n;sg=${c##*|}; [ -f evals/$run/$tag/summary.json ] && continue
    if [ -z "$sg" ]; then env H7_VARIANT=$v PCPE_EVAL_SEED=$sd_e $PY -u scripts/run_eval.py --run $run --on 1 --tag $tag >> logs/eval_$run.log 2>&1
    else env H7_VARIANT=$v PCPE_NOISE=gauss PCPE_SIGMA=$sg PCPE_EVAL_SEED=$sd_e $PY -u scripts/run_eval.py --run $run --on 1 --tag $tag >> logs/eval_$run.log 2>&1; fi || echo "$(date +%F_%T) FAIL eval $run $tag" >> logs/h9.log
   done; done
  for c in clean gauss16; do [ -f h8/$run/${c}_s901/summary.json ] && continue
   if [ $c = clean ]; then H7_VARIANT=$v PCPE_EVAL_SEED=901 $PY -u scripts/mech_eval_h8.py --run $run --tag ${c}_s901 --out h8 >> logs/h8_$run.log 2>&1
   else H7_VARIANT=$v PCPE_NOISE=gauss PCPE_SIGMA=16 PCPE_EVAL_SEED=901 $PY -u scripts/mech_eval_h8.py --run $run --tag ${c}_s901 --out h8 >> logs/h8_$run.log 2>&1; fi || echo "$(date +%F_%T) FAIL h8 $run $c" >> logs/h9.log
  done
  echo "$(date +%F_%T) done eval $run" >> logs/h9.log; }
co(){ s=$1;run=H9_co_s$s;sd=$((6300+s))
  [ -f runs/$run/TRAIN_DONE.json ] || H7_VARIANT=co $PY -u scripts/run_train.py --run $run --seed $sd --on 1 --epochs 120 > logs/train_$run.log 2>&1 || { echo "$(date +%F_%T) FAIL train $run" >> logs/h9.log; return 1; }
  echo "$(date +%F_%T) done train $run" >> logs/h9.log; evals $run co; }
cont(){ v=$1;s=$2;run=H9c_${v}_s$s;src=H7_${v}_s$s;base=$([ $v = off ] && echo 7300 || echo 6300);sd=$((base+s))
  [ -f runs/$run/TRAIN_DONE.json ] || H7_VARIANT=$v $PY -u scripts/run_cont.py --run $run --src $src --seed $sd --on $([ $v = off ] && echo 0 || echo 1) --epochs 120 --extra 60 > logs/train_$run.log 2>&1 || { echo "$(date +%F_%T) FAIL train $run" >> logs/h9.log; return 1; }
  echo "$(date +%F_%T) done train $run" >> logs/h9.log; evals $run $v; }
for s in 1 2 3 4 5; do co $s & sleep 15; done
for s in 1 2 3 4 5; do for v in on off; do cont $v $s & sleep 15; done; done
wait; echo "$(date +%F_%T) H9_ALL_DONE" >> logs/h9.log
