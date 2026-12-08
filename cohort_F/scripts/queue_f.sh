#!/bin/bash
# Cohort F (post-hoc optimization control): conv3_t LeakyReLU(0.01). usage: queue_f.sh <max_parallel>
R=/data/pcpe_f;cd $R;PY=$HOME/miniconda3/envs/ml/bin/python;P=${1:-10};mkdir -p logs
export PCPE_T3ACT=leaky
train(){ v=$1;s=$2;run=F_${v}_s$s;base=$([ $v = off ] && echo 37300 || echo 36300);sd=$((base+s))
  if [ ! -f runs/$run/TRAIN_DONE.json ]; then
   H7_VARIANT=$v $PY -u scripts/run_train.py --run $run --seed $sd --on $([ $v = off ] && echo 0 || echo 1) --epochs 120 > logs/train_$run.log 2>&1 || { echo "$(date +%F_%T) FAIL train $run" >> logs/queue.log; return 1; }
   echo "$(date +%F_%T) done train $run" >> logs/queue.log; fi
  for n in 1 2 3; do sd_e=$((900+n))
   for c in "clean|" "gauss16|16" "gaussrms_phoxi|35.86133333333333" "gaussrms_kinect|68.96144876325089"; do
    tag=${c%%|*}_n$n;sg=${c##*|}
    [ -f evals/$run/$tag/summary.json ] && continue
    if [ -z "$sg" ]; then env H7_VARIANT=$v PCPE_EVAL_SEED=$sd_e $PY -u scripts/run_eval.py --run $run --on 1 --tag $tag >> logs/eval_$run.log 2>&1
    else env H7_VARIANT=$v PCPE_NOISE=gauss PCPE_SIGMA=$sg PCPE_EVAL_SEED=$sd_e $PY -u scripts/run_eval.py --run $run --on 1 --tag $tag >> logs/eval_$run.log 2>&1; fi || echo "$(date +%F_%T) FAIL eval $run $tag" >> logs/queue.log
   done; done
  echo "$(date +%F_%T) done eval $run" >> logs/queue.log; }
export -f train;export PY
jobs_list=(); for s in 1 2 3 4 5; do for v in on off; do jobs_list+=("$v $s"); done; done
for j in "${jobs_list[@]}"; do
  while [ $(jobs -rp | wc -l) -ge $P ]; do sleep 30; done
  train $j & sleep 20
done
wait
$PY -u scripts/head_probe.py --root $R --runs $R/runs --out $R/probe F_on_s1 F_on_s2 F_on_s3 F_on_s4 F_on_s5 F_off_s1 F_off_s2 F_off_s3 F_off_s4 F_off_s5 > logs/probe.log 2>&1
echo "$(date +%F_%T) ALL_DONE" >> logs/queue.log
