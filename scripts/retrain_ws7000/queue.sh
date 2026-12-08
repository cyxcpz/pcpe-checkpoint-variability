#!/bin/bash
# H7 train+eval queue. usage: queue.sh <max_parallel_train>
R=$HOME/pcpe_retrain;cd $R;PY=$HOME/miniconda3/envs/ml/bin/python;P=${1:-10};mkdir -p logs
declare -A SEED=([on]=6301 [rr]=6301 [lb]=6301 [off]=7301)
train(){ v=$1;s=$2;run=H7_${v}_s$s;sd=$((${SEED[$v]}+s-1))
  [ -f runs/$run/TRAIN_DONE.json ] && return 0
  [ "$SKIP_STARTED" = 1 ] && [ -d runs/$run ] && return 0
  H7_VARIANT=$v $PY -u scripts/run_train.py --run $run --seed $sd --on $([ $v = off ] && echo 0 || echo 1) --epochs 120 > logs/train_$run.log 2>&1 || { echo "$(date +%F_%T) FAIL train $run" >> logs/queue.log; return 1; }
  echo "$(date +%F_%T) done train $run" >> logs/queue.log
  for n in 1 2 3; do sd_e=$((900+n))
   for c in "clean|" "gauss16|16" "gaussclip_kinect|18.798127793391185" "gaussrms_zed2|22.2778125" "gaussrms_phoxi|35.86133333333333" "gaussrms_kinect|68.96144876325089"; do
    tag=${c%%|*}_n$n;sg=${c##*|}
    [ -f evals/$run/$tag/summary.json ] && continue
    if [ -z "$sg" ]; then env H7_VARIANT=$v PCPE_EVAL_SEED=$sd_e $PY -u scripts/run_eval.py --run $run --on 1 --tag $tag >> logs/eval_$run.log 2>&1
    else env H7_VARIANT=$v PCPE_NOISE=gauss PCPE_SIGMA=$sg PCPE_EVAL_SEED=$sd_e $PY -u scripts/run_eval.py --run $run --on 1 --tag $tag >> logs/eval_$run.log 2>&1; fi || echo "$(date +%F_%T) FAIL eval $run $tag" >> logs/queue.log
   done; done
  echo "$(date +%F_%T) done eval $run" >> logs/queue.log; }
export -f train;export PY;export -A SEED 2>/dev/null
jobs_list=(); for s in 1 2 3 4 5; do for v in on off rr lb; do jobs_list+=("$v $s"); done; done
running=0
for j in "${jobs_list[@]}"; do
  while [ $(jobs -rp | wc -l) -ge $P ]; do sleep 30; done
  train $j &
  sleep 20
done
wait; echo "$(date +%F_%T) ALL_DONE" >> logs/queue.log
