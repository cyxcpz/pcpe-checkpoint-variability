#!/bin/bash
# Resumable sequential queue: 10 models x 5 conditions. Skips evals whose summary.json has complete_test=true.
W=/home/wds/workspace/dfg_pose/pcpe_lmo_20261123; PY=/home/wds/miniconda3/envs/densefusion18/bin/python
cd $W; export PYTHONDONTWRITEBYTECODE=1 PCPE_EVAL_SEED=901
CONDS="clean: gauss16:16 gauss22.28:22.2778125 gauss35.86:35.86133333333333 gauss68.96:68.96144876325089"
echo "$(date -Is) queue start" >> logs/queue.log
for v in on off; do for s in 1 2 3 4 5; do run=C3_${v}_s$s; on=$([ $v = on ] && echo 1 || echo 0)
 for c in $CONDS; do tag=${c%%:*}; sig=${c#*:}
  f=evals/$run/$tag/summary.json
  if [ -f $f ] && $PY -c "import json,sys;sys.exit(0 if json.load(open('$f'))['complete_test'] else 1)"; then echo "$(date -Is) skip $run $tag" >> logs/queue.log; continue; fi
  if [ -z "$sig" ]; then env -u PCPE_NOISE -u PCPE_SIGMA $PY scripts/evaluate_lmo.py --run $run --on $on --tag $tag > logs/$run.$tag.log 2>&1
  else PCPE_NOISE=gauss PCPE_SIGMA=$sig $PY scripts/evaluate_lmo.py --run $run --on $on --tag $tag > logs/$run.$tag.log 2>&1; fi
  rc=$?; echo "$(date -Is) done $run $tag rc=$rc $(tail -1 logs/$run.$tag.log | cut -c1-220)" >> logs/queue.log
 done; done; done
echo "$(date -Is) queue end" >> logs/queue.log
