#!/bin/bash
R=/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122;cd $R
echo "ALL_DONE_PLACEHOLDER_FOR_H6_FIRST" > /tmp/h6_gate
sed -i 's/until grep -q ALL_DONE logs\/queue.log/until true/' scripts/chain_h6.sh
bash scripts/chain_h6.sh >> logs/chain_h6.out 2>&1
grep -q H6_DONE logs/h6.log || exit 4
rm -f queue.lock; bash scripts/run_queue.sh >> logs/nohup.out 2>&1
