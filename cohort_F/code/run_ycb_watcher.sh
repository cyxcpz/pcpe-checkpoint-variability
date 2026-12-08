#!/bin/bash
# 监控 Stage2 完成后自动启动 YCB 实验
source ~/anaconda3/etc/profile.d/conda.sh
conda activate densefusion18
cd ~/workspace/giao/Densefusion+gcte
LOG=experiments/supplement_logs/batch_progress.log

echo "[WATCHER] Waiting for Stage2 batch to finish... $(date)" | tee -a $LOG

while true; do
    if grep -q "FINISH-v2" $LOG 2>/dev/null; then
        echo "[WATCHER] Stage2 done, launching YCB experiments... $(date)" | tee -a $LOG
        bash run_ycb_after_stage2.sh
        break
    fi
    sleep 60
done
