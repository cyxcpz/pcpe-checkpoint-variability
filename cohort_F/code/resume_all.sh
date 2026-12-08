#!/bin/bash
# 停电恢复脚本 — 开机后自动运行 或手动: bash ~/workspace/giao/Densefusion+gcte/resume_all.sh
source ~/anaconda3/etc/profile.d/conda.sh
conda activate densefusion18
cd ~/workspace/giao/Densefusion+gcte
LOG_DIR=experiments/supplement_logs
echo "[RESUME-ALL] Power recovery at $(date)" | tee -a $LOG_DIR/batch_progress.log

# Stage2 多seed: 跳过已有 ckpt_best 的, 恢复有 ckpt_last 的, 新跑没有的
for scale in 0.5 0.2 0.1; do
  for seed in 5002 5003; do
    scale_tag=$(echo $scale | tr "." "p")
    outdir=trained_models/stage2_pcpe_scale${scale_tag}_seed${seed}
    logfile=$LOG_DIR/stage2_scale${scale_tag}_seed${seed}.log

    if [ -f "$outdir/ckpt_best.pth" ]; then
      echo "[SKIP] $outdir done" | tee -a $LOG_DIR/batch_progress.log
      continue
    fi

    echo "[RESUME] scale=$scale seed=$seed at $(date)" | tee -a $LOG_DIR/batch_progress.log

    RESUME_FLAG=""
    if [ -f "$outdir/ckpt_last.pth" ]; then
      RESUME_FLAG="--resume $outdir/ckpt_last.pth"
      echo "  -> resuming from ckpt_last.pth" | tee -a $LOG_DIR/batch_progress.log
    else
      RESUME_FLAG="--no_auto_resume"
    fi

    python tools/train.py \
      --dataset linemod \
      --dataset_root ./datasets/linemod/Linemod_preprocessed \
      --use_gcte --use_pcpe \
      --branch_mode mixed \
      --gamma_mode fixed --gamma_value 0.20 \
      --pcpe_scale $scale \
      --seed $seed \
      --nepoch 100 \
      --batch_size 1 \
      --accum_steps 4 \
      --lr 1e-4 \
      --amp \
      --eval_every 5 \
      --outf $outdir \
      --log_dir $LOG_DIR \
      $RESUME_FLAG \
      >> $logfile 2>&1

    echo "[DONE] scale=$scale seed=$seed exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log
  done
done

echo "[FINISH-v2] Stage2 resumed batch done at $(date)" | tee -a $LOG_DIR/batch_progress.log

# 接着跑 YCB
bash run_ycb_after_stage2.sh
