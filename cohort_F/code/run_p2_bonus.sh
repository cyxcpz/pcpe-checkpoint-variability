#!/bin/bash
# P2 加分项：推理 benchmark + 注意力热图可视化
# 在 P1 eval 完成后自动衔接
source ~/anaconda3/etc/profile.d/conda.sh
conda activate densefusion18
cd ~/workspace/giao/Densefusion+gcte
LOG_DIR=experiments/supplement_logs
echo "[P2-START] Bonus experiments at $(date)" | tee -a $LOG_DIR/batch_progress.log

# --- 1. 推理速度 benchmark ---
echo "[P2-BENCH] Inference benchmark at $(date)" | tee -a $LOG_DIR/batch_progress.log
python tools/p2_benchmark.py \
    --num_points 500 \
    --num_obj 13 \
    --n_runs 200 \
    --output $LOG_DIR/benchmark_results.json \
    > $LOG_DIR/benchmark.log 2>&1
echo "[P2-BENCH-DONE] exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log

# --- 2. 注意力热图: PCPE-ON model ---
echo "[P2-ATTN] Attention visualization (PCPE-ON) at $(date)" | tee -a $LOG_DIR/batch_progress.log
python tools/p2_attention_vis.py \
    --model trained_models/stage1_mixed_gamma02_pcpe_seed1001/ckpt_best.pth \
    --dataset_root ./datasets/linemod/Linemod_preprocessed \
    --use_gcte --use_pcpe \
    --objects "1,2,5,6,8,10,13" \
    --output_dir $LOG_DIR/attention_vis/pcpe_on \
    > $LOG_DIR/attention_vis_pcpe_on.log 2>&1
echo "[P2-ATTN-DONE] PCPE-ON exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log

# --- 3. 注意力热图: PCPE-OFF model (对照) ---
echo "[P2-ATTN] Attention visualization (PCPE-OFF) at $(date)" | tee -a $LOG_DIR/batch_progress.log
python tools/p2_attention_vis.py \
    --model trained_models/stage1_mixed_gamma02_noPCPE_seed2001/ckpt_best.pth \
    --dataset_root ./datasets/linemod/Linemod_preprocessed \
    --use_gcte \
    --objects "1,2,5,6,8,10,13" \
    --output_dir $LOG_DIR/attention_vis/pcpe_off \
    > $LOG_DIR/attention_vis_pcpe_off.log 2>&1
echo "[P2-ATTN-DONE] PCPE-OFF exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log

# --- 4. 注意力热图: GRPE model ---
echo "[P2-ATTN] Attention visualization (GRPE) at $(date)" | tee -a $LOG_DIR/batch_progress.log
python tools/p2_attention_vis.py \
    --model trained_models/stage1_mixed_gamma02_grpe_seed4001/ckpt_best.pth \
    --dataset_root ./datasets/linemod/Linemod_preprocessed \
    --use_gcte --use_grpe \
    --objects "1,2,5,6,8,10,13" \
    --output_dir $LOG_DIR/attention_vis/grpe \
    > $LOG_DIR/attention_vis_grpe.log 2>&1
echo "[P2-ATTN-DONE] GRPE exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log

echo "[P2-FINISH] All P2 bonus experiments done at $(date)" | tee -a $LOG_DIR/batch_progress.log
echo "[ALL-PIPELINE-COMPLETE] Full experiment pipeline finished at $(date)" | tee -a $LOG_DIR/batch_progress.log
