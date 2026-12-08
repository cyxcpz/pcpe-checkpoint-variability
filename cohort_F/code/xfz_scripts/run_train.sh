#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate densefusion18
cd ~/workspace/dfg_pose/Densefusion+gcte
LOG=experiments/supplement_logs
mkdir -p trained_models/stage2_pcpe_scale0p2_seed5002 trained_models/stage2_pcpe_scale0p2_seed5003 $LOG

echo "[4070-START] at $(date)" > $LOG/batch_progress.log

# Experiment 1: scale=0.2 seed=5002
echo "[TRAIN] scale=0.2 seed=5002 at $(date)" | tee -a $LOG/batch_progress.log
python tools/train.py \
    --dataset linemod \
    --dataset_root ./datasets/linemod/Linemod_preprocessed \
    --use_gcte --use_pcpe --branch_mode mixed \
    --gamma_mode fixed --gamma_value 0.20 \
    --pcpe_scale 0.2 --seed 5002 \
    --nepoch 100 --batch_size 1 --accum_steps 4 \
    --lr 1e-4 --amp --eval_every 5 --no_auto_resume \
    --outf trained_models/stage2_pcpe_scale0p2_seed5002 \
    --log_dir $LOG \
    > $LOG/stage2_scale0p2_seed5002.log 2>&1
echo "[DONE] scale=0.2 seed=5002 exit=$? at $(date)" | tee -a $LOG/batch_progress.log

# Experiment 2: scale=0.2 seed=5003
echo "[TRAIN] scale=0.2 seed=5003 at $(date)" | tee -a $LOG/batch_progress.log
python tools/train.py \
    --dataset linemod \
    --dataset_root ./datasets/linemod/Linemod_preprocessed \
    --use_gcte --use_pcpe --branch_mode mixed \
    --gamma_mode fixed --gamma_value 0.20 \
    --pcpe_scale 0.2 --seed 5003 \
    --nepoch 100 --batch_size 1 --accum_steps 4 \
    --lr 1e-4 --amp --eval_every 5 --no_auto_resume \
    --outf trained_models/stage2_pcpe_scale0p2_seed5003 \
    --log_dir $LOG \
    > $LOG/stage2_scale0p2_seed5003.log 2>&1
echo "[DONE] scale=0.2 seed=5003 exit=$? at $(date)" | tee -a $LOG/batch_progress.log

echo "[4070-FINISH] at $(date)" | tee -a $LOG/batch_progress.log
