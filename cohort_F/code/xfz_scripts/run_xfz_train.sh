#!/bin/bash
export PATH=~/miniconda3/envs/densefusion18/bin:$PATH
export LD_LIBRARY_PATH=~/miniconda3/envs/densefusion18/lib:$LD_LIBRARY_PATH
cd ~/workspace/dfg_pose/Densefusion+gcte

# Fix symlink
ln -sf ~/workspace/dfg_pose/Linemod_preprocessed datasets/linemod/Linemod_preprocessed 2>/dev/null
mkdir -p trained_models experiments/supplement_logs

LOGD=experiments/supplement_logs
echo "[XFZ-START] at $(date)" > $LOGD/batch_progress.log

# Experiment 1: scale=0.1 seed=5002
echo "[TRAIN] scale=0.1 seed=5002 at $(date)" | tee -a $LOGD/batch_progress.log
python tools/train.py \
    --dataset linemod \
    --dataset_root ./datasets/linemod/Linemod_preprocessed \
    --use_gcte --use_pcpe --branch_mode mixed \
    --gamma_mode fixed --gamma_value 0.20 \
    --pcpe_scale 0.1 --seed 5002 \
    --nepoch 100 --batch_size 1 --accum_steps 4 \
    --lr 1e-4 --amp --eval_every 5 --no_auto_resume \
    --outf trained_models/stage2_pcpe_scale0p1_seed5002 \
    --log_dir $LOGD \
    > $LOGD/stage2_scale0p1_seed5002.log 2>&1
echo "[DONE] scale=0.1 seed=5002 exit=$? at $(date)" | tee -a $LOGD/batch_progress.log

# Experiment 2: scale=0.1 seed=5003
echo "[TRAIN] scale=0.1 seed=5003 at $(date)" | tee -a $LOGD/batch_progress.log
python tools/train.py \
    --dataset linemod \
    --dataset_root ./datasets/linemod/Linemod_preprocessed \
    --use_gcte --use_pcpe --branch_mode mixed \
    --gamma_mode fixed --gamma_value 0.20 \
    --pcpe_scale 0.1 --seed 5003 \
    --nepoch 100 --batch_size 1 --accum_steps 4 \
    --lr 1e-4 --amp --eval_every 5 --no_auto_resume \
    --outf trained_models/stage2_pcpe_scale0p1_seed5003 \
    --log_dir $LOGD \
    > $LOGD/stage2_scale0p1_seed5003.log 2>&1
echo "[DONE] scale=0.1 seed=5003 exit=$? at $(date)" | tee -a $LOGD/batch_progress.log

echo "[XFZ-FINISH] at $(date)" | tee -a $LOGD/batch_progress.log
