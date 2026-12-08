#!/bin/bash
# xfz 自动配置+训练脚本
LOG=~/workspace/dfg_pose/setup.log
echo "[XFZ-SETUP] Start at $(date)" > $LOG

source ~/miniconda3/etc/profile.d/conda.sh

# 检查/创建环境
conda activate densefusion18 2>/dev/null || {
    echo "[XFZ] Creating conda env..." | tee -a $LOG
    conda create -n densefusion18 python=3.8 -y >> $LOG 2>&1
    conda activate densefusion18
}

# 安装PyTorch (1080 Ti sm_61, cu102 OK)
python -c 'import torch; torch.randn(2,3).cuda()' 2>/dev/null
if [ $? -ne 0 ]; then
    echo "[XFZ] Installing PyTorch 1.8.1+cu102..." | tee -a $LOG
    pip install torch==1.8.1+cu102 torchvision==0.9.1+cu102 -f https://download.pytorch.org/whl/torch_stable.html >> $LOG 2>&1
    pip install opencv-python scipy numpy pillow pyyaml >> $LOG 2>&1
fi

# Verify
python -c 'import torch; t=torch.randn(2,3).cuda(); print(f"torch={torch.__version__}, gpu={torch.cuda.get_device_name(0)}")' 2>&1 | tee -a $LOG
VERIFY=$?
if [ $VERIFY -ne 0 ]; then
    echo "[XFZ] FAILED" | tee -a $LOG
    exit 1
fi

# Setup data symlink
cd ~/workspace/dfg_pose/Densefusion+gcte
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
