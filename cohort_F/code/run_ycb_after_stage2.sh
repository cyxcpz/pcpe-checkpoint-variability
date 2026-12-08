#!/bin/bash
# YCB-Video 实验：PCPE on/off 对照
# 在 Stage2 多seed 完成后自动衔接
source ~/anaconda3/etc/profile.d/conda.sh
conda activate densefusion18
cd ~/workspace/giao/Densefusion+gcte

LOG_DIR=experiments/supplement_logs
echo "[YCB-START] YCB-Video experiments at $(date)" | tee -a $LOG_DIR/batch_progress.log

# --- YCB 实验1: PCPE ON (mixed, gamma=0.2, pcpe_scale=0.2, seed=6001) ---
outdir1=trained_models/ycb_mixed_pcpe_seed6001
logfile1=$LOG_DIR/ycb_pcpe_on_seed6001.log
if [ ! -f "$outdir1/ckpt_best.pth" ]; then
    echo "[YCB-TRAIN] PCPE-ON seed=6001 start=$(date)" | tee -a $LOG_DIR/batch_progress.log
    python tools/train.py         --dataset ycb         --dataset_root ./datasets/ycb/YCB_Video_Dataset         --use_gcte --use_pcpe         --branch_mode mixed         --gamma_mode fixed --gamma_value 0.20         --pcpe_scale 0.2         --seed 6001         --nepoch 30         --batch_size 1         --accum_steps 4         --lr 1e-4         --amp         --eval_every 3         --no_auto_resume         --outf $outdir1         --log_dir $LOG_DIR         > $logfile1 2>&1
    echo "[YCB-DONE] PCPE-ON seed=6001 exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log
else
    echo "[YCB-SKIP] $outdir1 already done" | tee -a $LOG_DIR/batch_progress.log
fi

# --- YCB 实验2: PCPE OFF (mixed, gamma=0.2, no pcpe, seed=6001) ---
outdir2=trained_models/ycb_mixed_noPCPE_seed6001
logfile2=$LOG_DIR/ycb_pcpe_off_seed6001.log
if [ ! -f "$outdir2/ckpt_best.pth" ]; then
    echo "[YCB-TRAIN] PCPE-OFF seed=6001 start=$(date)" | tee -a $LOG_DIR/batch_progress.log
    python tools/train.py         --dataset ycb         --dataset_root ./datasets/ycb/YCB_Video_Dataset         --use_gcte         --branch_mode mixed         --gamma_mode fixed --gamma_value 0.20         --seed 6001         --nepoch 30         --batch_size 1         --accum_steps 4         --lr 1e-4         --amp         --eval_every 3         --no_auto_resume         --outf $outdir2         --log_dir $LOG_DIR         > $logfile2 2>&1
    echo "[YCB-DONE] PCPE-OFF seed=6001 exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log
else
    echo "[YCB-SKIP] $outdir2 already done" | tee -a $LOG_DIR/batch_progress.log
fi

# --- YCB 实验3: PCPE ON seed=6002 (第2个seed) ---
outdir3=trained_models/ycb_mixed_pcpe_seed6002
logfile3=$LOG_DIR/ycb_pcpe_on_seed6002.log
if [ ! -f "$outdir3/ckpt_best.pth" ]; then
    echo "[YCB-TRAIN] PCPE-ON seed=6002 start=$(date)" | tee -a $LOG_DIR/batch_progress.log
    python tools/train.py         --dataset ycb         --dataset_root ./datasets/ycb/YCB_Video_Dataset         --use_gcte --use_pcpe         --branch_mode mixed         --gamma_mode fixed --gamma_value 0.20         --pcpe_scale 0.2         --seed 6002         --nepoch 30         --batch_size 1         --accum_steps 4         --lr 1e-4         --amp         --eval_every 3         --no_auto_resume         --outf $outdir3         --log_dir $LOG_DIR         > $logfile3 2>&1
    echo "[YCB-DONE] PCPE-ON seed=6002 exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log
else
    echo "[YCB-SKIP] $outdir3 already done" | tee -a $LOG_DIR/batch_progress.log
fi

# --- YCB 实验4: PCPE OFF seed=6002 ---
outdir4=trained_models/ycb_mixed_noPCPE_seed6002
logfile4=$LOG_DIR/ycb_pcpe_off_seed6002.log
if [ ! -f "$outdir4/ckpt_best.pth" ]; then
    echo "[YCB-TRAIN] PCPE-OFF seed=6002 start=$(date)" | tee -a $LOG_DIR/batch_progress.log
    python tools/train.py         --dataset ycb         --dataset_root ./datasets/ycb/YCB_Video_Dataset         --use_gcte         --branch_mode mixed         --gamma_mode fixed --gamma_value 0.20         --seed 6002         --nepoch 30         --batch_size 1         --accum_steps 4         --lr 1e-4         --amp         --eval_every 3         --no_auto_resume         --outf $outdir4         --log_dir $LOG_DIR         > $logfile4 2>&1
    echo "[YCB-DONE] PCPE-OFF seed=6002 exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log
else
    echo "[YCB-SKIP] $outdir4 already done" | tee -a $LOG_DIR/batch_progress.log
fi

echo "[YCB-FINISH] All YCB experiments done at $(date)" | tee -a $LOG_DIR/batch_progress.log

# --- P1 eval experiments ---
bash run_eval_after_ycb.sh
