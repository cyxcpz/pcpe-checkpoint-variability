#!/bin/bash
# P1 补充实验：深度噪声消融 + 逐类别误差分析
# 在 YCB 实验完成后自动衔接
source ~/anaconda3/etc/profile.d/conda.sh
conda activate densefusion18
cd ~/workspace/giao/Densefusion+gcte
LOG_DIR=experiments/supplement_logs
echo "[EVAL-START] Noise ablation + per-object analysis at $(date)" | tee -a $LOG_DIR/batch_progress.log

# --- 1. 深度噪声鲁棒性消融 ---
EVAL_NOISE=tools/eval_linemod_noise_sweep.py
if [ -f "$EVAL_NOISE" ]; then
    # PCPE-ON best models (3 seeds)
    for seed in 1001 1002 1003; do
        model="trained_models/stage1_mixed_gamma02_pcpe_seed${seed}/ckpt_best.pth"
        log="$LOG_DIR/noise_sweep_pcpe_on_seed${seed}.log"
        if [ -f "$model" ]; then
            echo "[NOISE] PCPE-ON seed=$seed at $(date)" | tee -a $LOG_DIR/batch_progress.log
            python $EVAL_NOISE --model "$model" --use_gcte --use_pcpe > "$log" 2>&1
            echo "[NOISE-DONE] PCPE-ON seed=$seed exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log
        fi
    done

    # PCPE-OFF best models (3 seeds)
    for seed in 2001 2002 2003; do
        model="trained_models/stage1_mixed_gamma02_noPCPE_seed${seed}/ckpt_best.pth"
        log="$LOG_DIR/noise_sweep_pcpe_off_seed${seed}.log"
        if [ -f "$model" ]; then
            echo "[NOISE] PCPE-OFF seed=$seed at $(date)" | tee -a $LOG_DIR/batch_progress.log
            python $EVAL_NOISE --model "$model" --use_gcte > "$log" 2>&1
            echo "[NOISE-DONE] PCPE-OFF seed=$seed exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log
        fi
    done

    # LitePose baseline (3 seeds)
    for seed in 3001 3002 3003; do
        model="trained_models/stage1_litepose_seed${seed}/ckpt_best.pth"
        log="$LOG_DIR/noise_sweep_litepose_seed${seed}.log"
        if [ -f "$model" ]; then
            echo "[NOISE] LitePose seed=$seed at $(date)" | tee -a $LOG_DIR/batch_progress.log
            python $EVAL_NOISE --model "$model" > "$log" 2>&1
            echo "[NOISE-DONE] LitePose seed=$seed exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log
        fi
    done
else
    echo "[SKIP] eval_linemod_noise_sweep.py not found" | tee -a $LOG_DIR/batch_progress.log
fi

# --- 2. 逐类别误差分析 (从所有 jsonl 提取) ---
echo "[ANALYSIS] Per-object error analysis at $(date)" | tee -a $LOG_DIR/batch_progress.log
python -c "
import json, glob, os, csv

log_dir = 'experiments/logs/linemod'
out_dir = '$LOG_DIR'
jsonls = sorted(glob.glob(os.path.join(log_dir, 'epoch_*_test_detail.jsonl')))

# Also check trained_models for eval results
for d in sorted(glob.glob('trained_models/stage*/'))  :
    extra = sorted(glob.glob(os.path.join(d, '*_test_detail.jsonl')))
    jsonls.extend(extra)

if not jsonls:
    print('No jsonl files found')
else:
    print(f'Found {len(jsonls)} jsonl files')
    # Analyze the latest one
    latest = jsonls[-1]
    print(f'Analyzing: {latest}')
    obj_results = {}
    with open(latest) as f:
        for line in f:
            try:
                d = json.loads(line)
                obj = str(d.get('object', d.get('obj_id', 'unknown')))
                dist = d.get('add_s', d.get('distance', d.get('dis', 0)))
                if obj not in obj_results:
                    obj_results[obj] = []
                obj_results[obj].append(float(dist))
            except:
                continue

    # Write CSV
    csv_path = os.path.join(out_dir, 'per_object_analysis.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Object', 'Count', 'Mean', 'Median', 'P95', 'Std'])
        for obj in sorted(obj_results.keys()):
            dists = sorted(obj_results[obj])
            n = len(dists)
            mean = sum(dists) / n
            median = dists[n // 2]
            p95 = dists[int(n * 0.95)]
            std = (sum((x - mean) ** 2 for x in dists) / n) ** 0.5
            w.writerow([obj, n, f'{mean:.6f}', f'{median:.6f}', f'{p95:.6f}', f'{std:.6f}'])
            print(f'  {obj:>10s}  n={n:>5d}  mean={mean:.6f}  median={median:.6f}  p95={p95:.6f}  std={std:.6f}')
    print(f'Saved to {csv_path}')
" > $LOG_DIR/per_object_analysis.log 2>&1
echo "[ANALYSIS-DONE] exit=$? at $(date)" | tee -a $LOG_DIR/batch_progress.log

echo "[ALL-FINISH] All experiments + eval complete at $(date)" | tee -a $LOG_DIR/batch_progress.log

# --- P2 bonus experiments ---
bash run_p2_bonus.sh
