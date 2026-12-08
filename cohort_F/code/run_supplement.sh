#!/bin/bash
# ============================================================
# dfg 硕士论文补充实验自动化脚本
# 基于 thesis_plan_2026-04-13 设计
# ============================================================
set -e

PROJECT_DIR="$HOME/workspace/giao/Densefusion+gcte"
LINEMOD_DATA="$HOME/workspace/10.15/1DenseFusion/datasets/linemod/Linemod_preprocessed"
YCB_USB="/media/dfg/Y560_1TB/YCB_Video_DenseFusion_preprocessed/YCB_Video_Dataset"
YCB_LINK="$PROJECT_DIR/datasets/ycb/YCB_Video_Dataset"
LOG_DIR="$PROJECT_DIR/experiments/supplement_logs"
TRAIN="$PROJECT_DIR/tools/train.py"

mkdir -p "$LOG_DIR"

echo "========================================"
echo " 补充实验启动 $(date)"
echo "========================================"

# --- 0. 检查 LINEMOD 数据集符号链接 ---
LINEMOD_LINK="$PROJECT_DIR/datasets/linemod/Linemod_preprocessed"
if [ ! -d "$LINEMOD_LINK" ]; then
    echo "[SETUP] 创建 LINEMOD 数据集符号链接..."
    ln -sf "$LINEMOD_DATA" "$LINEMOD_LINK"
fi

# --- 1. YCB 数据集符号链接 ---
if [ ! -d "$YCB_LINK" ]; then
    echo "[SETUP] 创建 YCB-Video 数据集符号链接..."
    ln -sf "$YCB_USB" "$YCB_LINK"
fi

echo "[CHECK] LINEMOD: $(ls $LINEMOD_LINK 2>/dev/null | wc -l) items"
echo "[CHECK] YCB: $(ls $YCB_LINK 2>/dev/null | wc -l) items"
echo "[CHECK] GPU: $(nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader)"

# --- 2. P0-实验1: Stage2 多seed (PCPE scale=0.5/0.2/0.1 各补 seed5002, seed5003) ---
cd "$PROJECT_DIR"

run_stage2() {
    local scale=$1
    local seed=$2
    local scale_tag=$(echo $scale | tr '.' 'p')
    local outdir="trained_models/stage2_pcpe_scale${scale_tag}_seed${seed}"
    local logfile="$LOG_DIR/stage2_scale${scale_tag}_seed${seed}.log"
    
    if [ -d "$outdir" ] && [ -f "$outdir/ckpt_best.pth" ]; then
        echo "[SKIP] $outdir already has ckpt_best.pth"
        return 0
    fi
    
    echo "[TRAIN] Stage2 scale=$scale seed=$seed → $outdir"
    mkdir -p "$outdir"
    
    python3 "$TRAIN" \
        --dataset linemod \
        --dataset_root "./datasets/linemod/Linemod_preprocessed" \
        --use_gcte --use_pcpe \
        --gamma_mode fixed --gamma_value 0.20 \
        --pcpe_scale $scale \
        --seed $seed \
        --nepoch 100 \
        --batch_size 4 \
        --lr 1e-4 \
        2>&1 | tee "$logfile"
    
    echo "[DONE] Stage2 scale=$scale seed=$seed finished at $(date)"
}

# Stage2 补充: 每个 scale 补 seed5002, seed5003
for scale in 0.5 0.2 0.1; do
    for seed in 5002 5003; do
        run_stage2 $scale $seed
    done
done

echo "========================================"
echo " Stage2 多seed实验全部完成 $(date)"
echo "========================================"

# --- 3. P0-实验2: 逐类别误差分析 (从已有jsonl提取) ---
echo "[ANALYSIS] 生成逐类别误差分析..."
python3 -c "
import json, glob, os
log_dir = '$PROJECT_DIR/experiments/logs/linemod'
jsonls = sorted(glob.glob(os.path.join(log_dir, 'epoch_*_test_detail.jsonl')))
if jsonls:
    latest = jsonls[-1]
    print(f'Analyzing: {latest}')
    obj_results = {}
    with open(latest) as f:
        for line in f:
            d = json.loads(line)
            obj = d.get('object', d.get('obj_id', 'unknown'))
            dist = d.get('add_s', d.get('distance', 0))
            if obj not in obj_results:
                obj_results[obj] = []
            obj_results[obj].append(dist)
    
    print(f'{'Object':>10s} {'Count':>6s} {'Mean':>10s} {'Median':>10s} {'P95':>10s} {'Acc@0.1d':>10s}')
    for obj in sorted(obj_results.keys()):
        dists = sorted(obj_results[obj])
        n = len(dists)
        mean = sum(dists)/n
        median = dists[n//2]
        p95 = dists[int(n*0.95)]
        # TODO: need diameter info for acc@0.1d
        print(f'{obj:>10s} {n:>6d} {mean:>10.6f} {median:>10.6f} {p95:>10.6f}')
else:
    print('No jsonl files found')
" 2>&1 | tee "$LOG_DIR/per_object_analysis.log"

# --- 4. P1-实验3: 深度噪声鲁棒性消融 ---
echo "[NOISE] 启动深度噪声消融实验..."
if [ -f "$PROJECT_DIR/tools/eval_linemod_noise_sweep.py" ]; then
    # 对 Stage1 best model (PCPE on, seed1001) 做噪声扫描
    BEST_PCPE="trained_models/stage1_mixed_gamma02_pcpe_seed1001/ckpt_best.pth"
    BEST_NOPCPE="trained_models/stage1_mixed_gamma02_noPCPE_seed2001/ckpt_best.pth"
    
    if [ -f "$BEST_PCPE" ]; then
        echo "[NOISE] PCPE-ON noise sweep..."
        python3 "$PROJECT_DIR/tools/eval_linemod_noise_sweep.py" \
            --model "$BEST_PCPE" \
            --use_gcte --use_pcpe \
            2>&1 | tee "$LOG_DIR/noise_sweep_pcpe_on.log" || echo "[WARN] noise sweep pcpe-on failed"
    fi
    
    if [ -f "$BEST_NOPCPE" ]; then
        echo "[NOISE] PCPE-OFF noise sweep..."
        python3 "$PROJECT_DIR/tools/eval_linemod_noise_sweep.py" \
            --model "$BEST_NOPCPE" \
            --use_gcte \
            2>&1 | tee "$LOG_DIR/noise_sweep_pcpe_off.log" || echo "[WARN] noise sweep pcpe-off failed"
    fi
else
    echo "[SKIP] eval_linemod_noise_sweep.py not found"
fi

echo "========================================"
echo " 全部补充实验完成 $(date)"
echo "========================================"
