#!/usr/bin/env bash
# Stage 2 multi-seed eval — 3 seeds × 3 alpha values × no-refine single-pass.
# Run from ~/workspace/dfg_pose/Densefusion+gcte
set -u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate densefusion18

PROJECT_DIR="$HOME/workspace/dfg_pose/Densefusion+gcte"
cd "$PROJECT_DIR"
DATASET="datasets/linemod/Linemod_preprocessed"
OUT_ROOT="eval_backfill/linemod_alpha_sweep_v2"
mkdir -p "$OUT_ROOT"

declare -A CKPT
CKPT["0.1_5001"]="trained_models_xfz/stage2_pcpe_scale0p1_seed5001/pose_model_best.pth"
CKPT["0.1_5002"]="trained_models/stage2_pcpe_scale0p1_seed5002/pose_model_best.pth"
CKPT["0.1_5003"]="trained_models/stage2_pcpe_scale0p1_seed5003/pose_model_best.pth"
CKPT["0.2_5001"]="trained_models_xfz/stage2_pcpe_scale0p2_seed5001/pose_model_best.pth"
CKPT["0.2_5002"]="trained_models/stage2_pcpe_scale0p2_seed5002/pose_model_best.pth"
CKPT["0.2_5003"]="trained_models/stage2_pcpe_scale0p2_seed5003/pose_model_best.pth"
CKPT["0.5_5001"]="trained_models_xfz/stage2_pcpe_scale0p5_seed5001/pose_model_best.pth"
CKPT["0.5_5002"]="trained_models_xfz/stage2_pcpe_scale0p5_seed5002/pose_model_best.pth"
CKPT["0.5_5003"]="trained_models/stage2_pcpe_scale0p5_seed5003_v2_4070/pose_model_best.pth"

START_TS=$(date +%s)
for key in "0.1_5001" "0.1_5002" "0.1_5003" "0.2_5001" "0.2_5002" "0.2_5003" "0.5_5001" "0.5_5002" "0.5_5003"; do
  alpha="${key%_*}"
  seed="${key#*_}"
  ckpt="${CKPT[$key]}"
  tag="alpha${alpha}_seed${seed}"
  out_dir="$OUT_ROOT/$tag"
  log="$OUT_ROOT/${tag}.log"
  if [[ ! -f "$ckpt" ]]; then
    echo "[SKIP] $tag — ckpt not found: $ckpt" | tee -a "$log"
    continue
  fi
  if [[ -f "$out_dir/eval_summary_match_train.json" ]]; then
    echo "[SKIP] $tag — already done" | tee -a "$log"
    continue
  fi
  mkdir -p "$out_dir"
  echo "==================================================================" | tee -a "$log"
  echo "[RUN] $tag  alpha=$alpha  seed=$seed  ckpt=$ckpt  ($(date))" | tee -a "$log"
  echo "==================================================================" | tee -a "$log"
  python tools/eval_linemod.py \
    --dataset_root "$DATASET" \
    --model "$ckpt" \
    --use_pcpe --pcpe_scale "$alpha" \
    --use_gcte --branch_mode mixed \
    --gamma_mode learnable --gamma_value 0.20 \
    --out_dir "$out_dir" 2>&1 | tee -a "$log"
  if [[ -f "$out_dir/eval_summary_match_train.json" ]]; then
    echo "[OK] $tag" | tee -a "$log"
  else
    echo "[FAIL] $tag" | tee -a "$log"
  fi
done
echo "[DONE] all-9 elapsed: $(( $(date +%s) - START_TS ))s"
