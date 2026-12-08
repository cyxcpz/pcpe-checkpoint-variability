# PROTOCOL_LMO — PCPE ON/OFF evaluation on Occlusion-LineMOD (LM-O, BOP19 test)

Written 2026-11-23 before any full evaluation (only a 50-instance smoke test of C3_on_s1/clean had been run).
sha256 of this file is recorded in `PROTOCOL_LMO.sha256`.

## Purpose
Test whether PCPE-ON's excess degradation under synthetic Gaussian depth noise, and the large
seed-to-seed spread, observed on LineMOD also appear on the occluded LM-O benchmark.
Evaluation only, no retraining; all models were trained on LineMOD only
(project `pcpe_sensors_autonomous_20261025`, batch C3).

## Data
- BOP `lmo_test_bop19.zip`, `lmo_base.zip`, `lmo_models.zip` from hf-mirror.com (`bop-benchmark/lmo`); sha256 in `data/SHA256SUMS`.
- Instances: `test_targets_bop19.json` (1445 targets, 200 images, scene 2) restricted to visib_fract >= 0.1
  (BOP convention) -> 1432 instances (8 objects: 1,5,6,8,9,10,11,12). All 1432 have non-empty mask∩depth in the crop.
  Should any be un-evaluable, it counts as a failure (`success_pct_all_targets`).
- Frame check (`results/frame_check.json`): DenseFusion `Linemod_preprocessed/models/obj_XX.ply` and BOP lmo models are
  vertex-identical (max |Δ| < 4e-6 mm, same vertex count; units mm, DenseFusion divides by 1000), and BOP scene_gt
  poses equal Linemod_preprocessed `data/02/gt.yml` poses for all 1517 shared annotations (ADD between them = 0).
  BOP GT is therefore used directly; no transform.

## Preprocessing (adapter `scripts/lmo_dataset.py`)
Line-by-line port of the DenseFusion LineMOD **test** branch of `code/datasets/linemod/dataset.py`
(seeding by index with PCPE_EVAL_SEED + 1000003·index; same RNG call order; 500-pixel choose with
wrap-padding; separate RandomState for noise; one draw per unique pixel; 500 model points; get_bbox
border rules; mask = label==255 AND depth!=0). Bit-exact equivalence with the original PoseDataset was
verified on 43 LineMOD test frames under clean and σ=35.86 noise (`results/equivalence_test.json`).
LM-O-specific inputs: GT visible mask `mask_visib`; crop bbox = BOP `bbox_obj` with the LineMOD `obj_bb`
convention (w+1, h+1) because the original test branch crops with the GT object box `obj_bb`, not a mask box
(matches gt.yml obj_bb exactly for 1414/1517 annotations, within ±2 px for 100, 3 gt.yml boxes corrupt);
K and depth_scale from scene_camera.json (depth·depth_scale = mm; depth_scale = 1.0); network object index
= position in [1,2,4,5,6,8,9,10,11,12,13,14,15].

## Models and conditions
- Models: C3_on_s1..5 (model(1)), C3_off_s1..5 (model(0)); `runs/*/best.pth`.
- Conditions (PCPE_NOISE=gauss, PCPE_SIGMA in mm): clean; 16; 22.2778125; 35.86133333333333; 68.96144876325089.
- Inference seed PCPE_EVAL_SEED=901 only (repeat variance on LineMOD was 0.08–0.33 pp).
- 10 × 5 = 50 evaluations, evaluator `scripts/evaluate_lmo.py` (mirrors `scripts/evaluate.py`, reuses core.geometry/metrics).

## Metric
ADD(-S) < 0.1·diameter (LineMOD models_info diameter) success rate, instance-weighted over the 1432 instances;
ADD-S for eggbox(10) and glue(11), ADD otherwise. Also mean/median error (mm) and per-object success.

## Analysis
- **Primary test (single):** ON − OFF difference in ΔS = S(σ=35.86) − S(clean), seed-level
  (n = 5 vs 5), two-sided Welch t-test; report difference, Welch 95% CI and p.
- Everything else descriptive with 95% Welch CIs: per-variant means of S per condition; ON − OFF in S per
  condition; ON − OFF in ΔS for σ = 16, 22.28, 68.96; seed SD/range per variant; per-object success.
- Descriptive sensitivity: excluding the 29 LM-O images that are in LineMOD seq-02 `train.txt` (those images
  were seen in training as benchvise frames, with benchvise labels only).
- Results are reported regardless of direction or significance.
