"""
Standalone per-frame YCB-Video evaluator — mirrors the exact test loop inside
tools/train.py so that checkpoints trained with that script can be evaluated
after the fact, producing per-frame JSONL identical to what train.py's
integrated eval would have written.

Output:
    <out_dir>/epoch_<tag>_test_log.txt       — summary with 4 stats
    <out_dir>/epoch_<tag>_test_detail.jsonl  — one JSON per frame: {obj_id, frame_no, dis}

Usage (on 4070, inside Densefusion+gcte/):
    python eval_ycb_perframe.py \\
        --dataset_root ./datasets/ycb/YCB_Video_Dataset \\
        --model trained_models/ycb_mixed_noPCPE_seed6002/pose_model_epoch_0.pth \\
        --tag noPCPE_seed6002_ep0 \\
        --out_dir ./eval_backfill/ycb \\
        --branch_mode mixed --gamma_mode fixed --gamma_value 0.20
"""

from __future__ import annotations

import _init_paths  # noqa: F401  (adds lib/ and datasets/ to sys.path)
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.autograd import Variable
from torch.cuda.amp import autocast

from datasets.ycb.dataset import PoseDataset as PoseDataset_ycb
from lib.network import PoseNet
from lib.loss import Loss


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True)
    ap.add_argument("--model", required=True, help="PoseNet checkpoint (.pth)")
    ap.add_argument("--tag", required=True, help="short label used in output filenames")
    ap.add_argument("--out_dir", default="./eval_backfill/ycb")
    ap.add_argument("--num_points", type=int, default=500)
    ap.add_argument("--num_objects", type=int, default=21)
    ap.add_argument("--w", type=float, default=0.015)
    ap.add_argument("--amp", action="store_true", default=False,
                    help="WARNING: this arch produces NaN under AMP in eval; default OFF")
    ap.add_argument("--no_amp", action="store_true", default=True)
    # architecture flags (must match how the ckpt was trained)
    ap.add_argument("--use_gcte", action="store_true", default=True)
    ap.add_argument("--use_pcpe", action="store_true")
    ap.add_argument("--pcpe_scale", type=float, default=1.0)
    ap.add_argument("--use_grpe", action="store_true")
    ap.add_argument("--grpe_beta", type=float, default=0.20)
    ap.add_argument("--grpe_mode", default="delta_norm")
    ap.add_argument("--gamma_mode", default="fixed", choices=["learnable", "fixed"])
    ap.add_argument("--gamma_value", type=float, default=0.20)
    ap.add_argument("--branch_mode", default="mixed")
    ap.add_argument("--cross_attn_mode", default="bidir")
    ap.add_argument("--post_fuse_mode", default="gate")
    ap.add_argument("--gcte_dropout", type=float, default=0.2)
    ap.add_argument("--gcte_pcpe_fourier_dim", type=int, default=4)
    ap.add_argument("--gcte_pe_scale", type=float, default=0.15)
    return ap.parse_args()


def setup_logger(name: str, path: Path) -> logging.Logger:
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    for h in list(lg.handlers):
        lg.removeHandler(h)
    fh = logging.FileHandler(path)
    fh.setFormatter(logging.Formatter("%(asctime)s : %(message)s"))
    lg.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(asctime)s : %(message)s"))
    lg.addHandler(sh)
    return lg


def load_state_loose(model, ckpt_path: str) -> None:
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    res = model.load_state_dict(state, strict=False)
    missing = list(getattr(res, "missing_keys", []))
    unexpected = list(getattr(res, "unexpected_keys", []))
    print(f"[LOAD] {os.path.basename(ckpt_path)} strict=False  "
          f"missing={len(missing)}  unexpected={len(unexpected)}")


def main():
    opt = parse_args()
    use_amp = opt.amp and not opt.no_amp
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(opt.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"epoch_{opt.tag}_test_log.txt"
    jsonl_path = out_dir / f"epoch_{opt.tag}_test_detail.jsonl"

    log = setup_logger(f"eval_{opt.tag}", log_path)
    log.info(f"eval start: dataset_root={opt.dataset_root}  model={opt.model}")
    log.info(f"output: {jsonl_path}")

    # --- dataset ---
    test_dataset = PoseDataset_ycb("test", opt.num_points, False, opt.dataset_root, 0.0, False)
    testdataloader = torch.utils.data.DataLoader(
        test_dataset, batch_size=1, shuffle=False, num_workers=4)
    log.info(f"test set length: {len(test_dataset)}")

    # --- model ---
    estimator = PoseNet(
        num_points=opt.num_points,
        num_obj=opt.num_objects,
        use_grpe=opt.use_grpe,
        grpe_beta=opt.grpe_beta,
        grpe_mode=opt.grpe_mode,
        use_gcte=opt.use_gcte,
        use_pcpe=opt.use_pcpe,
        pcpe_scale=opt.pcpe_scale,
        gamma_mode=opt.gamma_mode,
        gamma_value=opt.gamma_value,
        branch_mode=opt.branch_mode,
        cross_attn_mode=opt.cross_attn_mode,
        post_fuse_mode=opt.post_fuse_mode,
        gcte_dropout=opt.gcte_dropout,
        gcte_pcpe_fourier_dim=opt.gcte_pcpe_fourier_dim,
        gcte_pe_scale=opt.gcte_pe_scale,
    ).to(device)
    # Pre-init lazy embed_proj BEFORE load_state_dict; otherwise trained weights are dropped
    import torch.nn as nn
    if hasattr(estimator, "_embed_proj") and estimator._embed_proj is None:
        estimator._embed_proj = nn.Linear(32, 32, bias=False).to(device)
    load_state_loose(estimator, opt.model)
    estimator.eval()

    # match how train.py computes loss/dis
    criterion = Loss(opt.num_points, getattr(test_dataset, "get_sym_list", lambda: [])())

    # --- loop ---
    st = time.time()
    log.info("Testing started")
    all_dis = []
    all_meta = []
    with torch.no_grad(), open(jsonl_path, "w", encoding="utf-8") as fjsonl:
        for i, data in enumerate(testdataloader):
            points, choose, img, target, model_points, idx = data
            points = points.to(device)
            choose = choose.to(device)
            img = img.to(device)
            target = target.to(device)
            model_points = model_points.to(device)
            idx = idx.to(device)

            with autocast(enabled=use_amp):
                pred_r, pred_t, pred_c, emb = estimator(img, points, choose, idx)
                _, dis, new_points, new_target = criterion(
                    pred_r, pred_t, pred_c, target, model_points, idx, points, opt.w, False
                )
            dval = float(dis.item())
            try:
                obj_id = int(test_dataset.list_obj[i])
            except Exception:
                obj_id = -1
            try:
                frame_no = int(test_dataset.list_rank[i])
            except Exception:
                frame_no = -1
            all_dis.append(dval)
            rec = {"obj_id": obj_id, "frame_no": frame_no, "dis": dval}
            fjsonl.write(json.dumps(rec) + "\n")
            all_meta.append(rec)

            if (i + 1) % 200 == 0:
                log.info(f"Test frame {i+1}/{len(test_dataset)}  running mean "
                         f"{np.mean(all_dis):.6f}")

    # --- summary ---
    a = np.asarray(all_dis, float)
    median = float(np.median(a))
    p95 = float(np.quantile(a, 0.95))
    trim95 = float(a[a <= p95].mean())
    mean = float(a.mean())
    log.info(f"[TEST] n={len(a)} mean={mean:.6f} median={median:.6f} "
             f"p95={p95:.6f} trimmed@95={trim95:.6f}")
    log.info(f"elapsed: {time.time()-st:.1f}s")

    summary = {
        "tag": opt.tag, "ckpt": opt.model, "n": len(a),
        "mean": mean, "median": median, "p95": p95, "trim95": trim95,
        "config": {
            "use_pcpe": opt.use_pcpe, "pcpe_scale": opt.pcpe_scale,
            "use_gcte": opt.use_gcte, "branch_mode": opt.branch_mode,
            "gamma_mode": opt.gamma_mode, "gamma_value": opt.gamma_value,
        },
    }
    (out_dir / f"epoch_{opt.tag}_summary.json").write_text(json.dumps(summary, indent=2))
    log.info(f"wrote summary -> {out_dir}/epoch_{opt.tag}_summary.json")


if __name__ == "__main__":
    main()
