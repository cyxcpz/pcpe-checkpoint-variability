import _init_paths
import os
import time
import json
import yaml
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as data
from torch.autograd import Variable

from datasets.linemod.dataset import PoseDataset as PoseDataset_linemod
from lib.network import PoseNet, PoseRefineNet
from lib.loss import Loss
from lib.loss_refiner import Loss_refine


def robust_stats(xs):
    a = np.asarray(xs, dtype=np.float64)
    if a.size == 0:
        return dict(mean=float("nan"), median=float("nan"), p95=float("nan"), trimmed95=float("nan"))
    mean = float(np.mean(a))
    med = float(np.median(a))
    p95 = float(np.quantile(a, 0.95))
    trimmed95 = float(np.mean(a[a <= p95])) if np.isfinite(p95) else float("nan")
    return dict(mean=mean, median=med, p95=p95, trimmed95=trimmed95)


def load_state_loose(model, ckpt_path):
    state = torch.load(ckpt_path, map_location="cpu")
    res = model.load_state_dict(state, strict=False)
    missing = list(getattr(res, "missing_keys", []))
    unexpected = list(getattr(res, "unexpected_keys", []))
    print(
        f"[LOAD] {os.path.basename(ckpt_path)} strict=False  "
        f"missing={missing}  unexpected={unexpected}"
    )
    extra = {}
    for k in state.keys():
        if k.endswith("_embed_proj.weight"):
            extra["_embed_proj.weight"] = state[k].clone()
            break
    return extra


def maybe_inject_embed_proj(model, extra_embed_state):
    if not extra_embed_state:
        return
    if getattr(model, "_embed_proj", None) is None:
        return
    w = extra_embed_state.get("_embed_proj.weight", None)
    if w is None:
        return
    mp = model._embed_proj
    if mp.weight.data.shape == w.shape:
        with torch.no_grad():
            mp.weight.copy_(w.to(mp.weight.device, dtype=mp.weight.dtype))
        print(f"[LOAD] injected _embed_proj.weight {tuple(w.shape)}")
    else:
        print(
            f"[WARN] _embed_proj shape mismatch: ckpt {tuple(w.shape)} "
            f"vs model {tuple(mp.weight.data.shape)}; skip."
        )


def main():
    ap = argparse.ArgumentParser("Eval (match training test metric: Avg dis)")
    ap.add_argument("--dataset_root", required=True, type=str)
    ap.add_argument("--model", required=True, type=str, help="PoseNet .pth")
    ap.add_argument("--refine_model", default="", type=str, help="PoseRefineNet .pth (optional)")

    ap.add_argument("--num_objects", type=int, default=13)
    ap.add_argument("--num_points", type=int, default=500)
    ap.add_argument("--iteration", type=int, default=2, help="refine iters when refine_model is provided")
    ap.add_argument("--test_stride", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--split", type=str, default="test", choices=["test", "eval"], help="test=GT mask; eval=segnet mask")
    ap.add_argument("--w", type=float, default=0.015, help="same as train opt.w")

    ap.add_argument('--use_gcte', action='store_true')
    ap.add_argument('--use_pcpe', action='store_true')
    ap.add_argument('--pcpe_scale', type=float, default=1.0)
    ap.add_argument('--use_grpe', action='store_true')
    ap.add_argument('--grpe_beta', type=float, default=0.20)
    ap.add_argument('--grpe_mode', type=str, default='delta_norm', choices=['delta', 'delta_norm'])
    ap.add_argument('--gamma_mode', type=str, default='learnable', choices=['learnable', 'fixed'])
    ap.add_argument('--gamma_value', type=float, default=0.20)
    ap.add_argument('--branch_mode', type=str, default='mixed', choices=['mixed', 'base_only', 'gcte_only'])
    ap.add_argument('--cross_attn_mode', type=str, default='bidir',
                    choices=['bidir', 'rgb_from_geo', 'geo_from_rgb', 'none'])
    ap.add_argument('--post_fuse_mode', type=str, default='gate', choices=['gate', 'avg', 'rgb', 'geo'])
    ap.add_argument('--gcte_dropout', type=float, default=0.2)
    ap.add_argument('--gcte_pcpe_fourier_dim', type=int, default=4)
    ap.add_argument('--gcte_pe_scale', type=float, default=0.15)

    ap.add_argument("--out_dir", type=str, default="experiments/eval_result/linemod")
    args = ap.parse_args()

    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    test_dataset = PoseDataset_linemod(
        args.split, args.num_points, False, args.dataset_root, 0.0, False, test_stride=args.test_stride
    )
    test_loader = data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    sym_list = test_dataset.get_sym_list()
    num_points_mesh = test_dataset.get_num_points_mesh()
    print(f"[INFO] test={len(test_dataset)}  mesh_pts={num_points_mesh}  sym_idx={sym_list}")

    criterion = Loss(num_points_mesh, sym_list)
    criterion_refine = Loss_refine(num_points_mesh, sym_list)

    estimator = PoseNet(
        num_points=args.num_points,
        num_obj=args.num_objects,
        use_grpe=args.use_grpe,
        grpe_beta=args.grpe_beta,
        grpe_mode=args.grpe_mode,
        use_gcte=args.use_gcte,
        use_pcpe=args.use_pcpe,
        pcpe_scale=args.pcpe_scale,
        gamma_mode=args.gamma_mode,
        gamma_value=args.gamma_value,
        branch_mode=args.branch_mode,
        cross_attn_mode=args.cross_attn_mode,
        post_fuse_mode=args.post_fuse_mode,
        gcte_dropout=args.gcte_dropout,
        gcte_pcpe_fourier_dim=args.gcte_pcpe_fourier_dim,
        gcte_pe_scale=args.gcte_pe_scale,
    ).to(device).eval()
    extra_embed_state = load_state_loose(estimator, args.model)

    use_refine = bool(args.refine_model)
    iteration = max(0, int(args.iteration if use_refine else 0))
    if use_refine:
        refiner = PoseRefineNet(num_points=args.num_points, num_obj=args.num_objects).to(device).eval()
        _ = load_state_loose(refiner, args.refine_model)
    else:
        refiner = None

    os.makedirs(args.out_dir, exist_ok=True)
    jsonl_path = os.path.join(args.out_dir, "eval_detail_match_train.jsonl")
    summary_path = os.path.join(args.out_dir, "eval_summary_match_train.json")

    objlist = [1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15]
    cfg_dir = Path("datasets/linemod/dataset_config")
    models_info_yml = cfg_dir / "models_info.yml"
    with open(models_info_yml, "r") as f:
        models_info = yaml.safe_load(f)
    thr_01d = {obj: models_info[obj]["diameter"] / 1000.0 * 0.1 for obj in objlist}

    per_obj_cnt = {obj: 0 for obj in objlist}
    per_obj_ok = {obj: 0 for obj in objlist}
    total_ok = 0

    all_dis = []
    st = time.time()
    with torch.no_grad():
        injected = False
        for k, batch in enumerate(test_loader, 0):
            points, choose, img, target, model_points, idx = batch
            points = Variable(points).to(device)
            choose = Variable(choose).to(device)
            img = Variable(img).to(device)
            target = Variable(target).to(device)
            model_points = Variable(model_points).to(device)
            idx = Variable(idx).to(device)

            pred_r, pred_t, pred_c, emb = estimator(img, points, choose, idx)
            if not injected:
                maybe_inject_embed_proj(estimator, extra_embed_state)
                injected = True

            _, dis, new_points, new_target = criterion(
                pred_r, pred_t, pred_c, target, model_points, idx, points, 0.015, False
            )

            if use_refine and iteration > 0:
                for _ in range(iteration):
                    pred_r, pred_t = refiner(new_points, emb, idx)
                    refine_loss, dis, new_points, new_target = criterion_refine(
                        pred_r, pred_t, new_target, model_points, idx, new_points
                    )

            dval = float(dis.item())
            all_dis.append(dval)

            obj_id = int(test_dataset.list_obj[k]) if hasattr(test_dataset, "list_obj") else -1
            if obj_id in thr_01d:
                per_obj_cnt[obj_id] += 1
                if dval < thr_01d[obj_id]:
                    per_obj_ok[obj_id] += 1
                    total_ok += 1

            if (k + 1) % 200 == 0:
                print(f"  processed {k + 1} / {len(test_dataset)} frames ...")

    g = robust_stats(all_dis)
    avg_dis = float(np.mean(all_dis)) if all_dis else float("nan")
    print("\n[METRIC | match-train] Avg dis: {:.6f}".format(avg_dis))
    print(
        "[STATS] mean={:.6f} median={:.6f} p95={:.6f} trimmed@95={:.6f}".format(
            g["mean"], g["median"], g["p95"], g["trimmed95"]
        )
    )

    total_n = sum(per_obj_cnt.values())
    overall = (total_ok / total_n * 100.0) if total_n > 0 else float("nan")
    print(f"[SUCCESS|0.1d] overall = {overall:.2f}% ({total_ok}/{total_n})")
    for obj in objlist:
        n = per_obj_cnt[obj]
        ok = per_obj_ok[obj]
        if n > 0:
            print(f"  - obj {obj:02d}: {ok/n*100:.2f}% ({ok}/{n})  thr={thr_01d[obj]:.4f} m")

    print("[INFO] elapsed: {:.1f}s".format(time.time() - st))

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for i, d in enumerate(all_dis):
            f.write(json.dumps({"idx": i, "dis": d}, ensure_ascii=False) + "\n")

    per_object_summary = {
        str(obj): {
            "n": per_obj_cnt[obj],
            "ok": per_obj_ok[obj],
            "thr_0.1d_m": thr_01d[obj],
            "success_0.1d": (per_obj_ok[obj] / per_obj_cnt[obj]) if per_obj_cnt[obj] > 0 else None,
        }
        for obj in objlist
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "avg_dis": avg_dis,
                "stats": g,
                "n_frames": len(all_dis),
                "model": args.model,
                "refine_model": args.refine_model,
                "iteration": iteration,
                "dataset_root": args.dataset_root,
                "split": args.split,
                "test_stride": args.test_stride,
                "success_overall_0.1d": overall / 100.0 if total_n > 0 else None,
                "per_object_success_0.1d": per_object_summary,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\n[DONE] per-frame dis -> {jsonl_path}")
    print(f"[DONE] summary       -> {summary_path}")


if __name__ == "__main__":
    main()