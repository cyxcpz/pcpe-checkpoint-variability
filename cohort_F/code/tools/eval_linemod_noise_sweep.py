# --------------------------------------------------------
# DenseFusion LineMOD Noise Sweep Evaluation
# - 对照 tools/eval_linemod.py 的口径：dis 由 Loss/Loss_refine 返回
# - 评测 baseline vs ours，在不同 depth 噪声强度下输出曲线
# - 关键修复：baseline/ours 可能来自不同 repo，PoseNet 输入通道不同
#   -> baseline 用 baseline_repo/lib/network.py 构建网络
#   -> ours     用当前 repo/lib/network.py 构建网络
# --------------------------------------------------------

import argparse, json, os, time, inspect
from pathlib import Path
import importlib.util

import yaml
import numpy as np
import torch
import torch.utils.data as data
from torch.autograd import Variable

from datasets.linemod.dataset import PoseDataset as PoseDataset_linemod
from lib.loss import Loss
from lib.loss_refiner import Loss_refine


# -------------------- dynamic import helpers --------------------

def load_module_from_file(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)  # type: ignore
    return module


def infer_repo_root_from_ckpt(ckpt_path: str):
    """
    例如:
      /xxx/Densefusion/trained_models/linemod/pose_model_current.pth
      -> repo_root=/xxx/Densefusion
    """
    p = Path(ckpt_path).resolve()
    # trained_models/linemod/xxx.pth -> parents[2] = <repo_root>
    return str(p.parents[2])


def get_network_module(repo_root: str = ""):
    """
    repo_root="": 当前工程的 lib/network.py
    repo_root="...": 指定 repo 的 lib/network.py
    """
    if repo_root:
        net_py = Path(repo_root) / "lib" / "network.py"
        if not net_py.exists():
            raise FileNotFoundError(f"[repo_root] network.py not found: {net_py}")
        return load_module_from_file(f"net_{Path(repo_root).name}", str(net_py))
    else:
        # 当前工程
        import lib.network as cur_net
        return cur_net


def build_posenet(num_points: int, num_obj: int, repo_root: str = ""):
    m = get_network_module(repo_root)
    PoseNetCls = getattr(m, "PoseNet")
    return PoseNetCls(num_points=num_points, num_obj=num_obj)


def build_refinenet(num_points: int, num_obj: int, repo_root: str = ""):
    m = get_network_module(repo_root)
    RefineCls = getattr(m, "PoseRefineNet")
    return RefineCls(num_points=num_points, num_obj=num_obj)


# -------------------- from your eval_linemod.py --------------------

def robust_stats(a):
    a = np.asarray(a, float)
    if a.size == 0:
        return dict(mean=np.nan, median=np.nan, p95=np.nan, trimmed95=np.nan)
    p95 = np.quantile(a, 0.95)
    return dict(
        mean=float(a.mean()),
        median=float(np.median(a)),
        p95=float(p95),
        trimmed95=float(a[a <= p95].mean()),
    )


def _extract_state_dict(ckpt):
    """
    兼容：
      1) 直接 state_dict
      2) {"state_dict": ...}
      3) {"model": ...} 等常见包裹
    """
    if isinstance(ckpt, dict):
        for k in ["state_dict", "model", "net", "weights"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
    return ckpt


def _strip_module_prefix(state_dict):
    # 兼容 DataParallel: "module.xxx"
    if not isinstance(state_dict, dict):
        return state_dict
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k[len("module."):]: v for k, v in state_dict.items()}


def load_state_loose(model, ckpt_path):
    """
    strict=False 加载；若包含 _embed_proj.weight，先记下来以便前向后注入。
    注意：strict=False 仍然会在 shape mismatch 时抛错，
         所以 baseline/ours 必须用各自正确的网络结构来构建。
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = _extract_state_dict(ckpt)
    state = _strip_module_prefix(state)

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
    """在 _embed_proj 已由第一次前向创建后，把权重注入（若形状匹配）。"""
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


def load_models_info_thresholds():
    objlist = [1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15]
    cfg_dir = Path("datasets/linemod/dataset_config")
    models_info_yml = cfg_dir / "models_info.yml"
    with open(models_info_yml, "r") as f:
        models_info = yaml.safe_load(f)
    thr_01d = {obj: models_info[obj]["diameter"] / 1000.0 * 0.1 for obj in objlist}
    return objlist, thr_01d


def dataset_supports_depth_noise():
    sig = inspect.signature(PoseDataset_linemod.__init__)
    return ("depth_noise_type" in sig.parameters and
            "depth_noise_sigma_mm" in sig.parameters and
            "depth_dropout_p" in sig.parameters and
            "noise_seed" in sig.parameters)


def build_dataloader(args, noise_type, level):
    """
    基于你原 eval 脚本的 dataset 构造方式，只加 depth noise 参数。
    注意：要求 PoseDataset_linemod 已支持 depth_noise_* 参数，
          且 __getitem__ 里真的对 depth 注入了噪声（不只是加了参数）。
    """
    common = dict(
        mode=args.split,
        num=args.num_points,
        add_noise=False,
        root=args.dataset_root,
        noise_trans=0.0,
        refine=False,
        test_stride=args.test_stride,
    )

    if noise_type == "gauss":
        ds = PoseDataset_linemod(
            common["mode"], common["num"], common["add_noise"],
            common["root"], common["noise_trans"], common["refine"],
            test_stride=common["test_stride"],
            depth_noise_type="gauss",
            depth_noise_sigma_mm=float(level),
            depth_dropout_p=0.0,
            noise_seed=args.seed,
        )
    elif noise_type == "dropout":
        ds = PoseDataset_linemod(
            common["mode"], common["num"], common["add_noise"],
            common["root"], common["noise_trans"], common["refine"],
            test_stride=common["test_stride"],
            depth_noise_type="dropout",
            depth_noise_sigma_mm=0.0,
            depth_dropout_p=float(level),
            noise_seed=args.seed,
        )
    else:
        raise ValueError("noise_type must be gauss or dropout")

    dl = data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    return ds, dl


@torch.no_grad()
def eval_model_once(args, model_path, refine_model_path, repo_root, noise_type, level, device):
    # dataset/loader
    ds, dl = build_dataloader(args, noise_type, level)

    sym_list = ds.get_sym_list()
    num_points_mesh = ds.get_num_points_mesh()
    criterion = Loss(num_points_mesh, sym_list)
    criterion_refine = Loss_refine(num_points_mesh, sym_list)

    # nets: IMPORTANT -> build from correct repo_root
    estimator = build_posenet(args.num_points, args.num_objects, repo_root=repo_root).to(device).eval()
    extra_embed_state = load_state_loose(estimator, model_path)

    use_refine = bool(refine_model_path)
    iteration = max(0, int(args.iteration if use_refine else 0))
    if use_refine:
        refiner = build_refinenet(args.num_points, args.num_objects, repo_root=repo_root).to(device).eval()
        _ = load_state_loose(refiner, refine_model_path)
    else:
        refiner = None

    objlist, thr_01d = load_models_info_thresholds()
    per_obj_cnt = {obj: 0 for obj in objlist}
    per_obj_ok = {obj: 0 for obj in objlist}
    total_ok = 0
    all_dis = []

    injected = False
    st = time.time()

    for k, batch in enumerate(dl, 0):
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
            pred_r, pred_t, pred_c, target, model_points, idx, points, args.w, False
        )

        if use_refine and iteration > 0:
            for _ in range(iteration):
                pred_r, pred_t = refiner(new_points, emb, idx)
                _, dis, new_points, new_target = criterion_refine(
                    pred_r, pred_t, new_target, model_points, idx, new_points
                )

        dval = float(dis.item())
        all_dis.append(dval)

        obj_id = int(ds.list_obj[k]) if hasattr(ds, "list_obj") else -1
        if obj_id in thr_01d:
            per_obj_cnt[obj_id] += 1
            if dval < thr_01d[obj_id]:
                per_obj_ok[obj_id] += 1
                total_ok += 1

        if (k + 1) % 200 == 0:
            print(f"  processed {k + 1} / {len(ds)} frames ...")

    avg_dis = float(np.mean(all_dis)) if all_dis else float("nan")
    stats = robust_stats(all_dis)
    total_n = sum(per_obj_cnt.values())
    overall = (total_ok / total_n * 100.0) if total_n > 0 else float("nan")

    print(
        f"[METRIC] noise={noise_type} level={level} | "
        f"avg_dis={avg_dis:.6f} m | success@0.1d={overall:.2f}% | "
        f"elapsed={time.time()-st:.1f}s"
    )
    return dict(
        avg_dis_m=avg_dis,
        success_0p1d_pct=overall,
        stats=stats,
        n_frames=len(all_dis),
        model=model_path,
        refine_model=refine_model_path,
        iteration=iteration,
        noise_type=noise_type,
        level=level,
        seed=args.seed,
        repo_root=repo_root,
    )


def main():
    ap = argparse.ArgumentParser("LineMOD Noise Sweep (match eval_linemod.py metric)")
    # 与你原 eval 命令保持一致
    ap.add_argument("--dataset_root", required=True, type=str)
    ap.add_argument("--num_objects", type=int, default=13)
    ap.add_argument("--num_points", type=int, default=500)
    ap.add_argument("--test_stride", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--split", type=str, default="test", choices=["test", "eval"])
    ap.add_argument("--w", type=float, default=0.015)
    ap.add_argument("--out_dir", type=str, default="experiments/eval_result/linemod_noise")

    # sweep 新增参数
    ap.add_argument("--baseline_model", required=True, type=str)
    ap.add_argument("--ours_model", required=True, type=str)
    ap.add_argument("--baseline_refine_model", default="", type=str)
    ap.add_argument("--ours_refine_model", default="", type=str)
    ap.add_argument("--iteration", type=int, default=0)

    # 关键：baseline repo root（包含 lib/network.py 的那个目录）
    ap.add_argument("--baseline_repo", type=str, default="", help="baseline DenseFusion repo root (contains lib/network.py)")
    # ours_repo 一般不用填，默认就是当前工程；保留这个参数方便你以后对比别的 repo
    ap.add_argument("--ours_repo", type=str, default="", help="ours repo root (optional). default uses current repo")

    ap.add_argument("--noise_type", required=True, choices=["gauss", "dropout"])
    ap.add_argument("--levels", required=True, type=str, help="comma-separated, e.g. 0,1,2,4,8,12")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", action="store_true")

    args = ap.parse_args()

    if not dataset_supports_depth_noise():
        raise RuntimeError(
            "PoseDataset_linemod 目前不支持 depth noise 参数。\n"
            "请先在 datasets/linemod/dataset.py 增加："
            "depth_noise_type/depth_noise_sigma_mm/depth_dropout_p/noise_seed，"
            "并在 __getitem__ 中对 depth 注入噪声。"
        )

    # baseline_repo：不填就从 baseline_model 路径推断
    if not args.baseline_repo:
        args.baseline_repo = infer_repo_root_from_ckpt(args.baseline_model)

    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    os.makedirs(args.out_dir, exist_ok=True)

    levels = [float(x) for x in args.levels.split(",") if x.strip() != ""]
    results = []

    for lv in levels:
        print(f"\n========== Sweep: noise={args.noise_type}, level={lv} ==========")

        base = eval_model_once(
            args=args,
            model_path=args.baseline_model,
            refine_model_path=args.baseline_refine_model,
            repo_root=args.baseline_repo,
            noise_type=args.noise_type,
            level=lv,
            device=device,
        )

        ours = eval_model_once(
            args=args,
            model_path=args.ours_model,
            refine_model_path=args.ours_refine_model,
            repo_root=args.ours_repo,  # 默认 "" -> 当前工程
            noise_type=args.noise_type,
            level=lv,
            device=device,
        )

        results.append(dict(level=lv, baseline=base, ours=ours))

        mid_path = os.path.join(args.out_dir, f"sweep_{args.noise_type}_mid.json")
        with open(mid_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"[SAVE] {mid_path}")

    out_path = os.path.join(args.out_dir, f"sweep_{args.noise_type}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[FINAL] saved: {out_path}")

    if args.plot:
        try:
            import matplotlib.pyplot as plt
            xs = [r["level"] for r in results]
            yb = [r["baseline"]["success_0p1d_pct"] for r in results]
            yo = [r["ours"]["success_0p1d_pct"] for r in results]

            plt.figure()
            plt.plot(xs, yb, marker="o", label="Baseline")
            plt.plot(xs, yo, marker="o", label="Ours (GCTE)")
            plt.grid(True)
            plt.ylabel("Success rate @0.1d (%)")
            plt.xlabel("Depth Gaussian noise σ (mm)" if args.noise_type == "gauss" else "Depth dropout ratio p")
            plt.legend()
            plt.tight_layout()
            fig_path = os.path.join(args.out_dir, f"sweep_{args.noise_type}_success0.1d.png")
            plt.savefig(fig_path, dpi=300)
            print(f"[PLOT] saved: {fig_path}")
        except Exception as e:
            print(f"[WARN] plot failed: {e}")


if __name__ == "__main__":
    main()
