#!/usr/bin/env python3
"""
把 Linemod_preprocessed 结构适配成 DenseFusion 常见结构：
src 例：<RAW>/Linemod_preprocessed/data/01/{color|rgb}/0000.png, depth/0000.png, mask/0000.png, gt.yml, info.yml
dst 例：<OUT>/ape/{rgb,depth,mask,pose,meta}/0000.png 与 pose/meta 的每帧 .txt
并写出 train/test 列表：<OUT>/<cls>/<cls>_train.txt / <cls>_test.txt
"""
import os, sys, yaml, shutil, math
from pathlib import Path

RAW = Path(sys.argv[1]).expanduser().resolve()   # e.g. ~/df_data/datasets/linemod/Linemod_preprocessed
OUT = Path(sys.argv[2]).expanduser().resolve()   # e.g. ./datasets/LINEMOD
OUT.mkdir(parents=True, exist_ok=True)

ID2NAME = {
  "01":"ape","02":"benchvise","03":"camera","04":"can","05":"cat","06":"driller","07":"duck",
  "08":"eggbox","09":"glue","10":"holepuncher","11":"iron","12":"lamp","13":"phone"
}

def first_exist(p:Path, names):
    for n in names:
        x = p/n
        if x.exists(): return x
    return None

def write_txt(fp:Path, arr):
    fp.parent.mkdir(parents=True, exist_ok=True)
    with open(fp, "w") as f:
        if isinstance(arr, (list, tuple)):
            f.write(" ".join(f"{x:.8f}" if isinstance(x, float) else str(x) for x in arr))
        else:
            f.write(str(arr))

DATA = RAW / "data"
assert DATA.is_dir(), f"找不到 {DATA}"

for oid in sorted([d.name for d in DATA.iterdir() if d.is_dir()]):
    name = ID2NAME.get(oid, None)
    if not name:
        print(f"[跳过] 未知类别 id={oid}")
        continue

    src = DATA / oid
    rgb_dir   = first_exist(src, ["rgb","color","RGB","images"])
    depth_dir = first_exist(src, ["depth","Depth"])
    mask_dir  = first_exist(src, ["mask","mask_visib","Mask"])
    gt_yml    = first_exist(src, ["gt.yml","gt.yaml","poses.yml","poses.yaml"])
    info_yml  = first_exist(src, ["info.yml","info.yaml","camera.yml","camera.yaml"])

    if not rgb_dir or not depth_dir:
        print(f"[跳过] {oid} 缺 rgb/depth 目录");  continue

    dst = OUT / name
    (dst/"rgb").mkdir(parents=True, exist_ok=True)
    (dst/"depth").mkdir(parents=True, exist_ok=True)
    if mask_dir: (dst/"mask").mkdir(parents=True, exist_ok=True)
    (dst/"pose").mkdir(parents=True, exist_ok=True)
    (dst/"meta").mkdir(parents=True, exist_ok=True)

    # 读取 gt/info（BOP 风格），可缺省
    gt = {}
    if gt_yml and gt_yml.exists():
        gt = yaml.safe_load(open(gt_yml, "r"))
    info = {}
    if info_yml and info_yml.exists():
        info = yaml.safe_load(open(info_yml, "r"))

    # 列出所有帧 id（以 rgb 为准）
    frames = sorted([p.stem for p in rgb_dir.glob("*.png")] + [p.stem for p in rgb_dir.glob("*.jpg")])
    pairs = []
    for fid in frames:
        srgb = rgb_dir / f"{fid}.png"
        if not srgb.exists(): srgb = rgb_dir / f"{fid}.jpg"
        sdep = depth_dir / f"{fid}.png"
        if not (srgb.exists() and sdep.exists()):
            continue

        # 软链到目标结构
        for s, dsub in [(srgb, "rgb"), (sdep, "depth")]:
            dd = dst/dsub/f"{fid}{s.suffix}"
            if not dd.exists():
                try: os.symlink(s.resolve(), dd)
                except FileExistsError: pass
                except OSError: shutil.copy2(s, dd)

        if mask_dir:
            sm = mask_dir / f"{fid}.png"
            if sm.exists():
                dd = dst/"mask"/f"{fid}.png"
                if not dd.exists():
                    try: os.symlink(sm.resolve(), dd)
                    except FileExistsError: pass
                    except OSError: shutil.copy2(sm, dd)

        # 从 gt.yml / info.yml 生成每帧的 pose/meta（若存在）
        # BOP: gt[fid] 是列表，元素含 cam_R_m2c(9), cam_t_m2c(3, 毫米), obj_id
        # LM 每个序列通常只包含同一类物体，取第一个实例
        if gt:
            recs = gt.get(int(fid), []) if isinstance(list(gt.keys())[0], int) else gt.get(fid, [])
            pose_txt = dst/"pose"/f"{fid}.txt"
            if recs:
                r = recs[0]
                R = r.get("cam_R_m2c", [])
                t = r.get("cam_t_m2c", [])
                if len(R)==9 and len(t)==3:
                    t_m = [x/1000.0 for x in t]  # mm -> m
                    # 写 3x4 行优先：R(row-major) + t
                    write_txt(pose_txt, R + t_m)
        if info:
            # BOP: info[fid]['cam_K'] 3x3，row-major 9 数，可能有 depth_scale
            rec = info.get(int(fid), {}) if isinstance(list(info.keys())[0], int) else info.get(fid, {})
            K = rec.get("cam_K", [])
            if len(K)==9:
                fx, _, cx, _, fy, cy, _, _, _ = K
                write_txt(dst/"meta"/f"{fid}.txt", [fx, fy, cx, cy])

        # 收集列表（四列：rgb,depth,pose,meta；缺则留空）
        rgb_rel  = (dst/"rgb"/(srgb.name)).as_posix()
        dep_rel  = (dst/"depth"/(sdep.name)).as_posix()
        pose_rel = (dst/"pose"/f"{fid}.txt").as_posix() if (dst/"pose"/f"{fid}.txt").exists() else ""
        meta_rel = (dst/"meta"/f"{fid}.txt").as_posix() if (dst/"meta"/f"{fid}.txt").exists() else ""
        pairs.append(",".join([rgb_rel, dep_rel, pose_rel, meta_rel]))

    # 划分 train/test（9:1，可改）
    n = len(pairs)
    ntr = int(0.9*n)
    (dst/f"{name}_train.txt").write_text("\n".join(pairs[:ntr]))
    (dst/f"{name}_test.txt").write_text("\n".join(pairs[ntr:]))
    print(f"[{oid}->{name}] frames={n}  out={dst}")
