# tools/plot_noise_curve.py
import os
os.environ["MPLBACKEND"] = "Agg"   # 关键：无GUI后端，避免Qt/xcb崩溃

import json
import argparse
import matplotlib.pyplot as plt


def load_sweep_json(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # data: list of {"level":..., "baseline":{...}, "ours":{...}}
    data = sorted(data, key=lambda x: float(x["level"]))
    return data


def main():
    ap = argparse.ArgumentParser("Plot LineMOD depth-noise robustness curve from sweep json")
    ap.add_argument("--json", required=True, type=str, help="path to sweep_gauss.json or sweep_dropout.json")
    ap.add_argument("--out", default="", type=str, help="output png path (default: beside json)")
    ap.add_argument("--metric", default="success", choices=["success", "avg_dis"],
                    help="success: success@0.1d(%), avg_dis: avg_dis(m)")
    ap.add_argument("--title", default="", type=str)
    args = ap.parse_args()

    sweep = load_sweep_json(args.json)

    xs = [float(r["level"]) for r in sweep]
    if args.metric == "success":
        yb = [float(r["baseline"]["success_0p1d_pct"]) for r in sweep]
        yo = [float(r["ours"]["success_0p1d_pct"]) for r in sweep]
        ylabel = "Success rate @0.1d (%)"
    else:
        yb = [float(r["baseline"]["avg_dis_m"]) for r in sweep]
        yo = [float(r["ours"]["avg_dis_m"]) for r in sweep]
        ylabel = "Avg dis (m)"

    # 自动判断噪声类型，用于x轴label
    jname = os.path.basename(args.json).lower()
    if "gauss" in jname:
        xlabel = "Depth Gaussian noise σ (mm)"
    elif "dropout" in jname:
        xlabel = "Depth dropout ratio p"
    else:
        xlabel = "Noise level"

    plt.figure()
    plt.plot(xs, yb, marker="o", label="Baseline")
    plt.plot(xs, yo, marker="o", label="Ours (GCTE)")
    plt.grid(True)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if args.title:
        plt.title(args.title)
    plt.legend()
    plt.tight_layout()

    out = args.out
    if not out:
        stem = os.path.splitext(args.json)[0]
        out = f"{stem}_{args.metric}.png"

    plt.savefig(out, dpi=300)
    print(f"[OK] saved figure -> {out}")


if __name__ == "__main__":
    main()
