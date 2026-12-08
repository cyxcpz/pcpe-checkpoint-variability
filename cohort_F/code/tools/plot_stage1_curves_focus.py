import os
import csv
import math
import argparse
import matplotlib.pyplot as plt

def read_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "epoch": int(r["epoch"]),
                "mean": float(r["mean"]),
                "median": float(r["median"]),
                "p95": float(r["p95"]),
                "trimmed95": float(r["trimmed95"]),
            })
    return rows

def mean_std(values):
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(values) / n
    if n == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in values) / (n - 1)
    return m, math.sqrt(var)

def aggregate(files, metric):
    all_rows = [read_csv(f) for f in files]
    epochs = [r["epoch"] for r in all_rows[0]]
    out = []
    for i, ep in enumerate(epochs):
        vals = [rows[i][metric] for rows in all_rows]
        m, s = mean_std(vals)
        out.append({"epoch": ep, "mean": m, "std": s})
    return out

def plot_avg(a2_files, a3_files, metric, out_png, title=None, ylabel=None):
    a2 = aggregate(a2_files, metric)
    a3 = aggregate(a3_files, metric)

    x2 = [r["epoch"] for r in a2]
    y2 = [r["mean"] for r in a2]
    s2 = [r["std"] for r in a2]

    x3 = [r["epoch"] for r in a3]
    y3 = [r["mean"] for r in a3]
    s3 = [r["std"] for r in a3]

    plt.figure(figsize=(7, 5))
    plt.plot(x2, y2, label="A2: PCPE on")
    plt.plot(x3, y3, label="A3: w/o PCPE")

    plt.fill_between(x2, [a-b for a, b in zip(y2, s2)], [a+b for a, b in zip(y2, s2)], alpha=0.2)
    plt.fill_between(x3, [a-b for a, b in zip(y3, s3)], [a+b for a, b in zip(y3, s3)], alpha=0.2)

    plt.xlabel("Epoch")
    plt.ylabel(ylabel if ylabel else metric)
    plt.title(title if title else f"A2 vs A3: {metric}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    print("[DONE] saved", out_png)
    plt.close()

def plot_seeds(files, metric, out_png, title):
    plt.figure(figsize=(7, 5))
    for f in files:
        rows = read_csv(f)
        x = [r["epoch"] for r in rows]
        y = [r[metric] for r in rows]
        label = os.path.splitext(os.path.basename(f))[0]
        plt.plot(x, y, label=label)
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    print("[DONE] saved", out_png)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    a2_files = [
        os.path.join(args.curve_dir, "A2_seed1001.csv"),
        os.path.join(args.curve_dir, "A2_seed1002.csv"),
        os.path.join(args.curve_dir, "A2_seed1003.csv"),
    ]
    a3_files = [
        os.path.join(args.curve_dir, "A3_seed2001.csv"),
        os.path.join(args.curve_dir, "A3_seed2002.csv"),
        os.path.join(args.curve_dir, "A3_seed2003.csv"),
    ]

    # 主图
    plot_avg(a2_files, a3_files, "p95",
             os.path.join(args.out_dir, "A2_vs_A3_p95.png"),
             title="A2 vs A3: P95",
             ylabel="P95")

    plot_avg(a2_files, a3_files, "trimmed95",
             os.path.join(args.out_dir, "A2_vs_A3_trimmed95.png"),
             title="A2 vs A3: Trimmed@95",
             ylabel="Trimmed@95")

    plot_avg(a2_files, a3_files, "median",
             os.path.join(args.out_dir, "A2_vs_A3_median.png"),
             title="A2 vs A3: Median",
             ylabel="Median")

    # 辅图
    plot_seeds(a3_files, "mean",
               os.path.join(args.out_dir, "A3_mean_spikes.png"),
               title="A3 (w/o PCPE): mean spikes")

    plot_seeds(a2_files, "mean",
               os.path.join(args.out_dir, "A2_mean_reference.png"),
               title="A2 (PCPE on): mean reference")

if __name__ == "__main__":
    main()
