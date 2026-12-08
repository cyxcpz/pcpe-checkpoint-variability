"""Range-binned temporal depth noise per sensor (re-aggregation of noise_stats.json).
sigma in each bin = mean per-pixel temporal std over stationary-background pixels,
pooled over the 5 sessions weighted by pixel count. Bins with <100 px are skipped upstream."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
src, out = sys.argv[1], sys.argv[2]
d = json.load(open(src))
bins = ["300-600", "600-900", "900-1300", "1300-2000", "2000-4000"]
mid = {"300-600": 450, "600-900": 750, "900-1300": 1100, "1300-2000": 1650, "2000-4000": 3000}
style = {"photoneo": ("Photoneo PhoXi M (SL)", "#1f77b4", "o"),
         "zed": ("ZED 2 NEURAL (stereo)", "#2ca02c", "s"),
         "kinect": ("Azure Kinect (ToF)", "#d62728", "^")}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(3.45, 2.25))
rows = {}
for s, (lab, c, m) in style.items():
    xs, ys = [], []
    for b in bins:
        n = t = 0
        for ss in d[s]["sessions"]:
            r = ss["range_bin_sigma_mm"].get(b)
            if r: n += r["n"]; t += r["n"] * r["sigma_mm"]
        if n >= 20000:  # require pooled support
            xs.append(mid[b]); ys.append(t / n)
    rows[s] = dict(zip(xs, ys))
    ax.plot(xs, ys, marker=m, color=c, lw=1.1, ms=3.5, label=lab)
ax.set_xlabel("Mean background depth (mm, bin centre)")
ax.set_ylabel(r"Mean per-pixel temporal $\sigma$ (mm)")
ax.set_yscale("log"); ax.set_xlim(300, 3150); ax.set_ylim(1, 60)
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullLocator
ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50])); ax.yaxis.set_major_formatter(ScalarFormatter()); ax.yaxis.set_minor_locator(NullLocator())
ax.grid(alpha=0.3, lw=0.4); ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=7, loc="lower right")
fig.tight_layout(pad=0.3); fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
for s, r in rows.items(): print(s, {k: round(v, 2) for k, v in r.items()})
