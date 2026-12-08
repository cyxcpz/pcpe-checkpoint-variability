#!/usr/bin/env python3
"""
Aggregate Stage 2 multi-seed alpha-sweep eval results into mean ± std.

Reads each eval_summary_match_train.json under
  ~/workspace/dfg_pose/Densefusion+gcte/eval_backfill/linemod_alpha_sweep_v2/alpha{a}_seed{s}/

Also pulls Stage 1 PCPE-ON (alpha=1.0) and PCPE-OFF (alpha=0.0) 3-seed means
from the existing eval_summary files we already use for fig6/Table 4.

Outputs:
  - prints a markdown-ready table
  - writes JSON: alpha_sweep_v2_aggregate.json
  - writes a small LaTeX table fragment ready to paste into main_snjnl.tex
"""
from __future__ import annotations
import json, glob, math, statistics
from pathlib import Path

ROOT = Path("/home/wds/workspace/dfg_pose/Densefusion+gcte")
SWEEP = ROOT / "eval_backfill" / "linemod_alpha_sweep_v2"
STAGE1 = ROOT / "eval_backfill"  # we'll find the stage1 jsons here too if present

# Stage 1 fallback: read from per-seed dirs we already know:
STAGE1_ON_GLOB  = "trained_models_xfz/stage1_mixed_gamma02_pcpe_seed*"
STAGE1_OFF_GLOB = "trained_models_xfz/stage1_mixed_gamma02_noPCPE_seed*"


def load_summary(p):
    if not Path(p).is_file(): return None
    return json.loads(Path(p).read_text())


def stat_of(xs):
    if not xs: return (float('nan'), float('nan'), 0)
    if len(xs) == 1: return (xs[0], 0.0, 1)
    return (statistics.mean(xs), statistics.pstdev(xs), len(xs))


# === Stage 2 multi-seed ===
ALPHAS = [0.1, 0.2, 0.5]
SEEDS = [5001, 5002, 5003]
results = {}
for a in ALPHAS:
    by_metric = {"mean": [], "median": [], "p95": [], "trimmed95": [], "succ": []}
    for s in SEEDS:
        d = SWEEP / f"alpha{a}_seed{s}"
        sum_path = d / "eval_summary_match_train.json"
        summary = load_summary(sum_path)
        if summary is None:
            print(f"[WARN] missing {sum_path}")
            continue
        # Field naming: see eval_linemod.py — overall stats live under top-level
        # Try both flat and nested
        s_dict = summary.get("stats", summary)
        by_metric["mean"].append(s_dict.get("mean", summary.get("avg_dis", float('nan'))))
        by_metric["median"].append(s_dict.get("median", float('nan')))
        by_metric["p95"].append(s_dict.get("p95", float('nan')))
        by_metric["trimmed95"].append(s_dict.get("trimmed95", float('nan')))
        succ = summary.get("success_overall_0.1d", float('nan'))
        if isinstance(succ, float) and not math.isnan(succ) and succ <= 1.0: succ *= 100
        by_metric["succ"].append(succ)
    agg = {}
    for k, vs in by_metric.items():
        m, s, n = stat_of([v for v in vs if not (isinstance(v, float) and math.isnan(v))])
        agg[k] = {"mean": m, "std": s, "n": n}
    results[a] = agg

# Print
print("\n=== alpha-sweep multi-seed aggregate (best ckpt, no refinement) ===")
print(f"{'alpha':>6s} | {'Mean ± std':>22s} | {'Median ± std':>22s} | {'P95 ± std':>22s} | {'Trim95 ± std':>22s} | {'Succ% ± std':>22s} | n")
for a in ALPHAS:
    r = results[a]
    print(f"{a:>6.1f} | "
          f"{r['mean']['mean']:>10.5f} ± {r['mean']['std']:>8.5f} | "
          f"{r['median']['mean']:>10.5f} ± {r['median']['std']:>8.5f} | "
          f"{r['p95']['mean']:>10.5f} ± {r['p95']['std']:>8.5f} | "
          f"{r['trimmed95']['mean']:>10.5f} ± {r['trimmed95']['std']:>8.5f} | "
          f"{r['succ']['mean']:>10.2f} ± {r['succ']['std']:>8.2f} | {r['mean']['n']}")

# Save JSON
out = SWEEP / "aggregate.json"
out.write_text(json.dumps(results, indent=2))
print(f"\nwrote {out}")

# Print LaTeX table fragment
print("\n=== LaTeX fragment ===")
print(r"% paste into main_snjnl.tex Table tab:scale_multiseed")
for a in ALPHAS:
    r = results[a]
    print(rf"{a:.1f} & "
          rf"$\shortstack{{{r['mean']['mean']:.5f}\\$\pm$ {r['mean']['std']:.5f}}}$ & "
          rf"$\shortstack{{{r['median']['mean']:.5f}\\$\pm$ {r['median']['std']:.5f}}}$ & "
          rf"$\shortstack{{{r['p95']['mean']:.5f}\\$\pm$ {r['p95']['std']:.5f}}}$ & "
          rf"$\shortstack{{{r['trimmed95']['mean']:.5f}\\$\pm$ {r['trimmed95']['std']:.5f}}}$ \\")
