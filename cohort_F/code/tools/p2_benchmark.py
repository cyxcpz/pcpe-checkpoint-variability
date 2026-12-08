#!/usr/bin/env python3
"""P2: 推理速度 / 显存 / FPS benchmark — 对比各配置"""
import argparse
import os
import sys
import time
import json
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.network import PoseNet

def benchmark_model(model, dummy_img, dummy_cloud, dummy_choose, dummy_obj, n_warmup=10, n_runs=100):
    model.eval()
    device = next(model.parameters()).device

    # warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            model(dummy_img, dummy_cloud, dummy_choose, dummy_obj)
    torch.cuda.synchronize()

    # measure
    torch.cuda.reset_peak_memory_stats(device)
    mem_before = torch.cuda.memory_allocated(device)

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            model(dummy_img, dummy_cloud, dummy_choose, dummy_obj)
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    mem_peak = torch.cuda.max_memory_allocated(device)

    fps = n_runs / elapsed
    latency_ms = (elapsed / n_runs) * 1000
    mem_mb = mem_peak / (1024 ** 2)

    return {
        "fps": round(fps, 2),
        "latency_ms": round(latency_ms, 2),
        "peak_mem_mb": round(mem_mb, 2),
        "n_runs": n_runs,
    }


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_points", type=int, default=500)
    parser.add_argument("--num_obj", type=int, default=13)
    parser.add_argument("--n_runs", type=int, default=100)
    parser.add_argument("--output", type=str, default="experiments/supplement_logs/benchmark_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dummy inputs (LINEMOD-like)
    B = 1
    N = args.num_points
    # img: [B, 3, H, W] — use a typical crop size
    dummy_img = torch.randn(B, 3, 160, 160).to(device)
    dummy_cloud = torch.randn(B, N, 3).to(device)
    dummy_choose = torch.randint(0, 160 * 160, (B, 1, N)).to(device)
    dummy_obj = torch.LongTensor([0]).to(device)

    configs = [
        {
            "name": "LitePose (base_only)",
            "kwargs": {"use_gcte": False, "use_pcpe": False, "branch_mode": "base_only"},
            "ckpt_pattern": "trained_models/stage1_litepose_seed3001/ckpt_best.pth",
        },
        {
            "name": "GCTE Mixed + PCPE",
            "kwargs": {"use_gcte": True, "use_pcpe": True, "branch_mode": "mixed"},
            "ckpt_pattern": "trained_models/stage1_mixed_gamma02_pcpe_seed1001/ckpt_best.pth",
        },
        {
            "name": "GCTE Mixed (no PCPE)",
            "kwargs": {"use_gcte": True, "use_pcpe": False, "branch_mode": "mixed"},
            "ckpt_pattern": "trained_models/stage1_mixed_gamma02_noPCPE_seed2001/ckpt_best.pth",
        },
        {
            "name": "GCTE Mixed + GRPE",
            "kwargs": {"use_gcte": True, "use_pcpe": False, "use_grpe": True, "branch_mode": "mixed"},
            "ckpt_pattern": "trained_models/stage1_mixed_gamma02_grpe_seed4001/ckpt_best.pth",
        },
    ]

    results = []
    for cfg in configs:
        print(f"\n{'='*60}")
        print(f"Benchmarking: {cfg['name']}")
        print(f"{'='*60}")

        try:
            model = PoseNet(
                num_points=N,
                num_obj=args.num_obj,
                **cfg["kwargs"]
            ).to(device)

            # Try to load checkpoint for accurate param count
            ckpt_path = cfg["ckpt_pattern"]
            if os.path.isfile(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location=device)
                sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
                model.load_state_dict(sd, strict=False)
                print(f"  Loaded: {ckpt_path}")

            total_p, train_p = count_params(model)
            print(f"  Params: {total_p:,} total, {train_p:,} trainable")

            bench = benchmark_model(model, dummy_img, dummy_cloud, dummy_choose, dummy_obj, n_runs=args.n_runs)
            bench["config"] = cfg["name"]
            bench["params_total"] = total_p
            bench["params_trainable"] = train_p
            results.append(bench)

            print(f"  FPS: {bench['fps']}")
            print(f"  Latency: {bench['latency_ms']} ms")
            print(f"  Peak GPU Mem: {bench['peak_mem_mb']} MB")

            del model
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({"config": cfg["name"], "error": str(e)})

    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")

    # Print summary table
    print(f"\n{'Config':<30s} {'Params':>10s} {'FPS':>8s} {'Latency':>10s} {'Mem(MB)':>10s}")
    print("-" * 70)
    for r in results:
        if "error" not in r:
            print(f"{r['config']:<30s} {r['params_total']:>10,d} {r['fps']:>8.1f} {r['latency_ms']:>9.2f}ms {r['peak_mem_mb']:>9.1f}")

if __name__ == "__main__":
    main()
