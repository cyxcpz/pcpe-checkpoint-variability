#!/usr/bin/env python3
"""P2: 注意力热图可视化 — 导出 CrossAttention weights 并绘制"""
import argparse
import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- Monkey-patch CrossAttention to capture attention weights ---
from lib.fusion.gcte_lite import CrossAttention

_original_ca_forward = CrossAttention.forward

_attn_storage = {}

def _patched_ca_forward(self, x_q, x_kv, xyz_q=None, xyz_k=None, attn_mask=None):
    B, Nq, _ = x_q.shape
    _, Nk, _ = x_kv.shape

    q = self.q_proj(x_q)
    k = self.k_proj(x_kv)
    v = self.v_proj(x_kv)

    def split_heads(t):
        return t.view(B, -1, self.n_heads, self.d_head).permute(0, 2, 1, 3).contiguous()

    q = split_heads(q)
    k = split_heads(k)
    v = split_heads(v)

    scale = self.d_head ** -0.5
    attn_logits = torch.matmul(q, k.transpose(-2, -1)) * scale

    if self.use_grpe and (xyz_q is not None) and (xyz_k is not None):
        dxyz = xyz_q[:, :, None, :] - xyz_k[:, None, :, :]
        sq = (dxyz ** 2).sum(-1)
        dist = torch.sqrt(torch.clamp(sq, min=1e-12))
        if self.grpe_mode == "delta":
            geom_bias = 1.0 / (1e-2 + dist)
        elif self.grpe_mode == "delta_norm":
            geom_bias = 1.0 / (1e-2 + dist)
            geom_bias_bh = geom_bias.view(B, 1, Nq * Nk).max(dim=2)[0].view(B, 1, 1, 1)
            geom_bias = geom_bias / (geom_bias_bh + 1e-6)
        else:
            raise ValueError(f"Unknown grpe_mode: {self.grpe_mode}")
        geom_bias = torch.clamp(geom_bias, max=10.0)
        attn_logits = attn_logits + self.grpe_beta * geom_bias.unsqueeze(1)

    if attn_mask is not None:
        attn_logits = attn_logits.masked_fill(~attn_mask, float("-inf"))

    attn_weights = torch.softmax(attn_logits, dim=-1)

    # --- CAPTURE attention weights ---
    tag = f"ca_{id(self)}"
    _attn_storage[tag] = attn_weights.detach().cpu()

    attn_weights = self.drop(attn_weights)
    out = torch.matmul(attn_weights, v)
    out = out.permute(0, 2, 1, 3).contiguous().view(B, Nq, -1)
    out = self.o_proj(out)
    return out


def load_sample(dataset_root, obj_id=1, sample_idx=0):
    """Load one LINEMOD sample"""
    from datasets.linemod.dataset import PoseDataset
    ds = PoseDataset("test", 500, False, dataset_root, 0.0, False)
    # Find a sample of the requested object
    for i in range(len(ds)):
        try:
            cloud, choose, img, target, model_pts, obj_idx = ds[i]
            if obj_idx.item() == ds.objlist.index(obj_id):
                return cloud, choose, img, target, model_pts, obj_idx, i
        except:
            continue
    # Fallback: return first valid sample
    cloud, choose, img, target, model_pts, obj_idx = ds[sample_idx]
    return cloud, choose, img, target, model_pts, obj_idx, sample_idx


def plot_attention_on_points(xyz, attn_map, save_path, title="Attention Heatmap"):
    """Plot 2D projection of 3D points colored by attention weight"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Average attention across heads
    # attn_map shape: [1, n_heads, N, N] -> [N]
    attn_avg = attn_map[0].mean(dim=0)  # [N, N]
    # Per-point: how much attention does each point receive (as key)
    attn_received = attn_avg.sum(dim=0).numpy()  # [N]
    attn_received = (attn_received - attn_received.min()) / (attn_received.max() - attn_received.min() + 1e-8)

    xyz_np = xyz[0].numpy()  # [N, 3]

    # XY view
    sc = axes[0].scatter(xyz_np[:, 0], xyz_np[:, 1], c=attn_received, cmap="hot", s=8, alpha=0.8)
    axes[0].set_title(f"{title} (XY view)")
    axes[0].set_xlabel("X")
    axes[0].set_ylabel("Y")
    plt.colorbar(sc, ax=axes[0])

    # XZ view
    sc = axes[1].scatter(xyz_np[:, 0], xyz_np[:, 2], c=attn_received, cmap="hot", s=8, alpha=0.8)
    axes[1].set_title(f"{title} (XZ view)")
    axes[1].set_xlabel("X")
    axes[1].set_ylabel("Z")
    plt.colorbar(sc, ax=axes[1])

    # YZ view
    sc = axes[2].scatter(xyz_np[:, 1], xyz_np[:, 2], c=attn_received, cmap="hot", s=8, alpha=0.8)
    axes[2].set_title(f"{title} (YZ view)")
    axes[2].set_xlabel("Y")
    axes[2].set_ylabel("Z")
    plt.colorbar(sc, ax=axes[2])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_attention_matrix(attn_map, save_path, title="Cross-Attention Matrix"):
    """Plot attention matrix heatmap (first head)"""
    fig, axes = plt.subplots(1, min(4, attn_map.shape[1]), figsize=(5 * min(4, attn_map.shape[1]), 4))
    if attn_map.shape[1] == 1:
        axes = [axes]

    for h in range(min(4, attn_map.shape[1])):
        am = attn_map[0, h].numpy()  # [Nq, Nk]
        # Subsample for readability
        step = max(1, am.shape[0] // 64)
        am_sub = am[::step, ::step]
        axes[h].imshow(am_sub, cmap="viridis", aspect="auto")
        axes[h].set_title(f"Head {h}")
        axes[h].set_xlabel("Key")
        axes[h].set_ylabel("Query")

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="ckpt_best.pth path")
    parser.add_argument("--dataset_root", type=str, default="./datasets/linemod/Linemod_preprocessed")
    parser.add_argument("--num_points", type=int, default=500)
    parser.add_argument("--num_obj", type=int, default=13)
    parser.add_argument("--objects", type=str, default="1,5,8,10", help="object IDs to visualize")
    parser.add_argument("--output_dir", type=str, default="experiments/supplement_logs/attention_vis")
    parser.add_argument("--use_gcte", action="store_true")
    parser.add_argument("--use_pcpe", action="store_true")
    parser.add_argument("--use_grpe", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Patch CrossAttention
    CrossAttention.forward = _patched_ca_forward

    # Load model
    model = PoseNet(
        num_points=args.num_points,
        num_obj=args.num_obj,
        use_gcte=args.use_gcte,
        use_pcpe=args.use_pcpe,
        use_grpe=args.use_grpe,
        branch_mode="mixed" if args.use_gcte else "base_only",
    ).to(device)

    ckpt = torch.load(args.model, map_location=device)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(sd, strict=False)
    model.eval()
    print(f"Loaded model: {args.model}")

    obj_ids = [int(x) for x in args.objects.split(",")]

    for obj_id in obj_ids:
        print(f"\nProcessing object {obj_id}...")
        _attn_storage.clear()

        try:
            cloud, choose, img, target, model_pts, obj_idx, sample_i = load_sample(
                args.dataset_root, obj_id=obj_id
            )
        except Exception as e:
            print(f"  Failed to load sample for obj {obj_id}: {e}")
            continue

        # Forward pass
        with torch.no_grad():
            cloud_d = cloud.unsqueeze(0).to(device)
            choose_d = choose.unsqueeze(0).to(device)
            img_d = img.unsqueeze(0).to(device)
            obj_d = obj_idx.unsqueeze(0).to(device)
            _ = model(img_d, cloud_d, choose_d, obj_d)

        # Plot captured attentions
        if _attn_storage:
            for tag, attn in _attn_storage.items():
                prefix = f"obj{obj_id}_sample{sample_i}"

                # Attention on 3D points
                plot_attention_on_points(
                    cloud.unsqueeze(0), attn,
                    os.path.join(args.output_dir, f"{prefix}_attn_3d_{tag}.png"),
                    title=f"Object {obj_id} - {tag}"
                )

                # Attention matrix
                plot_attention_matrix(
                    attn,
                    os.path.join(args.output_dir, f"{prefix}_attn_matrix_{tag}.png"),
                    title=f"Object {obj_id} - {tag}"
                )
        else:
            print(f"  No attention captured (model may not use GCTE)")

    # Restore original forward
    CrossAttention.forward = _original_ca_forward
    print(f"\nAll visualizations saved to {args.output_dir}")


if __name__ == "__main__":
    main()
