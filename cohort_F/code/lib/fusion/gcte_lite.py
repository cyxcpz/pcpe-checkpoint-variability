# -*- coding: utf-8 -*-
# GCTE-lite with ablation switches
# 输入/输出均为 [B, N, C]；输入 C = rgb_emb + 3(xyz)，输出 C = d_model

from typing import Optional
import math
import torch
import torch.nn as nn


def normalize_points_unit_sphere(pts: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    center = pts.mean(dim=1, keepdim=True)
    pts_c = pts - center
    radius = pts_c.norm(dim=-1, keepdim=True).max(dim=1, keepdim=True)[0] + eps
    return pts_c / radius


class PCPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, use_fourier: bool = True, fourier_dim: int = 8):
        super().__init__()
        self.use_fourier = bool(use_fourier)
        self.fourier_dim = int(fourier_dim)
        in_dim = 3
        if self.use_fourier and self.fourier_dim > 0:
            in_dim += 6 * self.fourier_dim
        self.proj = nn.Linear(in_dim, d_model)

    def forward(self, xyz_unit: torch.Tensor) -> torch.Tensor:
        if not self.use_fourier or self.fourier_dim <= 0:
            feats = xyz_unit
        else:
            B, N, _ = xyz_unit.shape
            device, dtype = xyz_unit.device, xyz_unit.dtype
            k = torch.arange(self.fourier_dim, device=device, dtype=dtype)
            freqs = (2.0 ** k) * math.pi
            x = xyz_unit.unsqueeze(-1) * freqs.view(1, 1, 1, -1)
            sin = torch.sin(x).reshape(B, N, -1)
            cos = torch.cos(x).reshape(B, N, -1)
            feats = torch.cat([xyz_unit, sin, cos], dim=-1)
        return self.proj(feats)


class CrossAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        use_grpe: bool = False,
        grpe_beta: float = 0.3,
        grpe_mode: str = "delta",
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        assert self.d_model % self.n_heads == 0
        self.d_head = self.d_model // self.n_heads

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.o_proj = nn.Linear(self.d_model, self.d_model)
        self.drop = nn.Dropout(dropout)

        self.use_grpe = bool(use_grpe)
        self.grpe_beta = float(grpe_beta)
        self.grpe_mode = str(grpe_mode)

    def forward(self, x_q, x_kv, xyz_q=None, xyz_k=None, attn_mask=None):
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
            while geom_bias.dim() > 3:
                if geom_bias.size(1) == 1:
                    geom_bias = geom_bias.squeeze(1)
                else:
                    geom_bias = geom_bias.view(geom_bias.size(0), -1, geom_bias.size(-1))
                    break
            geom_bias = geom_bias.unsqueeze(1).expand_as(attn_logits)
            attn_logits = attn_logits + self.grpe_beta * geom_bias

        if attn_mask is not None:
            attn_logits = attn_logits + attn_mask

        attn = torch.softmax(attn_logits, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v)
        out = out.permute(0, 2, 1, 3).contiguous().view(B, Nq, self.d_model)
        out = self.o_proj(out)
        return out


class GCTELite(nn.Module):
    """
    Ablation-friendly GCTE-lite.

    Args:
        cross_attn_mode: bidir | rgb_from_geo | geo_from_rgb | none
        post_fuse_mode: gate | avg | rgb | geo
    """

    def __init__(
            self,
            in_ch: int,
            d_model: int = 256,
            n_heads: int = 4,
            dropout: float = 0.1,
            use_pcpe: bool = True,
            pcpe_scale: float = 1.0,
            pcpe_fourier_dim: int = 8,
            pe_scale: float = 0.25,
            ffn_ratio: int = 2,
            use_grpe: bool = False,
            grpe_beta: float = 0.3,
            grpe_mode: str = "delta",
            cross_attn_mode: str = "bidir",
            post_fuse_mode: str = "gate",
    ):
        super().__init__()
        assert in_ch >= 4
        self.in_ch = int(in_ch)
        self.rgb_ch = int(in_ch - 3)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.use_pcpe = bool(use_pcpe)
        self.pcpe_scale = float(pcpe_scale)
        self.pe_scale = float(pe_scale)
        self.cross_attn_mode = str(cross_attn_mode)
        self.post_fuse_mode = str(post_fuse_mode)

        valid_cross = {"bidir", "rgb_from_geo", "geo_from_rgb", "none"}
        valid_fuse = {"gate", "avg", "rgb", "geo"}
        if self.cross_attn_mode not in valid_cross:
            raise ValueError(f"Unknown cross_attn_mode: {self.cross_attn_mode}")
        if self.post_fuse_mode not in valid_fuse:
            raise ValueError(f"Unknown post_fuse_mode: {self.post_fuse_mode}")

        self.proj_rgb = nn.Linear(self.rgb_ch, self.d_model)
        self.proj_geo = nn.Linear(3, self.d_model)

        self.pcpe = (
            PCPositionalEncoding(self.d_model, use_fourier=True, fourier_dim=int(pcpe_fourier_dim))
            if self.use_pcpe else None
        )

        self.xattn_rg = CrossAttention(self.d_model, self.n_heads, dropout=dropout,
                                       use_grpe=use_grpe, grpe_beta=grpe_beta, grpe_mode=grpe_mode)
        self.xattn_gr = CrossAttention(self.d_model, self.n_heads, dropout=dropout,
                                       use_grpe=use_grpe, grpe_beta=grpe_beta, grpe_mode=grpe_mode)
        self.drop = nn.Dropout(dropout)

        hidden = int(ffn_ratio * self.d_model)
        self.ln_rgb1 = nn.LayerNorm(self.d_model)
        self.ln_geo1 = nn.LayerNorm(self.d_model)
        self.ffn_rgb = nn.Sequential(
            nn.Linear(self.d_model, hidden), nn.ReLU(True), nn.Dropout(dropout), nn.Linear(hidden, self.d_model)
        )
        self.ffn_geo = nn.Sequential(
            nn.Linear(self.d_model, hidden), nn.ReLU(True), nn.Dropout(dropout), nn.Linear(hidden, self.d_model)
        )
        self.ln_rgb2 = nn.LayerNorm(self.d_model)
        self.ln_geo2 = nn.LayerNorm(self.d_model)

        self.gate_post = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model), nn.ReLU(True), nn.Linear(self.d_model, 1)
        )
        self.ln_out = nn.LayerNorm(self.d_model)

        nn.init.zeros_(self.ffn_rgb[-1].bias)
        nn.init.zeros_(self.ffn_geo[-1].bias)
        nn.init.zeros_(self.gate_post[-1].bias)
        nn.init.uniform_(self.gate_post[-1].weight, -1e-3, 1e-3)

    def forward(self, x_cat: torch.Tensor, xyz: Optional[torch.Tensor] = None) -> torch.Tensor:
        assert x_cat.dim() == 3, f"x_cat must be [B,N,C], got {x_cat.shape}"
        B, N, C = x_cat.shape
        assert C == self.in_ch, f"in_ch mismatch: expect {self.in_ch}, got {C}"

        if xyz is None:
            xyz = x_cat[:, :, -3:]
        else:
            assert xyz.shape[:2] == (B, N) and xyz.size(-1) == 3

        x_rgb = x_cat[:, :, :self.rgb_ch]
        z_rgb0 = self.proj_rgb(x_rgb)
        z_geo0 = self.proj_geo(xyz)

        if self.pcpe is not None:
            xyz_unit = normalize_points_unit_sphere(xyz)
            pe = self.pcpe(xyz_unit)
            pe = self.pcpe_scale * self.pe_scale * pe
            z_rgb0 = z_rgb0 + pe
            z_geo0 = z_geo0 + pe

        if self.cross_attn_mode == "bidir":
            z_rgb1 = self.ln_rgb1(z_rgb0 + self.drop(self.xattn_rg(z_rgb0, z_geo0, xyz_q=xyz, xyz_k=xyz)))
            z_geo1 = self.ln_geo1(z_geo0 + self.drop(self.xattn_gr(z_geo0, z_rgb0, xyz_q=xyz, xyz_k=xyz)))
        elif self.cross_attn_mode == "rgb_from_geo":
            z_rgb1 = self.ln_rgb1(z_rgb0 + self.drop(self.xattn_rg(z_rgb0, z_geo0, xyz_q=xyz, xyz_k=xyz)))
            z_geo1 = self.ln_geo1(z_geo0)
        elif self.cross_attn_mode == "geo_from_rgb":
            z_rgb1 = self.ln_rgb1(z_rgb0)
            z_geo1 = self.ln_geo1(z_geo0 + self.drop(self.xattn_gr(z_geo0, z_rgb0, xyz_q=xyz, xyz_k=xyz)))
        else:  # none
            z_rgb1 = self.ln_rgb1(z_rgb0)
            z_geo1 = self.ln_geo1(z_geo0)

        z_rgb2 = self.ln_rgb2(z_rgb1 + self.drop(self.ffn_rgb(z_rgb1)))
        z_geo2 = self.ln_geo2(z_geo1 + self.drop(self.ffn_geo(z_geo1)))

        if self.post_fuse_mode == "gate":
            g1 = torch.sigmoid(self.gate_post(torch.cat([z_rgb2, z_geo2], dim=-1)))
            fused = g1 * z_rgb2 + (1.0 - g1) * z_geo2
        elif self.post_fuse_mode == "avg":
            fused = 0.5 * (z_rgb2 + z_geo2)
        elif self.post_fuse_mode == "rgb":
            fused = z_rgb2
        else:  # geo
            fused = z_geo2

        fused = self.ln_out(fused)
        return fused