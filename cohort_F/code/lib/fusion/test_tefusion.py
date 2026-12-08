
# Minimal runtime test for TEFusion (no training), ensuring shapes line up.
import torch
from te_fusion import TEFusion

B, N, C_rgb, C_geo = 2, 500, 64, 64
x_rgb = torch.randn(B, N, C_rgb)
x_geo = torch.randn(B, N, C_geo)
xyz   = torch.randn(B, N, 3)

x_cat = torch.cat([x_rgb, x_geo], dim=-1)  # [B,N,128]

te = TEFusion(in_ch=128, d_model=256, n_heads=8, n_layers=2, dropout=0.0, use_pcpe=True)
with torch.no_grad():
    z = te(x_cat, xyz)  # [B,N,256]
print("OK ->", z.shape)
