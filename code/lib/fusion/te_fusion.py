
import math
from typing import Optional
import torch
import torch.nn as nn

__all__ = ["TEFusion", "PCPositionalEncoding", "normalize_points_unit_sphere"]

def normalize_points_unit_sphere(pts: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Normalize 3D points to a unit sphere per batch.
    Args:
        pts: [B, N, 3]
    Returns:
        [B, N, 3] centered and scaled to unit sphere (per-batch)
    """
    center = pts.mean(dim=1, keepdim=True)              # [B,1,3]
    pts_c  = pts - center                               # [B,N,3]
    # radius per-batch = max Euclidean norm over points
    r = torch.sqrt((pts_c ** 2).sum(dim=-1, keepdim=True))  # [B,N,1]
    r_max, _ = r.max(dim=1, keepdim=True)                   # [B,1,1]
    radius = r_max.clamp_min(eps)
    return pts_c / radius


class PCPositionalEncoding(nn.Module):
    """
    Point-Cloud positional encoding: projects normalized xyz to d_model and adds Fourier features.
    NOTE: if fourier_dim=F, we use sin/cos for each of the 3 axes -> 3*F for sin and 3*F for cos.
          So input dim to the final linear is 3 + 6*F.
    """
    def __init__(self, d_model: int, use_fourier: bool = True, fourier_dim: int = 12):
        super().__init__()
        self.use_fourier = use_fourier
        self.fourier_dim = int(fourier_dim)
        in_ch = 3 + (6 * self.fourier_dim if use_fourier else 0)
        self.proj = nn.Linear(in_ch, d_model)

        if use_fourier:
            # Fixed Fourier frequencies (log-spaced)
            b = torch.logspace(math.log10(1.0), math.log10(64.0), steps=self.fourier_dim)
            self.register_buffer("freqs", b, persistent=False)

    def forward(self, xyz_unit: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz_unit: [B,N,3] points already normalized to a unit sphere.
        Returns:
            pe: [B,N,d_model]
        """
        if self.use_fourier:
            B, N, _ = xyz_unit.shape
            # [B,N,3,1] * [F] -> [B,N,3,F]
            angles = xyz_unit.unsqueeze(-1) * self.freqs
            sin = torch.sin(angles).reshape(B, N, -1)    # [B,N,3*F]
            cos = torch.cos(angles).reshape(B, N, -1)    # [B,N,3*F]
            feats = torch.cat([xyz_unit, sin, cos], dim=-1)  # [B,N,3+6F]
        else:
            feats = xyz_unit
        return self.proj(feats)


class TEFusion(nn.Module):
    """
    Transformer-Encoder based fusion to replace DF's Concat+MLP.
    Input tokens are concatenated RGB/geometry features per point.
    Optional positional encoding from point-cloud coordinates.

    Args:
        in_ch:    input feature dim after concat [x_rgb; x_geo]
        d_model:  transformer model width
        n_heads:  number of attention heads
        n_layers: number of encoder layers
        ff_ratio: MLP expansion ratio in Transformer block
        dropout:  dropout in the encoder layer
        use_pcpe: whether to add point-cloud positional encoding
        pcpe_fourier: use Fourier features in PC-PE
    """
    def __init__(
        self,
        in_ch: int = 128,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        ff_ratio: int = 4,
        dropout: float = 0.0,
        use_pcpe: bool = True,
        pcpe_fourier: bool = True,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(in_ch, d_model)

        # Old/new PyTorch compatibility
        self._batch_first = True
        try:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=ff_ratio * d_model,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
        except TypeError:
            try:
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=ff_ratio * d_model,
                    dropout=dropout,
                    batch_first=True,
                    activation="relu",
                )
            except TypeError:
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=ff_ratio * d_model,
                    dropout=dropout,
                    activation="relu",
                )
                self._batch_first = False

        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        self.use_pcpe = use_pcpe
        if use_pcpe:
            self.pcpe = PCPositionalEncoding(d_model, use_fourier=pcpe_fourier)
        else:
            self.pcpe = None

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x_cat: torch.Tensor,                          # [B,N,in_ch]
        xyz: Optional[torch.Tensor] = None,           # [B,N,3]
        key_padding_mask: Optional[torch.Tensor] = None,  # [B,N] True=pad
    ) -> torch.Tensor:
        # project
        z = self.proj(x_cat)                          # [B,N,C]

        # PC-PE
        if self.use_pcpe and (xyz is not None):
            xyz_unit = normalize_points_unit_sphere(xyz)  # [B,N,3]
            pe = self.pcpe(xyz_unit)                      # [B,N,C]
            z = z + pe

        z = self.dropout(z)

        # Encoder (old/new versions)
        if self._batch_first:
            z = self.encoder(z, src_key_padding_mask=key_padding_mask)   # [B,N,C]
        else:
            z = z.transpose(0, 1)                                        # [N,B,C]
            z = self.encoder(z, src_key_padding_mask=key_padding_mask)   # [N,B,C]
            z = z.transpose(0, 1)                                        # [B,N,C]
        return z