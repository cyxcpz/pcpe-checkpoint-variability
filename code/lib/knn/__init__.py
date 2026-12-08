# lib/knn/__init__.py
import torch

# --- layout helper: make (B,N,C) ---
def _ensure_bnc(t: torch.Tensor) -> torch.Tensor:
    if t.dim() != 3:
        raise ValueError(f"Expected 3D tensor, got {t.shape}")
    if t.size(-1) in (3, 6):
        return t.contiguous()
    if t.size(1) in (3, 6):
        return t.transpose(1, 2).contiguous()
    return t if t.size(-1) <= t.size(1) else t.transpose(1, 2).contiguous()

# --- pick CUDA ext if available, else fallback ---
try:
    from . import knn_pytorch as _cuda_ext  # 原生扩展
    _has_cuda_ext = True
except Exception as _e:
    _has_cuda_ext = False
    from .fallback import knn as _fb_knn     # 纯 PyTorch 兜底
    print("[KNN] CUDA 扩展不可用，已切换到 PyTorch 兜底实现:", _e)

def knn(x: torch.Tensor, y: torch.Tensor, k: int):
    x = _ensure_bnc(x).float()
    y = _ensure_bnc(y).float()
    if _has_cuda_ext:
        try:
            return _cuda_ext.knn(x, y, int(k))
        except Exception:
            # 若原生扩展签名或布局不合，回退
            return _fb_knn(x, y, int(k))
    else:
        return _fb_knn(x, y, int(k))

class KNearestNeighbor(torch.nn.Module):
    def __init__(self, k: int = 1):
        super().__init__()
        self.k = int(k)
    def forward(self, x, y):
        idx, _ = knn(x, y, self.k)  # 我们的 knn() 是 0 基
        idx = idx + 1               # 变成 1 基以匹配原始代码
        return idx.squeeze(-1) if self.k == 1 else idx


__all__ = ["knn", "KNearestNeighbor"]
