# lib/knn/fallback.py
import torch

def _ensure_bnc(t: torch.Tensor) -> torch.Tensor:
    """Make shape (B, N, C). Accepts (B, C, N) too."""
    if t.dim() != 3:
        raise ValueError(f"Expected 3D tensor, got {t.shape}")
    # 如果最后一维像是特征维(3/6)，就认为已是 B,N,C
    if t.size(-1) in (3, 6):
        return t.contiguous()
    # 如果第二维像是特征维(3/6)，把它转到最后
    if t.size(1) in (3, 6):
        return t.transpose(1, 2).contiguous()
    # 兜底：把较小的一维当特征维
    return t if t.size(-1) <= t.size(1) else t.transpose(1, 2).contiguous()

@torch.no_grad()
def knn(x: torch.Tensor, y: torch.Tensor, k: int):
    """
    x: (B,N,C) or (B,C,N)
    y: (B,M,C) or (B,C,M)
    return:
      idx: (B,N,k)  # indices in y for each x
      dist: (B,N,k) # Euclidean distances
    """
    x = _ensure_bnc(x).float()
    y = _ensure_bnc(y).float()
    B, N, C = x.shape
    M = y.shape[1]

    # (x - y)^2 = ||x||^2 + ||y||^2 - 2 x·y
    xx = (x ** 2).sum(dim=-1, keepdim=True)          # (B,N,1)
    yy = (y ** 2).sum(dim=-1).unsqueeze(1)           # (B,1,M)
    # bmm: (B,N,C) @ (B,C,M) -> (B,N,M)
    xy = torch.bmm(x, y.transpose(1, 2))
    dist2 = torch.clamp(xx + yy - 2.0 * xy, min=0.0) # (B,N,M)

    k = int(min(max(1, k), M))  # 强力兜底，避免 topk 边界问题
    dist2, idx = torch.topk(dist2, k, dim=-1, largest=False, sorted=True)
    return idx, dist2.sqrt()
