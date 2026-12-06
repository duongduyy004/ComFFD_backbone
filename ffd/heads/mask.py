"""Đầu mask phụ trên patch token cuối (Arm 3, 06/12/2026): Conv2d(D,256,1) -> GELU -> Conv2d(256,1,1) trên lưới
g x g (g = sqrt(N patch)). Chỉ dùng lúc train (Detector không gọi ở eval). Trạng thái: chưa chạy thử trên GPU."""
import math

import torch
import torch.nn.functional as F
from torch import nn


class MaskHead(nn.Module):
    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(dim, hidden, 1), nn.GELU(), nn.Conv2d(hidden, 1, 1))

    def forward(self, patch_last: torch.Tensor) -> torch.Tensor:
        """patch_last [B, N, D] -> logit [B, g, g]."""
        b, n, d = patch_last.shape
        g = math.isqrt(n)
        if g * g != n:
            raise ValueError(f"Số patch {n} không phải số chính phương")
        x = patch_last.transpose(1, 2).reshape(b, d, g, g)
        with torch.autocast(device_type=x.device.type, enabled=False):  # logit fp32 như head phân loại
            return self.net(x.float()).squeeze(1)


def mask_loss(logit: torch.Tensor, gt: torch.Tensor, w: torch.Tensor, lam: float, eps: float = 1.0) -> torch.Tensor:
    """lam * (BCEWithLogits + Dice) trên các mẫu có w > 0. BCE trung bình trên mẫu được chọn; Dice tính MỘT lần cho
    cả batch (micro): 1 - (2 Σ p·g + eps) / (Σ p + Σ g + eps) cộng trên mọi mẫu w > 0, vì Dice theo từng mẫu suy biến
    với ảnh real (g = 0). Không mẫu nào w > 0 -> 0 (vẫn nối với đồ thị để backward không lỗi)."""
    sel = w > 0
    if not bool(sel.any()):
        return logit.float().sum() * 0.0
    z, g = logit[sel].float(), gt[sel].float()
    p = torch.sigmoid(z)
    bce = F.binary_cross_entropy_with_logits(z, g)
    dice = 1.0 - (2.0 * (p * g).sum() + eps) / (p.sum() + g.sum() + eps)
    return lam * (bce + dice)
