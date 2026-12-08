"""Head nhị phân real/fake trên CLS.

Head tính ở fp32 (tắt autocast cho riêng head, CLS ép .float()) nên logit trả về luôn float32, không bị lượng
tử hóa bf16 khi trunk chạy dưới autocast. Trạng thái: chưa chạy thử."""
import torch
import torch.nn.functional as F
from torch import nn

from . import register_head


@register_head("binary")
class BinaryHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, 1)

    def forward(self, out):
        cls = out["cls"]
        with torch.autocast(device_type=cls.device.type, enabled=False):
            return {"logit": self.fc(cls.float()).squeeze(-1)}

    def compute_loss(self, pred, targets):
        """Trả tensor loss không đồng bộ GPU->CPU (dùng trong vòng train nóng)."""
        y = targets["L0"].to(pred["logit"].dtype)  # có thể là nhãn mềm (Arm 1: rep 0.9)
        w = targets.get("W")
        if w is None:
            return F.binary_cross_entropy_with_logits(pred["logit"], y)
        # trung bình có trọng số theo mẫu: sum(w * bce) / sum(w)
        w = w.to(pred["logit"].dtype)
        return (w * F.binary_cross_entropy_with_logits(pred["logit"], y, reduction="none")).sum() / w.sum()

    def loss(self, pred, targets):
        l = self.compute_loss(pred, targets)
        return l, {"bce": float(l.detach())}


_ORIG_BINARY_LOSS = BinaryHead.loss
