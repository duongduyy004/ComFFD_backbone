"""Detector = LoraTrunk (backbone theo config) + head. Tham số huấn luyện: LoRA (peft "lora") hoặc LayerNorm
(peft "ln"), cộng head. `feat_norm`: chuẩn hóa L2 CLS trước head (Yermakov và cs., arXiv 2503.19683, mục 3.5).

Trạng thái: chưa chạy thử.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import LoraTrunk
from .heads import build_head
from .heads.mask import MaskHead


class Detector(nn.Module):
    def __init__(self, cfg, vision_config=None):
        super().__init__()
        self.cfg = cfg
        self.trunk = LoraTrunk(cfg.model_name, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout,
                               cfg.lora_targets, cfg.tap_layers, cfg.grad_checkpointing,
                               vision_config=vision_config, model_revision=cfg.model_revision,
                               model_class=cfg.model_class, image_mean=cfg.image_mean, image_std=cfg.image_std,
                               peft=cfg.peft)
        self.head = build_head(cfg.head, self.trunk.dim)  # dim lấy từ hidden_size, không hardcode
        self.feat_norm = bool(cfg.feat_norm)
        self._stress_gens: dict = {}
        self._stress_seed = None
        if cfg.mask_loss:  # Arm 3: đầu mask phụ, chỉ chạy lúc train
            self.mask_head = MaskHead(self.trunk.dim)
        ln = {f"trunk.{n}" for n in self.trunk.ln_param_names()}
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        other = sorted(n for n in names if not ("lora_" in n or n in ln or n.startswith(("head.", "mask_head."))))
        if other:  # chỉ LoRA / LayerNorm (tùy peft) và head được train
            raise AssertionError(f"tham số train ngoài dự kiến: {other[:5]}")
        if cfg.peft == "ln" and any("lora_" in n for n in names):
            raise AssertionError("peft='ln' nhưng còn tham số LoRA")
        if cfg.peft == "lora+ln" and not (any("lora_" in n for n in names) and ln <= names and ln):
            raise AssertionError("peft='lora+ln' phải train cả LoRA lẫn LayerNorm")

    def no_decay_names(self) -> set:
        """Tham số không weight decay: LayerNorm khi LN-tuning (decay kéo gain về 0). LoRA và head giữ như cũ."""
        return {f"trunk.{n}" for n in self.trunk.ln_param_names()}

    def _stress_generator(self, device):
        """Generator nhiễu của Patch Stress, dựng từ thiết bị của đầu vào và dùng lại. Dựng lần đầu với seed
        cfg.seed + 1; train gọi `seed_stress` trước mỗi batch để chuỗi nhiễu phụ thuộc (seed, epoch, bước), không phụ
        thuộc lịch sử generator (resume cho đúng nhiễu như run liền mạch)."""
        device = torch.device(device)
        g = self._stress_gens.get(device.type)
        if g is None or g.device != device:
            g = torch.Generator(device=device)
            g.manual_seed(int(self.cfg.seed) + 1)
            self._stress_gens[device.type] = g
        return g

    def seed_stress(self, seed: int | None) -> None:
        """Đặt seed cho nhiễu Patch Stress của batch kế tiếp (None: để generator chạy tiếp)."""
        self._stress_seed = None if seed is None else int(seed)

    def forward(self, x, stress_mask=None):
        """Dict của head phân loại ("logit"); thêm "mask_logit" [B, g, g] khi cfg.mask_loss và đang ở chế độ train.
        `stress_mask` [B] bool (Arm 4): hàng True bị Selective Patch Stress; bỏ qua ở eval và khi None."""
        if stress_mask is not None and self.training:
            g = self._stress_generator(x.device)
            if self._stress_seed is not None:
                g.manual_seed(self._stress_seed)
            out = self.trunk.forward_stress(x, stress_mask, self.cfg.stress_k, g)
        else:
            out = self.trunk(x)
        patch_last = out["patch_last"]
        if self.feat_norm:
            out = {**out, "cls": F.normalize(out["cls"].float(), dim=-1)}
        pred = self.head(out)
        if self.cfg.mask_loss and self.training:
            pred["mask_logit"] = self.mask_head(patch_last)
        return pred

    def trainable_state_dict(self):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().clone() for k, v in self.state_dict().items() if k in names}

    def load_trainable(self, sd):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        expected = {n for n, p in self.named_parameters() if p.requires_grad}
        if expected - set(sd) or set(sd) - set(self.state_dict()):
            raise KeyError(f"state không khớp: thiếu {sorted(expected - set(sd))[:3]}, thừa {sorted(set(sd) - set(self.state_dict()))[:3]}")
