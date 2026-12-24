"""Specialist đóng băng bọc `ffd.model.Detector` (nạp từ run `raw_rep_filt/best.pt` + `run_info.json`).

Quy ước an toàn:
- Toàn bộ tham số đóng băng (`requires_grad=False`) và luôn giữ ở chế độ `eval()` ngay cả khi mô hình cha gọi `.train()`.
- Không dùng `head` (BinaryHead) trong fusion để tránh đường tắt copy điểm specialist; chỉ trả `cls` và `patch_last`
  (kèm `mask_prob` nếu `use_mask_channel=True` và checkpoint có `mask_head`).

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import torch
from torch import nn

from ffd.backbone import cast_frozen_bf16
from ffd.evaluate import _cfg_from_info
from ffd.model import Detector


class FrozenSpecialist(nn.Module):
    def __init__(self, run_dir: Path | None = None, *, use_mask_channel: bool = False,
                 tap_layers: tuple[int, ...] = (),
                 detector: Detector | None = None, vision_config=None, data_root=None,
                 device=None, bf16_on_cuda: bool = True):
        """Dựng từ `run_dir` (chứa `run_info.json` + `best.pt`) hoặc trực tiếp từ `detector` (cho unit test)."""
        super().__init__()
        self.use_mask_channel = bool(use_mask_channel)
        self.tap_layers = tuple(int(l) for l in tap_layers)
        self.provenance: dict = {}

        if detector is not None:
            det = detector
            if self.tap_layers:
                bad = [l for l in self.tap_layers if not 1 <= l <= det.trunk.num_layers]
                if bad:
                    raise ValueError(f"tap_layers ngoài [1, {det.trunk.num_layers}]: {bad}")
                det.trunk.tap_layers = self.tap_layers
            self.provenance = {
                "source": "injected",
                "model_commit": det.trunk.commit,
                "specialist_tap_layers": list(self.tap_layers),
            }
        else:
            if run_dir is None:
                raise ValueError("Cần truyền `run_dir` hoặc `detector`")
            run_dir = Path(run_dir)
            for name in ("run_info.json", "best.pt"):
                if not (run_dir / name).exists():
                    raise FileNotFoundError(f"Thiếu {name} trong specialist_run: {run_dir}")
            info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
            cfg = _cfg_from_info(info, data_root=data_root)
            if self.tap_layers:
                cfg = dataclasses.replace(cfg, tap_layers=self.tap_layers)
            torch.manual_seed(cfg.seed)
            det = Detector(cfg, vision_config=vision_config)
            if vision_config is None and info.get("model_commit") and det.trunk.commit != info.get("model_commit"):
                raise ValueError(
                    f"commit specialist khác lúc train ({info.get('model_commit')} != {det.trunk.commit})"
                )
            ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
            det.load_trainable(ck["trainable"])
            self.provenance = {
                "specialist_run": str(run_dir),
                "specialist_config_hash": info.get("config_hash"),
                "specialist_model_commit": det.trunk.commit,
                "specialist_best_epoch": int(ck.get("epoch", -1)),
                "specialist_arm": cfg.arm,
                "specialist_mask_loss": bool(cfg.mask_loss),
                "specialist_tap_layers": list(self.tap_layers),
            }

        if self.use_mask_channel and not hasattr(det, "mask_head"):
            raise ValueError("use_mask_channel=True nhưng specialist checkpoint không có mask_head")

        for p in det.parameters():
            p.requires_grad_(False)
        det.eval()
        if device is not None:
            det = det.to(device)

        self.detector = det
        if device is not None and bf16_on_cuda and torch.device(device).type == "cuda":
            self.cast_bf16()
        self.dim = int(det.trunk.dim)
        self.grid = int(det.trunk.grid)

    def train(self, mode: bool = True):
        """Giữ specialist luôn ở chế độ `eval()` kể cả khi mô hình cha chuyển sang `train()`."""
        super().train(False)
        self.detector.eval()
        return self

    def cast_bf16(self) -> int:
        """Ép bf16 trọng số đóng băng, TRỪ head phân loại: head tính ở fp32 (xem `BinaryHead`), nên phải giữ nguyên trọng số
        để chạy được và để logit không bị lượng tử hóa bf16."""
        return sum(cast_frozen_bf16(m) for k, m in self.detector.named_children() if k != "head")

    def cast_bf16_if_cuda(self) -> int:
        dev = next(self.detector.parameters()).device
        if dev.type == "cuda":
            return self.cast_bf16()
        return 0

    @torch.no_grad()
    def forward(self, x_rgb: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        """x_rgb: [B, 3, 224, 224] RGB thang [0, 1]. Trả dict {cls, patch_last, mask_prob, patch_layers}."""
        dev = x_rgb.device
        with torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else _null_ctx():
            out = self.detector.trunk(x_rgb)
            mask_prob = None
            if self.use_mask_channel:
                mask_prob = torch.sigmoid(self.detector.mask_head(out["patch_last"])).unsqueeze(1)
        patch_layers = (
            [out["patch"][l].detach().float() for l in self.tap_layers] if self.tap_layers else None
        )
        return {
            "cls": out["cls"].detach().float(),
            "patch_last": out["patch_last"].detach().float(),
            "mask_prob": None if mask_prob is None else mask_prob.detach().float(),
            "patch_layers": patch_layers,
        }


class _null_ctx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
