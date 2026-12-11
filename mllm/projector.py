"""ForensicProjector: nén `patch_last` (16x16 -> 8x8 = 64 tokens) + `cls` (1 token) + 2 token biên học được
(`<start>`, `<end>`) và chiếu sang không gian embedding `llm_dim` của LLM (Qwen3-VL / Qwen3.5).

Ghi chú thiết kế:
- Tại 224x224, CLIP ViT-L/14 có lưới 16x16 -> sau Conv2d(k=2, s=2) ra đúng lưới 8x8 = 64 tokens, khớp 1-1 về mặt
  hình học với lưới 8x8 của Qwen3-VL/Qwen3.5 ở 256px (patch 16, PatchMerger 2x2).
- `start_emb` và `end_emb` đặt trực tiếp trong Projector để KHÔNG cần mở đóng băng ma trận `embed_tokens` khổng lồ
  của LLM; tổng số forensic tokens = 67 (`[start, cls, 64 spatial, end]`).

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

import math

import torch
from torch import nn


class ForensicProjector(nn.Module):
    def __init__(self, in_dim: int = 1024, llm_dim: int = 2048, grid: int = 16,
                 with_mask: bool = False, init_scale: float = 0.5):
        super().__init__()
        if grid % 2 != 0 or grid < 2:
            raise ValueError(f"grid phải là số chẵn >= 2 để gộp 2x2, nhận {grid}")
        self.in_dim = int(in_dim)
        self.llm_dim = int(llm_dim)
        self.grid = int(grid)
        self.out_grid = self.grid // 2
        self.n_spatial = self.out_grid * self.out_grid
        self.n_tokens = 1 + 1 + self.n_spatial + 1  # start + cls + spatial + end (67 cho ViT-L/14 @224)
        self.with_mask = bool(with_mask)

        c_in = self.in_dim + (1 if self.with_mask else 0)
        self.spatial_down = nn.Conv2d(c_in, self.in_dim, kernel_size=2, stride=2)
        self.pos_2d = nn.Parameter(torch.randn(1, self.n_spatial, self.in_dim) * 0.02)
        self.proj = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, self.llm_dim),
            nn.GELU(),
            nn.Linear(self.llm_dim, self.llm_dim),
            nn.LayerNorm(self.llm_dim),
        )
        self.out_scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.start_emb = nn.Parameter(torch.randn(1, 1, self.llm_dim) * 0.02)
        self.end_emb = nn.Parameter(torch.randn(1, 1, self.llm_dim) * 0.02)

    def forward(self, cls: torch.Tensor, patch_last: torch.Tensor,
                mask_prob: torch.Tensor | None = None) -> torch.Tensor:
        """Trả `H_spec` [B, n_tokens, llm_dim] (float32, không bị lượng tử hóa bf16 bên trong projector)."""
        b, n, d = patch_last.shape
        g = math.isqrt(n)
        if g != self.grid or g * g != n:
            raise ValueError(f"patch_last có {n} token, kỳ vọng {self.grid * self.grid} ({self.grid}x{self.grid})")
        if d != self.in_dim:
            raise ValueError(f"chiều patch_last {d} != in_dim {self.in_dim}")

        with torch.autocast(device_type=patch_last.device.type, enabled=False):
            grid_feat = patch_last.float().transpose(1, 2).reshape(b, d, g, g)
            if self.with_mask:
                if mask_prob is None:
                    raise ValueError("ForensicProjector(with_mask=True) cần mask_prob [B, 1, g, g]")
                grid_feat = torch.cat([grid_feat, mask_prob.float()], dim=1)
            p_down = self.spatial_down(grid_feat).flatten(2).transpose(1, 2) + self.pos_2d  # [B, 64, D]
            core = torch.cat([cls.float().unsqueeze(1), p_down], dim=1)  # [B, 65, D]
            projected = self.proj(core) * self.out_scale  # [B, 65, llm_dim]
            start = self.start_emb.expand(b, -1, -1)
            end = self.end_emb.expand(b, -1, -1)
            return torch.cat([start, projected, end], dim=1)  # [B, 67, llm_dim]
