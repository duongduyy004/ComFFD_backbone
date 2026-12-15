"""ForensicProjector: chiếu `cls` + `patch` (mặc định giữ nguyên lưới `16x16 = 256` tokens, không nén Conv2d;
tùy chọn `downsample=True` nén `2x2 -> 8x8`) + 2 token biên (`<start>`, `<end>`) sang không gian `llm_dim`.

Hỗ trợ:
- `n_layers > 1` (`tap_layers`, vd `(12, 18, 24)`): Per-Layer LayerNorm + Softmax Weighted Sum (init `[0, ..., 2.0]`).
- `layer_scale=True` (cho `PA-F2` `residual`): tách `global_scale` (0.5) cho `cls` và vector `spatial_scale` [1, 1, llm_dim]
  (khởi tạo `init_scale`, vd 0.1) cho 256 spatial tokens.

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class ForensicProjector(nn.Module):
    def __init__(
        self,
        in_dim: int = 1024,
        llm_dim: int = 2560,
        grid: int = 16,
        with_mask: bool = False,
        init_scale: float = 0.5,
        downsample: bool = False,
        n_layers: int = 1,
        layer_scale: bool = False,
        use_pos_2d: bool = False,
    ):
        super().__init__()
        if grid < 2 or (downsample and grid % 2 != 0):
            raise ValueError(f"grid không hợp lệ cho downsample={downsample}: {grid}")
        if n_layers < 1:
            raise ValueError(f"n_layers phải >= 1, nhận {n_layers}")
        self.in_dim = int(in_dim)
        self.llm_dim = int(llm_dim)
        self.grid = int(grid)
        self.downsample = bool(downsample)
        self.out_grid = (self.grid // 2) if self.downsample else self.grid
        self.n_spatial = self.out_grid * self.out_grid
        self.n_global = 3  # start + cls + end
        self.n_tokens = self.n_global + self.n_spatial  # 259 (16x16) hoặc 67 (8x8)
        self.with_mask = bool(with_mask)
        self.n_layers = int(n_layers)
        self.layer_scale = bool(layer_scale)

        if self.n_layers > 1:
            self.layer_norms = nn.ModuleList([nn.LayerNorm(self.in_dim) for _ in range(self.n_layers)])
            init_logits = torch.zeros(self.n_layers)
            init_logits[-1] = 2.0
            self.layer_logits = nn.Parameter(init_logits)
        else:
            self.layer_norms = None
            self.layer_logits = None

        c_in = self.in_dim + (1 if self.with_mask else 0)
        if self.downsample:
            self.spatial_down = nn.Conv2d(c_in, self.in_dim, kernel_size=2, stride=2)
            self.mask_fuse = None
        else:
            self.spatial_down = None
            self.mask_fuse = nn.Linear(c_in, self.in_dim) if self.with_mask else None

        self.pos_2d = nn.Parameter(torch.randn(1, self.n_spatial, self.in_dim) * 0.02) if use_pos_2d else None
        self.proj = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, self.llm_dim),
            nn.GELU(),
            nn.Linear(self.llm_dim, self.llm_dim),
            nn.LayerNorm(self.llm_dim),
        )
        if self.layer_scale:
            self.spatial_scale = nn.Parameter(torch.full((1, 1, self.llm_dim), float(init_scale)))
            self.global_scale = nn.Parameter(torch.tensor(0.5))
            self.out_scale = self.spatial_scale  # alias tiện cho kiểm tra / scale
        else:
            self.out_scale = nn.Parameter(torch.tensor(float(init_scale)))
            self.spatial_scale = None
            self.global_scale = None
        self.start_emb = nn.Parameter(torch.randn(1, 1, self.llm_dim) * 0.02)
        self.end_emb = nn.Parameter(torch.randn(1, 1, self.llm_dim) * 0.02)

    @staticmethod
    def split_tokens(h_spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Tách `[start, cls, spatial_0..N-1, end]` -> `(global_3 [B, 3, d_L], spatial_N [B, N, d_L])`."""
        global_3 = torch.cat([h_spec[:, :2, :], h_spec[:, -1:, :]], dim=1)
        spatial_n = h_spec[:, 2:-1, :]
        return global_3, spatial_n

    def _fuse_patch_layers(
        self, patch_last: torch.Tensor, patch_layers: list[torch.Tensor] | None
    ) -> torch.Tensor:
        if patch_layers is None:
            return patch_last.float()
        if self.n_layers == 1:
            # Một tap duy nhất (vd `tap_layers=(12,)`): dùng đúng tầng đó, không âm thầm rơi về tầng cuối.
            if len(patch_layers) != 1:
                raise ValueError(f"Kỳ vọng 1 tầng patch, nhận {len(patch_layers)}")
            return patch_layers[0].float()
        if len(patch_layers) != self.n_layers:
            raise ValueError(f"Kỳ vọng {self.n_layers} tầng patch, nhận {len(patch_layers)}")
        weights = F.softmax(self.layer_logits.float(), dim=0)
        acc = torch.zeros_like(patch_layers[0], dtype=torch.float32)
        for i, (ln, feat) in enumerate(zip(self.layer_norms, patch_layers)):
            acc = acc + weights[i] * ln(feat.float())
        return acc

    def forward(
        self,
        cls: torch.Tensor,
        patch_last: torch.Tensor,
        mask_prob: torch.Tensor | None = None,
        patch_layers: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Trả `H_spec` [B, n_tokens, llm_dim] theo thứ tự `[start, cls, spatial_0..N-1, end]` (float32)."""
        b, n, d = patch_last.shape
        g = math.isqrt(n)
        if g != self.grid or g * g != n:
            raise ValueError(f"patch_last có {n} token, kỳ vọng {self.grid * self.grid} ({self.grid}x{self.grid})")
        if d != self.in_dim:
            raise ValueError(f"chiều patch_last {d} != in_dim {self.in_dim}")

        with torch.autocast(device_type=patch_last.device.type, enabled=False):
            p_feat = self._fuse_patch_layers(patch_last, patch_layers)
            if self.downsample:
                grid_feat = p_feat.transpose(1, 2).reshape(b, d, g, g)
                if self.with_mask:
                    if mask_prob is None:
                        raise ValueError("ForensicProjector(with_mask=True) cần mask_prob [B, 1, g, g]")
                    grid_feat = torch.cat([grid_feat, mask_prob.float()], dim=1)
                spatial = self.spatial_down(grid_feat).flatten(2).transpose(1, 2)
            else:
                spatial = p_feat
                if self.with_mask:
                    if mask_prob is None:
                        raise ValueError("ForensicProjector(with_mask=True) cần mask_prob [B, 1, g, g]")
                    m_flat = mask_prob.float().flatten(2).transpose(1, 2)  # [B, N, 1]
                    spatial = self.mask_fuse(torch.cat([spatial, m_flat], dim=-1))

            if self.pos_2d is not None:
                spatial = spatial + self.pos_2d

            core = torch.cat([cls.float().unsqueeze(1), spatial], dim=1)  # [B, 1 + n_spatial, D]
            projected = self.proj(core)
            if self.layer_scale:
                p_cls = projected[:, :1, :] * self.global_scale
                p_spa = projected[:, 1:, :] * self.spatial_scale
                projected = torch.cat([p_cls, p_spa], dim=1)
            else:
                projected = projected * self.out_scale

            start = self.start_emb.expand(b, -1, -1)
            end = self.end_emb.expand(b, -1, -1)
            return torch.cat([start, projected, end], dim=1)  # [B, n_global + n_spatial, llm_dim]
