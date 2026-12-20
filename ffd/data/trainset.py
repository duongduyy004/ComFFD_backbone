"""Tập train cố định theo arm. Mỗi epoch đi hết mọi ảnh một lần (việc xáo trộn thuộc train loop).

- `raw`: ảnh raw train.
- `raw_rep`: raw train + mọi ảnh rep của manifest_aug (nhãn 1). Ảnh raw được giữ nguyên: rep là cộng thêm.
- `raw_rep_filt`: như `raw_rep` nhưng rep qua `augfilter.filter_aug` (r >= 0.75, mask_frac_final >= median rep).
Không cân bằng lại. Seam đã bỏ (02/12/2026; xem `ffpp.aug_frames`). rep_blend đã bỏ (20/12/2026).
Ảnh ở kích thước gốc của crop; transform resize về 224.
Trạng thái: chưa chạy thử trên dữ liệu thật.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .. import io_utils
from ..config import ARMS, AUG_ARMS, FILTER_ARMS
from ..guards import LeakageError, allow_read
from . import ffpp
from .augfilter import filter_aug
from .transforms import SIZE, to_size, train_transform


class TrainList(Dataset):
    """items: path, label, source ∈ {raw, rep}, video_id. Phần tử i -> {image, label, source, jpeg, target, weight}.
    `aug_stats`: số rep đã dùng (arm lọc thêm tau_m, số rep trước/sau lọc); rỗng ở arm raw.
    `n_raw`: số ảnh raw train (dùng khi `match_raw_steps=True` để khớp bước/epoch với arm raw)."""

    def __init__(self, data_root, arm: str, seed: int, p_jpeg: float, jpeg_q: int, rep_label: float = 1.0,
                 strong_aug: bool = False, with_mask: bool = False, mask_grid: int = 16,
                 rep_label_min: float | None = None, rep_label_area: float = 0.10):
        if arm not in ARMS:
            raise ValueError(f"arm phải thuộc {ARMS}, nhận {arm!r}")
        allow_read("train", "ffpp_train")
        raw = ffpp.frames(data_root, "ffpp", "train")
        self.n_raw = int(len(raw))
        parts = [pd.DataFrame({"path": raw.path, "label": raw.label.astype(int), "source": "raw",
                               "video_id": raw.video_id})]
        self.aug_stats: dict = {}
        mpaths = [np.full(len(raw), None, dtype=object)]
        tgt = [raw.label.to_numpy(float)]  # nhãn huấn luyện (mềm) và trọng số mẫu; `label` giữ nhãn cứng để log/metric
        wts = [np.ones(len(raw))]
        if arm in AUG_ARMS:
            allow_read("train", "ffpp_aug")
            aug = ffpp.aug_frames(data_root)
            bad = sorted(set(aug.tid) - set(raw.tid.astype(str)))
            if bad:
                raise LeakageError(f"manifest_aug có tid không thuộc train (ví dụ {bad[0]!r})")
            self.aug_stats["n_rep"] = int((aug.kind == "rep").sum())
            if arm in FILTER_ARMS:
                aug, fs = filter_aug(aug)
                self.aug_stats.update(fs)
                self.aug_stats["n_rep"] = fs["n_rep_kept"]
            if rep_label_min is None:
                rep_t = np.full(len(aug), float(rep_label), dtype=float)
            else:
                if aug["mask_frac_final"].isna().any():
                    raise ValueError("manifest_aug: mask_frac_final có NaN khi dùng rep_label_min")
                scale = np.clip(aug["mask_frac_final"].to_numpy(float) / float(rep_label_area), 0.0, 1.0)
                rep_t = float(rep_label_min) + (float(rep_label) - float(rep_label_min)) * scale
            tgt.append(np.where(aug.kind.to_numpy(str) == "rep", rep_t, aug.label.to_numpy(float)))
            wts.append(np.ones(len(aug)))
            mpaths.append(aug.mask_path.map(str).to_numpy(dtype=object))
            parts.append(pd.DataFrame({"path": aug.path, "label": aug.label.astype(int), "source": aug.kind,
                                       "video_id": aug.video_id}))
        self.items = pd.concat(parts, ignore_index=True)
        self.arm = arm
        self.seed, self.p_jpeg, self.jpeg_q, self.epoch = seed, p_jpeg, jpeg_q, 0
        self.rep_label, self.strong_aug = float(rep_label), bool(strong_aug)
        # Arm 3: GT mask patch. Chỉ đọc mask khi with_mask (arm 0-2 không tốn I/O); mask_path = PNG 0-255 của rep.
        self.with_mask, self.mask_grid = bool(with_mask), int(mask_grid)
        self._mask_paths = (list(np.concatenate(mpaths)) if self.with_mask else None)
        # nhãn huấn luyện (mềm) và trọng số mẫu; `label` giữ nhãn cứng để log/metric
        self._target, self._weight = np.concatenate(tgt), np.concatenate(wts)
        self.weighted = bool((self._weight != 1.0).any())
        self._paths = list(self.items.path)
        self._labels = self.items.label.to_numpy(float)
        self._sources = self.items.source.astype(str).tolist()

    def set_epoch(self, e: int) -> None:
        self.epoch = int(e)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key) -> dict:
        """key = i (dùng self.epoch), (epoch, i) từ `train.EpochBatchSampler` hoặc (epoch, i, occ) từ
        `train.BalancedEpochBatchSampler` (worker sống lâu không thấy set_epoch của tiến trình chính, nên epoch đi
        kèm chỉ số). Cùng key -> cùng ảnh. occ = số lần i đã bị bốc trước đó trong epoch: occ > 0 đổi seed augment
        để ảnh lặp trong một epoch không có tham số augment giống nhau; occ = 0 giữ seed như (epoch, i)."""
        occ = 0
        if isinstance(key, tuple):
            epoch, i, *rest = key
            occ = rest[0] if rest else 0
        else:
            epoch, i = self.epoch, key
        parts = (str(self.seed), str(epoch), str(i)) + ((str(occ),) if occ else ())
        rng = np.random.default_rng(io_utils.item_seed(*parts))
        x, jpg, flipped = train_transform(io_utils.read_image(self._paths[i]), rng, self.p_jpeg, self.jpeg_q,
                                    strong=self.strong_aug)
        lab, src = float(self._labels[i]), self._sources[i]
        out = {"image": x, "label": lab, "source": src, "jpeg": jpg,
               "target": float(self._target[i]), "weight": float(self._weight[i])}
        if self.with_mask:
            out["mask"], out["mask_w"] = self._mask(i, lab, src, flipped)
        return out

    def _mask(self, i: int, label: float, source: str, flipped: bool):
        """(mask [g, g] float32, mask_w): real -> (zeros, 1); rep -> (AvgPool của mask mềm resize 224, lật như ảnh, 1);
        fake FF++ -> (zeros, 0: không có mask, bị loại khỏi loss mask)."""
        g = self.mask_grid
        if source != "rep":
            return torch.zeros(g, g), (1.0 if int(label) == 0 else 0.0)
        m = to_size(io_utils.read_image(self._mask_paths[i])[:, :, 0]).astype(np.float32) / 255.0
        if flipped:
            m = m[:, ::-1]
        t = torch.from_numpy(np.ascontiguousarray(m))[None, None]
        return torch.nn.functional.avg_pool2d(t, SIZE // g)[0, 0], 1.0
