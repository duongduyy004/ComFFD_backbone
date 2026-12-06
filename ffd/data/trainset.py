"""Tập train cố định theo arm. Mỗi epoch đi hết mọi ảnh một lần (việc xáo trộn thuộc train loop).

- `raw`: ảnh raw train.
- `raw_rep`: raw train + mọi ảnh rep của manifest_aug (nhãn 1). Ảnh raw được giữ nguyên: rep là cộng thêm.
- `raw_rep_filt`: như `raw_rep` nhưng rep qua `augfilter.filter_aug` (r >= 0.75, mask_frac_final >= median rep).
Không cân bằng lại. Seam đã bỏ (02/12/2026; xem `ffpp.aug_frames`).
Ảnh ở kích thước gốc của crop; transform resize về 224.
Trạng thái: chưa chạy thử trên dữ liệu thật.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from .. import io_utils
from ..config import ARMS, AUG_ARMS, FILTER_ARMS
from ..guards import LeakageError, allow_read
from . import ffpp
from .augfilter import filter_aug
from .transforms import train_transform


class TrainList(Dataset):
    """items: path, label, source ∈ {raw, rep}, video_id. Phần tử i -> {image, label, source, jpeg, target, weight}.
    `aug_stats`: số rep đã dùng (arm lọc thêm tau_m, số rep trước/sau lọc); rỗng ở arm raw."""

    def __init__(self, data_root, arm: str, seed: int, p_jpeg: float, jpeg_q: int, rep_label: float = 1.0,
                 strong_aug: bool = False):
        if arm not in ARMS:
            raise ValueError(f"arm phải thuộc {ARMS}, nhận {arm!r}")
        allow_read("train", "ffpp_train")
        raw = ffpp.frames(data_root, "ffpp", "train")
        parts = [pd.DataFrame({"path": raw.path, "label": raw.label.astype(int), "source": "raw",
                               "video_id": raw.video_id})]
        self.aug_stats: dict = {}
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
            parts.append(pd.DataFrame({"path": aug.path, "label": aug.label.astype(int), "source": aug.kind,
                                       "video_id": aug.video_id}))
        self.items = pd.concat(parts, ignore_index=True)
        self.arm = arm
        self.seed, self.p_jpeg, self.jpeg_q, self.epoch = seed, p_jpeg, jpeg_q, 0
        self.rep_label, self.strong_aug = float(rep_label), bool(strong_aug)
        # nhãn huấn luyện (mềm) và trọng số mẫu; `label` giữ nhãn cứng để log/metric
        self._target = np.where(self.items.source.to_numpy(str) == "rep", self.rep_label,
                                self.items.label.to_numpy(float))
        self._weight = np.ones(len(self.items))
        self.weighted = bool((self._weight != 1.0).any())
        self._paths = list(self.items.path)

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
        x, jpg, _ = train_transform(io_utils.read_image(self._paths[i]), rng, self.p_jpeg, self.jpeg_q,
                                    strong=self.strong_aug)
        row = self.items.iloc[i]
        return {"image": x, "label": float(row.label), "source": str(row.source), "jpeg": jpg,
                "target": float(self._target[i]), "weight": float(self._weight[i])}
