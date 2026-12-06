"""Tập train cố định theo arm. Mỗi epoch đi hết mọi ảnh một lần (việc xáo trộn thuộc train loop).

- `raw`: ảnh raw train.
- `raw_rep`: raw train + mọi ảnh rep của manifest_aug (nhãn 1). Ảnh raw được giữ nguyên: rep là cộng thêm.
- `raw_rep_filt`: như `raw_rep` nhưng rep qua `augfilter.filter_aug` (r >= 0.75, mask_frac_final >= median rep).
  Với `aug_manifest="manifest_aug_blend"` (Arm 2): rep đọc từ manifest rep_blend (đã lọc ở builder, nhãn/trọng số mềm).
Không cân bằng lại. Seam đã bỏ (02/12/2026; xem `ffpp.aug_frames`).
Ảnh ở kích thước gốc của crop; transform resize về 224.
Trạng thái: chưa chạy thử trên dữ liệu thật.
"""
from __future__ import annotations

import json
from pathlib import Path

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
                 strong_aug: bool = False, aug_manifest: str = "manifest_aug"):
        if arm not in ARMS:
            raise ValueError(f"arm phải thuộc {ARMS}, nhận {arm!r}")
        blend = aug_manifest == "manifest_aug_blend"
        if blend and arm not in FILTER_ARMS:  # blend dựng từ tập rep đã lọc (Arm 0); arm khác sẽ lệch tập nguồn
            raise ValueError(f"manifest_aug_blend chỉ dùng với arm {FILTER_ARMS}, nhận {arm!r}")
        allow_read("train", "ffpp_train")
        raw = ffpp.frames(data_root, "ffpp", "train")
        parts = [pd.DataFrame({"path": raw.path, "label": raw.label.astype(int), "source": "raw",
                               "video_id": raw.video_id})]
        self.aug_stats: dict = {}
        tgt = [raw.label.to_numpy(float)]  # nhãn huấn luyện (mềm) và trọng số mẫu; `label` giữ nhãn cứng để log/metric
        wts = [np.ones(len(raw))]
        n_rep_before_blend_drop = None
        if arm in AUG_ARMS:
            allow_read("train", "ffpp_aug")
            aug = ffpp.aug_frames(data_root, aug_manifest)
            bad = sorted(set(aug.tid) - set(raw.tid.astype(str)))
            if bad:
                raise LeakageError(f"manifest_aug có tid không thuộc train (ví dụ {bad[0]!r})")
            self.aug_stats["n_rep"] = int((aug.kind == "rep").sum())
            if blend:  # đã lọc ở builder (cùng filter_aug như Arm 0): không lọc lại, số liệu lọc đọc từ báo cáo
                rep = json.loads((Path(data_root) / "ffpp" / "rep_blend_report.json").read_text(encoding="utf-8"))
                n_rep_before_blend_drop = int(rep["n_rep_before_blend_drop"])
                self.aug_stats.update(n_rep_before_filter=int(rep["n_rep_before_filter"]), tau_m=float(rep["tau_m"]),
                                      n_rep_before_blend_drop=n_rep_before_blend_drop)
                tgt.append(aug.target.to_numpy(float))
                wts.append(aug.weight.to_numpy(float))
            elif arm in FILTER_ARMS:
                aug, fs = filter_aug(aug)
                self.aug_stats.update(fs)
                self.aug_stats["n_rep"] = fs["n_rep_kept"]
            if not blend:
                tgt.append(np.where(aug.kind.to_numpy(str) == "rep", float(rep_label), aug.label.to_numpy(float)))
                wts.append(np.ones(len(aug)))
            parts.append(pd.DataFrame({"path": aug.path, "label": aug.label.astype(int), "source": aug.kind,
                                       "video_id": aug.video_id}))
        self.items = pd.concat(parts, ignore_index=True)
        self.arm = arm
        self.seed, self.p_jpeg, self.jpeg_q, self.epoch = seed, p_jpeg, jpeg_q, 0
        self.rep_label, self.strong_aug = float(rep_label), bool(strong_aug)
        # nhãn huấn luyện (mềm) và trọng số mẫu; `label` giữ nhãn cứng để log/metric
        self._target, self._weight = np.concatenate(tgt), np.concatenate(wts)
        self.weighted = bool((self._weight != 1.0).any())
        n_rep_used = int((self.items.source == "rep").sum())
        # N của Arm 0 (raw + rep đã lọc), dùng chia số batch/epoch: blend có thể bỏ vài dòng diện tích nhỏ
        self.n_arm0 = len(self.items) + (0 if n_rep_before_blend_drop is None else n_rep_before_blend_drop - n_rep_used)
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
