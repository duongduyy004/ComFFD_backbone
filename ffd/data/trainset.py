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

import hashlib
import json
from pathlib import Path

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
    `aug_stats`: số rep đã dùng (arm lọc thêm tau_m, số rep trước/sau lọc); rỗng ở arm raw."""

    def __init__(self, data_root, arm: str, seed: int, p_jpeg: float, jpeg_q: int, rep_label: float = 1.0,
                 strong_aug: bool = False, aug_manifest: str = "manifest_aug", with_mask: bool = False,
                 mask_grid: int = 16):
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
        mpaths = [np.full(len(raw), None, dtype=object)]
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
                rep = self._blend_report(data_root, len(aug))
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
        n_rep_used = int((self.items.source == "rep").sum())
        # N của Arm 0 (raw + rep đã lọc), dùng chia số batch/epoch: blend có thể bỏ vài dòng diện tích nhỏ
        self.n_arm0 = len(self.items) + (0 if n_rep_before_blend_drop is None else n_rep_before_blend_drop - n_rep_used)
        self._paths = list(self.items.path)
        self._labels = self.items.label.to_numpy(float)
        self._sources = self.items.source.astype(str).tolist()

    @staticmethod
    def _blend_report(data_root, n_rows: int) -> dict:
        """Đọc rep_blend_report.json và đối chiếu: manifest_aug hiện tại phải trùng bản builder đã dùng (sha256), số
        dòng manifest blend phải bằng n_rep_after_blend_drop. Lệch -> ValueError nêu cách dựng lại."""
        ff = Path(data_root) / "ffpp"
        rp = ff / "rep_blend_report.json"
        if not rp.exists():
            raise FileNotFoundError(f"Không thấy {rp}: manifest_aug_blend chưa dựng xong. Chạy lại "
                                    "python build_rep_blend.py <out_root> --write (trong preprocessing/)")
        rep = json.loads(rp.read_text(encoding="utf-8"))
        want = rep.get("manifest_aug_sha256")
        have = hashlib.sha256((ff / "manifest_aug.parquet").read_bytes()).hexdigest()
        if want is not None and want != have:
            raise ValueError("manifest_aug.parquet đã đổi từ lúc dựng manifest_aug_blend; chạy lại build_rep_blend.py --write")
        if int(rep["n_rep_after_blend_drop"]) != n_rows:
            raise ValueError(f"manifest_aug_blend có {n_rows} dòng, báo cáo ghi n_rep_after_blend_drop="
                             f"{rep['n_rep_after_blend_drop']}; chạy lại build_rep_blend.py --write")
        return rep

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
