"""Dữ liệu huấn luyện & đánh giá cho `detector/mllm`.

Bảo đảm toàn bộ quy ước của `CompFFD`:
- Mọi truy cập dữ liệu đi qua `ffd.guards.allow_read(...)` (chống leakage train chạm test).
- `train_transform` chạy ĐÚNG MỘT LẦN cho mỗi mẫu ra `x_rgb` [3, 224, 224] RGB [0, 1] -> cùng `StrongAug` và cùng
  quyết định `flipped` cho cả `raw_rep_filt` lẫn Qwen3-VL/Qwen3.5 (resize 256px, khớp hình học 8x8).
- Stage 1: `BalancedVideoSubsampler` lấy `frames_per_video` frame/video/epoch (quay vòng) và chia batch cân bằng
  `real : fake : rep = 2 : 1 : 1` (nhãn mềm `rep_label = 0.9`).
- Stage 2 (GRPO): `CounterfactualPairDataset` ghép cặp đồng khung hình `(I_real, I_rep(R))` theo `(tid, frame_idx)`
  kèm `regions`, `de_vis`, `method`, + mẫu `I_fake` FF++.

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ffd import io_utils
from ffd.data import ffpp
from ffd.data.augfilter import filter_aug
from ffd.data.transforms import eval_transform, train_transform
from ffd.guards import LeakageError, allow_read
from .rewards import VALID_REGIONS, parse_gt_regions

_METHOD_DESC = {
    "DF": "face-swapping synthesis",
    "FS": "identity face swapping",
    "FSh": "high-fidelity face swapping",
    "F2F": "facial expression reenactment",
    "NT": "neural texture reenactment",
}


def load_aug_with_regions(data_root, manifest: str = "manifest_aug", *,
                          filter_rep: bool = True, stage: str = "train",
                          guard_what: str = "ffpp_aug") -> tuple[pd.DataFrame, dict]:
    """Đọc `manifest_aug*.parquet` giữ đầy đủ cột `regions`, `de_vis`, `method`, `tid`, `frame_idx`, `r`,
    `mask_frac_final`. Bỏ dòng `seam` cũ (trước 02/12/2026); kiểm nhãn `rep == 1`."""
    allow_read(stage, guard_what)
    root = ffpp.ffpp_dir(data_root)
    p = root / f"{manifest}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"Không thấy {p}")
    man = pd.read_parquet(p)
    man = man[man.kind != "seam"].copy()
    odd = sorted(set(man.kind.astype(str)) - {"rep"})
    if odd:
        raise ValueError(f"{manifest} có kind lạ {odd}; chỉ nhận rep")
    if (man.label.astype(int) != 1).any():
        raise ValueError(f"{manifest}: có dòng rep mang label != 1")
    stats: dict = {"n_rep_before": int(len(man))}
    if filter_rep:
        man, fs = filter_aug(man)
        stats.update(fs)
    else:
        man = man.reset_index(drop=True)
        stats["n_rep_kept"] = int(len(man))
    if "regions" not in man.columns:
        man["regions"] = ""
    if "de_vis" not in man.columns:
        man["de_vis"] = float("nan")
    man["tid"] = man.tid.astype(str)
    man["frame_idx"] = man.frame_idx.astype(int)
    man["path"] = man.path.map(lambda rel: root / rel)
    if "mask_path" in man.columns:
        man["mask_path"] = man.mask_path.map(lambda rel: root / rel)
    return man, stats


def build_warmup_target(label: int, source: str, regions_val, method: str = "",
                        de_vis: float | None = None) -> str:
    """Sinh chuỗi mục tiêu ngắn gọn, không ảo giác cho Pha 1b Format/Region Warm-up từ ground-truth có cấu trúc."""
    if int(label) == 0:
        return (
            "<think>The eyes, nose, mouth, and skin look natural and consistent, with no visible artifacts."
            "</think><regions>[]</regions><answer>No</answer>"
        )
    regs = sorted(parse_gt_regions(regions_val))
    if source == "rep" and regs:
        untouched = [r for r in VALID_REGIONS if r not in regs]
        reg_str = ", ".join(regs)
        clue = _METHOD_DESC.get(str(method), "localized forgery")
        extra = f" The remaining areas ({', '.join(untouched)}) appear consistent." if untouched else ""
        think = f"Localized {clue} and blending inconsistencies are visible in the {reg_str}.{extra}"
        return f"<think>{think}</think><regions>[{reg_str}]</regions><answer>Yes</answer>"
    # FF++ fake gốc (không có ground-truth vùng chính xác): không nêu tên vùng nào (regions=[]), tránh dạy ảo giác.
    # Stage 1 hiện lọc bỏ các mẫu này khỏi warm-up; nhánh này chỉ để hàm có nghĩa nếu ai đó gọi.
    clue = _METHOD_DESC.get(str(method), "facial forgery")
    return (
        f"<think>Global visual anomalies consistent with {clue} are present across the manipulated face.</think>"
        f"<regions>[]</regions><answer>Yes</answer>"
    )


def _subsample_by_video(df: pd.DataFrame, frames_per_video: int, seed: int, epoch: int) -> np.ndarray:
    """Chọn tối đa `frames_per_video` chỉ số cho mỗi `video_id`, xoay vòng tất định theo `(seed, epoch)`."""
    rng = np.random.default_rng(int(np.random.SeedSequence([seed, epoch, 7919]).generate_state(1)[0]))
    picks: list[np.ndarray] = []
    for _, grp in df.groupby("video_id", sort=True):
        idx = grp.index.to_numpy()
        if len(idx) <= frames_per_video:
            picks.append(idx)
        else:
            perm = rng.permutation(idx)
            # Xoay cửa sổ theo epoch để phủ dần mọi frame qua các epoch
            start = ((epoch - 1) * frames_per_video) % len(perm)
            win = np.take(perm, np.arange(start, start + frames_per_video), mode="wrap")
            picks.append(win)
    return np.concatenate(picks) if picks else np.zeros(0, dtype=np.int64)


class Stage1Dataset(Dataset):
    """Dataset Stage 1: FF++ train raw + `rep_filt` đã lọc (với nhãn mềm `rep_label` và `regions`).
    Trả `image` [3, 224, 224] RGB [0, 1] sau đúng 1 lần `train_transform` (đồng bộ cho cả Specialist và Qwen)."""

    def __init__(self, data_root, *, seed: int = 0, rep_label: float = 0.9, strong_aug: bool = True,
                 p_jpeg: float = 0.5, jpeg_q: int = 95, use_rep: bool = True):
        allow_read("train", "ffpp_train")
        raw = ffpp.frames(data_root, "ffpp", "train")
        raw_df = pd.DataFrame({
            "path": raw.path,
            "label": raw.label.astype(int),
            "target": raw.label.astype(float),
            "source": "raw",
            "group": np.where(raw.label.astype(int) == 0, "real", "fake"),
            "video_id": raw.video_id.astype(str),
            "tid": raw.tid.astype(str),
            "frame_idx": raw.frame_idx.astype(int),
            "method": raw.method.astype(str),
            "regions": "",
            "de_vis": np.nan,
        })
        parts = [raw_df]
        self.aug_stats: dict = {}
        if use_rep:
            aug, fs = load_aug_with_regions(data_root, "manifest_aug", filter_rep=True,
                                            stage="train", guard_what="ffpp_aug")
            bad = sorted(set(aug.tid) - set(raw_df.tid))
            if bad:
                raise LeakageError(f"manifest_aug có tid không thuộc train (vd {bad[0]!r})")
            self.aug_stats = fs
            rep_df = pd.DataFrame({
                "path": aug.path,
                "label": 1,
                "target": float(rep_label),
                "source": "rep",
                "group": "rep",
                "video_id": "rep/" + aug.method.astype(str) + "/" + aug.tid.astype(str),
                "tid": aug.tid.astype(str),
                "frame_idx": aug.frame_idx.astype(int),
                "method": aug.method.astype(str),
                "regions": aug.regions.astype(str),
                "de_vis": aug.de_vis.astype(float),
            })
            parts.append(rep_df)

        self.items = pd.concat(parts, ignore_index=True)
        self.seed = int(seed)
        self.p_jpeg = float(p_jpeg)
        self.jpeg_q = int(jpeg_q)
        self.strong_aug = bool(strong_aug)
        self.epoch = 1

        self._paths = list(self.items.path)
        self._labels = self.items.label.to_numpy(int)
        self._targets = self.items.target.to_numpy(float)
        self._sources = self.items.source.astype(str).tolist()
        self._methods = self.items.method.astype(str).tolist()
        self._regions = self.items.regions.astype(str).tolist()
        self._de_vis = self.items.de_vis.to_numpy(float)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key) -> dict:
        occ = 0
        if isinstance(key, tuple):
            epoch, i, *rest = key
            occ = rest[0] if rest else 0
        else:
            epoch, i = self.epoch, int(key)
        parts = (str(self.seed), str(epoch), str(i)) + ((str(occ),) if occ else ())
        rng = np.random.default_rng(io_utils.item_seed(*parts))
        x_rgb, _, _ = train_transform(io_utils.read_image(self._paths[i]), rng,
                                      self.p_jpeg, self.jpeg_q, strong=self.strong_aug)
        return {
            "image": x_rgb,
            "label": int(self._labels[i]),
            "target": float(self._targets[i]),
            "source": self._sources[i],
            "method": self._methods[i],
            "regions": self._regions[i],
            "de_vis": float(self._de_vis[i]) if np.isfinite(self._de_vis[i]) else -1.0,
        }


class BalancedVideoBatchSampler:
    """Sampler cân bằng theo nhóm (`real : fake : rep = 2 : 1 : 1` ở mức macro-batch) với giới hạn `frames_per_video`
    frame/video/epoch để 1 epoch MLLM chạy gọn và phủ đều mọi danh tính video."""

    def __init__(self, items: pd.DataFrame, batch_size: int, frames_per_video: int, seed: int,
                 quota: dict[str, float] | None = None):
        self.items = items
        self.bs = int(batch_size)
        self.fpv = int(frames_per_video)
        self.seed = int(seed)
        self.epoch = 1
        groups_present = set(items.group.astype(str))
        if quota is None:
            quota = {"real": 0.5, "fake": 0.25, "rep": 0.25} if "rep" in groups_present else {"real": 0.5, "fake": 0.5}
        self.quota = dict(quota)
        self.batches: list[list[tuple[int, int, int]]] = []
        self._build()

    def _build(self) -> None:
        sub_idx = _subsample_by_video(self.items, self.fpv, self.seed, self.epoch)
        sub = self.items.iloc[sub_idx]
        members: dict[str, np.ndarray] = {}
        for g in self.quota:
            m = sub.index[sub.group == g].to_numpy(dtype=np.int64)
            if len(m) == 0:
                raise ValueError(f"Nhóm {g!r} rỗng sau subsample")
            members[g] = m

        # Tổng số mẫu trong epoch = 2 * số lượng nhóm real sau subsample (bảo đảm đi hết mọi frame real được chọn)
        n_total = max(self.bs, int(math.ceil((2 * len(members["real"])) / self.bs) * self.bs))
        # Xây dãy cân bằng theo khối 4 (2 real, 1 fake, 1 rep) rồi cắt thành micro-batch `bs`
        pattern = ["real", "fake", "real", "rep"] if "rep" in self.quota else ["real", "fake"]
        need_per_g = {g: 0 for g in self.quota}
        order_groups = [pattern[k % len(pattern)] for k in range(n_total)]
        for g in order_groups:
            need_per_g[g] += 1

        streams: dict[str, list[int]] = {}
        for gi, (g, m) in enumerate(members.items()):
            rng = np.random.default_rng(int(np.random.SeedSequence([self.seed, self.epoch, gi + 11]).generate_state(1)[0]))
            need = need_per_g[g]
            buf: list[int] = []
            while len(buf) < need:
                buf.extend(rng.permutation(m).tolist())
            streams[g] = buf[:need]

        pos = {g: 0 for g in self.quota}
        seen: dict[int, int] = {}
        flat: list[tuple[int, int, int]] = []
        for g in order_groups:
            i = streams[g][pos[g]]
            pos[g] += 1
            occ = seen.get(i, 0)
            seen[i] = occ + 1
            flat.append((self.epoch, i, occ))
        self.batches = [flat[k:k + self.bs] for k in range(0, len(flat), self.bs)]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._build()

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


class CounterfactualPairDataset(Dataset):
    """Dataset cặp phản thực đồng khung hình `(I_real, I_rep(R))` + mẫu `I_fake` (FF++ gốc) cho Stage 2 GRPO.

    Mỗi phần tử trả 3 ảnh đã đồng bộ `flipped` giữa `real` và `rep` (cùng danh tính `tid`, cùng `frame_idx`)."""

    def __init__(self, data_root, *, seed: int = 0, strong_aug: bool = True,
                 p_jpeg: float = 0.5, jpeg_q: int = 95, stage: str = "train",
                 raw_split: str = "train", aug_manifest: str = "manifest_aug",
                 filter_rep: bool = True, guard_stage: str | None = None):
        # `stage` quyết định augment (eval = không augment); `guard_stage` là giai đoạn chống leakage
        # (vd đo rep_val TRONG lúc train Stage 2: stage="eval", guard_stage="train" -> không được chạm test).
        g_stage = guard_stage or stage
        raw_guard = f"ffpp_{raw_split}"
        aug_guard = "ffpp_aug" if raw_split == "train" else raw_guard
        allow_read(g_stage, raw_guard)
        raw = ffpp.frames(data_root, "ffpp", raw_split)
        raw["tid"] = raw.tid.astype(str)
        raw["frame_idx"] = raw.frame_idx.astype(int)

        reals = raw[raw.label.astype(int) == 0].drop_duplicates(subset=["tid", "frame_idx"])
        fakes = raw[raw.label.astype(int) == 1].reset_index(drop=True)
        real_lookup = {(r.tid, int(r.frame_idx)): r.path for r in reals.itertuples(index=False)}

        aug, self.aug_stats = load_aug_with_regions(
            data_root, aug_manifest, filter_rep=filter_rep, stage=g_stage, guard_what=aug_guard
        )
        pairs = []
        for r in aug.itertuples(index=False):
            key = (str(r.tid), int(r.frame_idx))
            rpath = real_lookup.get(key)
            if rpath is None:
                continue
            regs = parse_gt_regions(r.regions)
            if not regs:
                continue
            pairs.append({
                "tid": str(r.tid),
                "frame_idx": int(r.frame_idx),
                "real_path": rpath,
                "rep_path": r.path,
                "method": str(r.method),
                "regions": "+".join(sorted(regs)),
                "de_vis": float(r.de_vis) if np.isfinite(r.de_vis) else -1.0,
            })
        if not pairs:
            raise ValueError(f"Không ghép được cặp (I_real, I_rep) nào từ {aug_manifest} và split={raw_split}")
        self.pairs = pd.DataFrame(pairs)
        self.fakes = fakes
        self.seed = int(seed)
        self.strong_aug = bool(strong_aug)
        self.p_jpeg = float(p_jpeg)
        self.jpeg_q = int(jpeg_q)
        self.is_eval = (stage == "eval")
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        row = self.pairs.iloc[int(idx)]
        img_real = io_utils.read_image(row.real_path)
        img_rep = io_utils.read_image(row.rep_path)
        if self.is_eval:
            x_real = eval_transform(img_real)
            x_rep = eval_transform(img_rep)
        else:
            # Dùng cùng seed RNG cho cả real và rep để đồng bộ hoàn toàn StrongAug + hướng lật ngang
            s = io_utils.item_seed(str(self.seed), str(self.epoch), str(idx), "pair")
            x_real, _, _ = train_transform(img_real, np.random.default_rng(s), self.p_jpeg, self.jpeg_q,
                                           strong=self.strong_aug)
            x_rep, _, _ = train_transform(img_rep, np.random.default_rng(s), self.p_jpeg, self.jpeg_q,
                                          strong=self.strong_aug)

        out = {
            "real_image": x_real,
            "rep_image": x_rep,
            "tid": row.tid,
            "frame_idx": int(row.frame_idx),
            "method": row.method,
            "regions": row.regions,
            "de_vis": float(row.de_vis),
        }
        if not self.is_eval and len(self.fakes) > 0:
            fi = io_utils.item_seed(str(self.seed), str(self.epoch), str(idx), "fake") % len(self.fakes)
            frow = self.fakes.iloc[fi]
            rng_f = np.random.default_rng(io_utils.item_seed(str(self.seed), str(self.epoch), str(idx), "fake_aug"))
            x_fake, _, _ = train_transform(io_utils.read_image(frow.path), rng_f,
                                           self.p_jpeg, self.jpeg_q, strong=self.strong_aug)
            out["fake_image"] = x_fake
            out["fake_method"] = str(frow.method)
        return out


class EvalFrameDataset(Dataset):
    """Dataset eval dùng đúng `eval_transform` của `ffd`."""

    def __init__(self, paths):
        self.paths = [Path(p) for p in paths]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        return eval_transform(io_utils.read_image(self.paths[i]))


def load_eval_frames(data_root, dataset: str) -> tuple[pd.DataFrame, int]:
    """Đọc tập eval chuẩn (`val`, `ffpp_test`, `celebdf`) hoặc tập OOD bổ sung `<data_root>/<dataset>/manifest.parquet`."""
    if dataset == "val":
        allow_read("eval", "ffpp_val")
        return ffpp.frames(data_root, "ffpp", "val"), ffpp.dropped_videos(data_root, "ffpp", "val")
    if dataset == "ffpp_test":
        allow_read("eval", "ffpp_test")
        return ffpp.frames(data_root, "ffpp", "test"), ffpp.dropped_videos(data_root, "ffpp", "test")
    if dataset == "celebdf":
        allow_read("eval", "celebdf")
        return ffpp.frames(data_root, "celebdf", None), ffpp.dropped_videos(data_root, "celebdf", None)
    # Tập OOD bổ sung (DFD, DFDC, DFDCP, WildDeepfake, DF40...) tuân theo schema manifest.parquet của celebdf
    ood_dir = Path(data_root) / dataset
    mp = ood_dir / "manifest.parquet"
    if not mp.exists():
        raise FileNotFoundError(f"Không thấy {mp} cho tập OOD {dataset!r}")
    df = pd.read_parquet(mp).copy()
    if "method" not in df.columns:
        df["method"] = df.label.map({0: "real", 1: "fake"})
    df["video_id"] = df.video_id.astype(str)
    df["path"] = df.path.map(lambda p: p if Path(p).is_absolute() else (ood_dir / p))
    dropped = 0
    dp = ood_dir / "drops.parquet"
    if dp.exists():
        d = pd.read_parquet(dp)
        if "level" in d.columns and "video_id" in d.columns:
            dropped = int(d[d.level == "video"].video_id.nunique())
    return df.reset_index(drop=True), dropped
