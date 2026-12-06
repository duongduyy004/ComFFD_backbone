"""Lọc rep yếu cho arm `raw_rep_filt` (hàm thuần, xác định, không đọc đĩa). Port từ `augfilter.py` của tag detector_v1
(v1 lọc cả rep và seam, rồi cân bằng seam; v2 chỉ có rep nên không còn seam và không cân bằng).

Lọc: giữ dòng rep có r >= FILTER_MIN_R và mask_frac_final >= tau_m, tau_m = median mask_frac_final của MỌI dòng rep
chưa lọc (toàn cục). Hằng số gắn arm, không phải khóa TrainConfig; ghi vào run_info.json (`arm_constants`).
Trạng thái: chưa chạy thử trên dữ liệu thật.
"""
from __future__ import annotations

import pandas as pd

from ..config import ARMS, FILTER_ARMS

FILTER_MIN_R = 0.75


def arm_constants(arm: str) -> dict:
    """Hằng số gắn arm. Arm không lọc -> {}."""
    if arm not in ARMS:
        raise ValueError(f"arm phải thuộc {ARMS}, nhận {arm!r}")
    return {"filter_min_r": FILTER_MIN_R, "filter_mask": "median_rep"} if arm in FILTER_ARMS else {}


def check_arm_constants(arm: str, info: dict, action: str) -> None:
    """Arm lọc: run_info.json phải có `arm_constants` đúng bằng hằng số hiện tại, nếu không ValueError.
    Dùng cho resume (train) và kiểm run cũ (experiment.check_run_data). Arm không lọc: không kiểm."""
    if arm in FILTER_ARMS and info.get("arm_constants") != arm_constants(arm):
        raise ValueError(f"hằng số arm khác run cũ ({info.get('arm_constants')} != {arm_constants(arm)}); {action}")


def filter_aug(aug: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Lọc ảnh rep. Trả (aug đã giữ, stats). Rep rỗng trước hoặc sau lọc -> ValueError."""
    if aug[["r", "mask_frac_final"]].isna().any().any():
        raise ValueError("filter_aug: r hoặc mask_frac_final có NaN")
    n_rep = len(aug)
    if not n_rep:
        raise ValueError("filter_aug: không có dòng rep để tính tau_m")
    tau_m = float(aug.mask_frac_final.median())
    kept = aug[(aug.r >= FILTER_MIN_R) & (aug.mask_frac_final >= tau_m)].reset_index(drop=True)
    if not len(kept):
        raise ValueError(f"filter_aug: sau lọc không còn rep (r>={FILTER_MIN_R}, mask_frac_final>={tau_m:.6g})")
    return kept, {"tau_m": tau_m, "n_rep_before": n_rep, "n_rep_kept": len(kept)}
