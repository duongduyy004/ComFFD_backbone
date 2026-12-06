"""Arm 5 (06/12/2026): hiệu chỉnh nhiệt độ T và ngưỡng τ* (Youden J) CHỈ trên FF++ val, rồi pooling video top-k.
Không cần GPU: đọc `scores_*.parquet` do `evaluate_run` ghi, ghi `result_calib.json` cạnh `result.json`.

- T: cực tiểu BCE của sigmoid(logit / T) trên val, T ∈ [0.05, 20] (tìm kiếm 1 chiều có chặn theo log T; val tách
  hoàn toàn không đẩy T về 0).
- τ*: tối đa Youden J = TPR − FPR trên xác suất đã hiệu chỉnh; hòa -> τ gần 0.5 nhất, rồi τ nhỏ hơn.
- Video: trung bình của ceil(k·N_v) (>= 1) xác suất frame cao nhất, k = 0.3. Celeb-DF và FF++ test chỉ áp dụng, không bao giờ fit.
Trạng thái: chưa chạy trên run thật (chỉ test với điểm tổng hợp MINH HỌA).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit

from . import metrics, stats
from .io_utils import write_json_atomic

T_BOUNDS = (0.05, 20.0)
TOPK = 0.3
DATASETS = ("val", "ffpp_test", "celebdf")


def _check_fit_inputs(logits, labels) -> tuple[np.ndarray, np.ndarray]:
    z, y = np.asarray(logits, dtype=np.float64), np.asarray(labels).astype(int)
    if z.shape != y.shape or z.ndim != 1:
        raise ValueError(f"logits và labels phải cùng độ dài 1 chiều, nhận {z.shape} và {y.shape}")
    if not np.isfinite(z).all():
        raise ValueError("val có logit không hữu hạn")
    if len(np.unique(y)) < 2:
        raise ValueError("val chỉ có một lớp: không hiệu chỉnh được")
    if float(np.ptp(z)) == 0.0:
        raise ValueError("logit hằng số trên val: không hiệu chỉnh được")
    return z, y


def _bce(z: np.ndarray, y: np.ndarray, t: float) -> float:
    s = z / t
    return float(np.mean(np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))))


def best_tau(prob: np.ndarray, y: np.ndarray, center: float = 0.5) -> tuple[float, float]:
    """(τ, J): τ trong các giá trị điểm quan sát được (dự đoán fake khi điểm >= τ) tối đa J = TPR − FPR. Hòa J ->
    τ gần `center` nhất (0.5 với xác suất, 0 với logit), rồi τ nhỏ hơn."""
    p, y = np.asarray(prob, dtype=np.float64), np.asarray(y).astype(int)
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    u = np.unique(p)
    tpr = 1.0 - np.searchsorted(pos, u, side="left") / len(pos)
    fpr = 1.0 - np.searchsorted(neg, u, side="left") / len(neg)
    j = tpr - fpr
    cand = np.flatnonzero(j >= j.max() - 1e-12)
    pick = min(cand, key=lambda i: (round(abs(float(u[i]) - center), 12), float(u[i])))
    return float(u[pick]), float(j[pick])


def fit_calibration(val_logits, val_labels) -> dict:
    """{"T", "tau", "youden_j"} fit trên FF++ val. Một lớp / logit hằng / không hữu hạn -> ValueError."""
    z, y = _check_fit_inputs(val_logits, val_labels)
    lo, hi = (math.log(b) for b in T_BOUNDS)
    r = minimize_scalar(lambda lt: _bce(z, y, math.exp(lt)), bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-6})
    t = float(min(max(math.exp(r.x), T_BOUNDS[0]), T_BOUNDS[1]))
    # τ chọn và áp trong không gian logit: sigmoid bão hòa về đúng 1.0 khi T nhỏ sẽ gây hòa hàng loạt và τ = 1.0
    tau_logit, j = best_tau(z / t, y, center=0.0)
    return {"T": t, "tau": float(expit(tau_logit)), "tau_logit": tau_logit, "youden_j": j,
            "T_at_bound": bool(t <= T_BOUNDS[0] * 1.001 or t >= T_BOUNDS[1] / 1.001)}


def apply_calibration(logits, cal: dict) -> np.ndarray:
    """Xác suất fake sigmoid(logit / T)."""
    return expit(np.asarray(logits, dtype=np.float64) / float(cal["T"]))


def video_topk(df: pd.DataFrame, k: float = TOPK) -> pd.DataFrame:
    """[video_id, label, p_video]: trung bình ceil(k·N_v) (>= 1) xác suất frame cao nhất của mỗi video. df cần
    video_id, label, prob. Video có nhãn lẫn lộn -> ValueError."""
    if not 0.0 < k <= 1.0:
        raise ValueError(f"k phải nằm trong (0, 1], nhận {k}")
    rows = []
    for vid, g in df.groupby("video_id", sort=True):
        if g.label.nunique() != 1:
            raise ValueError(f"video {vid!r} có nhiều nhãn")
        p = np.sort(g.prob.to_numpy(dtype=np.float64))[::-1]
        n = max(1, math.ceil(round(k * len(p), 9)))  # round tránh 0.3 * 10 -> 3.0000000000000004
        rows.append((vid, int(g.label.iloc[0]), float(p[:n].mean())))
    return pd.DataFrame(rows, columns=["video_id", "label", "p_video"])


def _auc_or_none(y, s):
    return stats.auc(y, s) if len(np.unique(y)) == 2 else None


def _block(df: pd.DataFrame, cal: dict, dropped) -> dict:
    prob = apply_calibration(df.logit.to_numpy(), cal)
    y = df.label.to_numpy().astype(int)
    d = pd.DataFrame({"video_id": df.video_id.astype(str).to_numpy(), "label": y, "prob": prob})
    mean = d.groupby("video_id", sort=True).agg(label=("label", "first"), p=("prob", "mean"))
    topk = video_topk(d)
    z = df.logit.to_numpy(dtype=np.float64)
    tm = metrics.threshold_metrics(y, z / cal["T"] - cal["tau_logit"])  # ngưỡng trong không gian logit
    # T đơn điệu: AUC frame tính trên logit, không bị bão hòa
    return {**tm, "auc_frame": _auc_or_none(y, z), "auc_video_mean": _auc_or_none(mean.label, mean.p),
            "auc_video_topk": _auc_or_none(topk.label, topk.p_video), "n_frames": int(len(df)),
            "n_videos": int(d.video_id.nunique()), "n_videos_dropped": dropped}


def calibrate_run(run) -> Path:
    """Fit (T, τ*) trên scores_val.parquet; áp dụng cho val, ffpp_test, celebdf (nếu có scores). Ghi result_calib.json."""
    run = Path(run)
    vp = run / "scores_val.parquet"
    if not vp.exists():
        raise FileNotFoundError(f"Thiếu {vp} (chạy `ffd.cli eval --run ... --datasets val,...` trước)")
    res_p = run / "result.json"
    res = json.loads(res_p.read_text(encoding="utf-8")) if res_p.exists() else {}
    data = {}
    for ds in DATASETS:
        p = run / f"scores_{ds}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            miss = {"video_id", "label", "logit"} - set(df.columns)
            if miss:
                raise ValueError(f"{p.name} thiếu cột {sorted(miss)} (cần video_id: số video phải khớp evaluate_run)")
            data[ds] = df
    val = data["val"]
    cal = fit_calibration(val.logit.to_numpy(), val.label.to_numpy())  # chỉ val
    out = {"T": cal["T"], "tau": cal["tau"], "tau_logit": cal["tau_logit"], "T_at_bound": cal["T_at_bound"],
           "val_youden_j": cal["youden_j"], "fit_on": "val", "topk": TOPK,
           "scores_val_sha256": hashlib.sha256(vp.read_bytes()).hexdigest(),
           "datasets": {ds: _block(df, cal, (res.get(ds) or {}).get("n_videos_dropped")) for ds, df in data.items()}}
    p = run / "result_calib.json"
    write_json_atomic(out, p)
    return p
