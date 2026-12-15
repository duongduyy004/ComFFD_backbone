"""Đánh giá đầy đủ 3 nhóm metrics cho `detector/mllm` (v2):

1. Nhóm A (Detection — Direct Mode `"det"`): `auc`, `auc_video`, `auc_ci95`, `auc_video_ci95`, `ap`, `ap_video`,
   `auc_per_method`, kèm đánh giá `max_part` (`max_i z_i`) và `blend` (tìm trọng số `alpha` duy nhất trên `FF++ val`).
   Xuất `scores_{dataset}.parquet` tương thích 100% với `ffd.metrics` và `ffd.calib`.
2. Nhóm B (Calibration & Thresholding — Direct Mode): `ece`, `bacc`, `macro_f1`, `spec`, `fpr_at_tpr95` (frame & video)
   ở cả ngưỡng `t=0` lẫn ngưỡng `t_val` (fit nhiệt độ `T` và Youden `tau` CHỈ trên `FF++ val`).
3. Nhóm C (Localization & Explainability trên `rep_test`, ngoại lệ có chủ đích với nguyên tắc 3):
   - Nhóm C1 (Direct Part-Probing từ `"det"`): `part_auc_rep`, `part_auc_pair`, `part_bacc_rep`, `part_bacc_pair`,
     `region_f1`, `region_iou`, `ur_hr_rep`, `ur_hr_real`, `cff`.
   - Nhóm C2 (Part-Conditioned Rationale Mode từ `"explain"`): `fmt_rate`, `region_f1`, `region_iou`, `ur_hr_rep`,
     `ur_hr_real`, `cff`, `part_bacc_rep/pair`, `region_f1_const_best`, `n_distinct_rep_text`, `causal_deletion_faithfulness`.

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score, roc_curve

from ffd import calib, metrics, progress, stats
from ffd.io_utils import atomic_write_bytes, write_json_atomic, write_parquet_atomic
from .config import MLLMConfig
from .data import CounterfactualPairDataset, EvalFrameDataset, format_part_conditioned_prompt, load_eval_frames
from .model import CompFFDMLLM, DIRECT_PROMPT, RATIONALE_PROMPTS, load_tokenizer
from .rewards import VALID_REGIONS, counterfactual_pair_bonus, parse_gt_regions, parse_response, region_metrics_single

_SCORE_COLS = ["video_id", "frame_idx", "label", "method", "logit"]

REP_TEST_NOTE = (
    "Bộ chẩn đoán giải thích (ngoại lệ có chủ đích với nguyên tắc 3): dùng ảnh ghép cặp và annotation vùng trên video "
    "split test FF++. Không dùng để chọn ngưỡng/hyperparameter/checkpoint; không phải test detection."
)


def ece_score(y, prob, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) chia đều `n_bins` khoảng trên [0, 1]."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def fpr_at_tpr(y, scores, target_tpr: float = 0.95) -> float:
    """FPR nhỏ nhất đạt TPR >= `target_tpr`."""
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    ok = np.flatnonzero(tpr >= float(target_tpr))
    return float(fpr[ok[0]]) if len(ok) else 1.0


def threshold_extended(y, score, thresh: float = 0.0) -> dict[str, float]:
    """ACC, PREC, RECALL, F1, bACC, Macro-F1, SPEC tại `score >= thresh`."""
    y = np.asarray(y, dtype=int)
    pred = (np.asarray(score, dtype=np.float64) >= float(thresh)).astype(int)
    pos = y == 1
    neg = y == 0
    tpr = float((pred[pos] == 1).mean()) if pos.any() else 0.0
    spec = float((pred[neg] == 0).mean()) if neg.any() else 0.0
    tm = metrics.threshold_metrics(y, np.asarray(score, dtype=np.float64) - float(thresh))
    return {
        **tm,
        "bacc": 0.5 * (tpr + spec),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "spec": spec,
    }


def evaluate_scores_df(df: pd.DataFrame, n_videos_dropped: int = 0, *,
                       cal: dict | None = None, bootstrap_n: int = 1000,
                       blend_alpha: float | None = None) -> dict:
    """Tính trọn bộ Nhóm A + Nhóm B từ DataFrame `[video_id, label, logit]` (kèm `max_part`/`blend` nếu có)."""
    base = metrics.frame_block(df, n_videos_dropped)
    y = df["label"].to_numpy(dtype=int)
    z = df["logit"].to_numpy(dtype=np.float64)
    prob = expit(z)

    vs = stats.video_scores(df)
    vy = vs["label"].to_numpy(dtype=int)
    vz = vs["score"].to_numpy(dtype=np.float64)
    vprob = expit(vz)

    v_lo, v_hi = float("nan"), float("nan")
    if len(np.unique(vy)) == 2 and len(vy) >= 4:
        _, v_lo, v_hi = stats.bootstrap_ci(vy, vz, groups=np.arange(len(vy)), n=bootstrap_n, seed=0)

    ext_t0 = threshold_extended(y, z, thresh=0.0)
    out = {
        **base,
        "ap": float(average_precision_score(y, z)) if len(np.unique(y)) == 2 else float("nan"),
        "ece": ece_score(y, prob),
        "fpr_at_tpr95": fpr_at_tpr(y, z, 0.95),
        "bacc": ext_t0["bacc"],
        "macro_f1": ext_t0["macro_f1"],
        "spec": ext_t0["spec"],
        "auc_video_ci95": [float(v_lo), float(v_hi)],
        "ap_video": float(average_precision_score(vy, vz)) if len(np.unique(vy)) == 2 else float("nan"),
        "ece_video": ece_score(vy, vprob),
        "fpr_at_tpr95_video": fpr_at_tpr(vy, vz, 0.95),
    }

    if "logit_max_part" in df.columns and len(np.unique(y)) == 2:
        df_mp = df[["video_id", "label"]].copy()
        df_mp["logit"] = df["logit_max_part"].to_numpy(dtype=np.float64)
        vs_mp = stats.video_scores(df_mp)
        out["auc_max_part"] = float(stats.auc(y, df_mp["logit"].to_numpy()))
        out["auc_video_max_part"] = float(stats.auc(vs_mp["label"].to_numpy(), vs_mp["score"].to_numpy()))
        if blend_alpha is not None:
            df_bl = df[["video_id", "label"]].copy()
            df_bl["logit"] = float(blend_alpha) * z + (1.0 - float(blend_alpha)) * df_mp["logit"].to_numpy()
            vs_bl = stats.video_scores(df_bl)
            out["blend_alpha"] = float(blend_alpha)
            out["auc_blend"] = float(stats.auc(y, df_bl["logit"].to_numpy()))
            out["auc_video_blend"] = float(stats.auc(vs_bl["label"].to_numpy(), vs_bl["score"].to_numpy()))

    if cal is not None:
        p_cal = calib.apply_calibration(z, cal)
        z_cal = z / float(cal["T"])
        ext_val = threshold_extended(y, z_cal, thresh=float(cal["tau_logit"]))
        d_cal = pd.DataFrame({"video_id": df["video_id"].astype(str).to_numpy(), "label": y, "prob": p_cal})
        v_mean = d_cal.groupby("video_id", sort=True).agg(label=("label", "first"), p=("prob", "mean"))
        v_topk = calib.video_topk(d_cal)
        v_ext = threshold_extended(v_mean["label"].to_numpy(), v_mean["p"].to_numpy(), thresh=float(cal["tau"]))
        out["calib"] = {
            **ext_val,
            "ece": ece_score(y, p_cal),
            "auc_video_mean": stats.auc(v_mean["label"], v_mean["p"]) if v_mean["label"].nunique() == 2 else None,
            "auc_video_topk": stats.auc(v_topk["label"], v_topk["p_video"]) if v_topk["label"].nunique() == 2 else None,
            "bacc_video": v_ext["bacc"],
            "macro_f1_video": v_ext["macro_f1"],
            "spec_video": v_ext["spec"],
            "ece_video": ece_score(v_mean["label"], v_mean["p"]),
        }
    return out


def _autocast(device):
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _has_adapter(model: CompFFDMLLM, name: str) -> bool:
    return hasattr(model.vlm, "peft_config") and name in model.vlm.peft_config


@torch.inference_mode()
def score_frames_direct(
    model: CompFFDMLLM,
    df: pd.DataFrame,
    batch_size: int,
    device,
    num_workers: int = 0,
    desc: str = "eval direct",
    return_parts: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    """Chấm Direct Mode (`det` adapter): trả `logit` [N] hoặc dict đầy đủ cả `logit_max_part` & `logit_<region>`."""
    vlm_sz = (
        getattr(model.adapter, "img_size", None)
        if (model.cfg.vlm_native_resize and model.adapter.has_vision)
        else None
    )
    ds = EvalFrameDataset(df["path"], vlm_image_size=vlm_sz)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers),
        pin_memory=(torch.device(device).type == "cuda"),
    )
    was_train = model.training
    prev_ad = model.active_adapter
    if model.cfg.dual_adapter and _has_adapter(model, "det") and prev_ad != "det":
        model.set_active_adapter("det")
    model.eval()

    g_outs: list[torch.Tensor] = []
    mp_outs: list[torch.Tensor] = []
    p_outs: dict[str, list[torch.Tensor]] = {r: [] for r in VALID_REGIONS}
    want_parts = bool(return_parts and model.cfg.use_part_probing)
    try:
        for batch in progress.bar(loader, desc=desc, unit="batch", leave=False):
            if isinstance(batch, dict):
                x = batch["image"].to(device, non_blocking=True)
                xv = batch["vlm_image"].to(device, non_blocking=True)
            else:
                x = batch.to(device, non_blocking=True)
                xv = None
            with _autocast(device):
                if want_parts:
                    res = model.forward_direct_parts(x, x_vlm=xv, use_prefix_cache=True)
                    g_outs.append(res["logit"].detach().float())
                    mp_outs.append(res["max_part_logit"].detach().float())
                    for i, r in enumerate(VALID_REGIONS):
                        p_outs[r].append(res["part_logits"][:, i].detach().float())
                else:
                    g_outs.append(model.forward_direct_logit(x, x_vlm=xv, prompt=DIRECT_PROMPT)["logit"].detach().float())
    finally:
        if model.cfg.dual_adapter and _has_adapter(model, prev_ad) and model.active_adapter != prev_ad:
            model.set_active_adapter(prev_ad)
        model.train(was_train)

    g_arr = torch.cat(g_outs).cpu().numpy() if g_outs else np.zeros(0, dtype=np.float32)
    if not want_parts:
        return g_arr
    out = {
        "logit": g_arr,
        "logit_max_part": torch.cat(mp_outs).cpu().numpy() if mp_outs else np.zeros(0, dtype=np.float32),
    }
    for r in VALID_REGIONS:
        out[f"logit_{r}"] = torch.cat(p_outs[r]).cpu().numpy() if p_outs[r] else np.zeros(0, dtype=np.float32)
    return out


def _bacc_binary(y: np.ndarray, yhat: np.ndarray) -> float:
    """bACC của dự đoán nhị phân cứng (= AUC của điểm 0/1). NaN nếu thiếu 1 lớp. Bộ đoán hằng số luôn được 0.5."""
    y = np.asarray(y, bool)
    yhat = np.asarray(yhat, bool)
    if y.all() or (~y).all():
        return float("nan")
    return float(0.5 * (yhat[y].mean() + (~yhat[~y]).mean()))


def part_region_diagnostics(rep_preds: list[frozenset], rep_gts: list[frozenset],
                            real_preds: list[frozenset], rep_texts: list[str]) -> dict:
    """Chẩn đoán khoanh vùng (bACC từng vùng, Region-F1 mốc hằng số, độ đa dạng đầu ra)."""
    out: dict = {}
    n = len(rep_gts)
    pb_rep, pb_pair = {}, {}
    for r in VALID_REGIONS:
        y = np.array([r in g for g in rep_gts], bool)
        yh = np.array([r in p for p in rep_preds], bool)
        pb_rep[r] = _bacc_binary(y, yh)
        y2 = np.concatenate([y, np.zeros(len(real_preds), bool)])
        yh2 = np.concatenate([yh, np.array([r in p for p in real_preds], bool)])
        pb_pair[r] = _bacc_binary(y2, yh2)
    out["part_bacc_rep"] = pb_rep
    out["part_bacc_pair"] = pb_pair
    vr = [v for v in pb_rep.values() if v == v]
    vp = [v for v in pb_pair.values() if v == v]
    out["part_bacc_rep_macro"] = float(np.mean(vr)) if vr else float("nan")
    out["part_bacc_pair_macro"] = float(np.mean(vp)) if vp else float("nan")
    best = 0.0
    if n:
        from itertools import combinations
        for k in range(1, len(VALID_REGIONS) + 1):
            for c in combinations(VALID_REGIONS, k):
                cs = frozenset(c)
                f = float(np.mean([region_metrics_single(cs, g, is_real=False)["f1"] for g in rep_gts]))
                best = max(best, f)
    out["region_f1_const_best"] = best
    out["n_distinct_rep_text"] = int(len(set(rep_texts)))
    out["n_distinct_rep_regions"] = int(len(set(rep_preds)))
    return out


def _spread_indices(n_all: int, max_pairs: int | None) -> np.ndarray:
    """Chỉ số cặp cần chấm. Có `max_pairs` thì lấy cách đều trên toàn tập (manifest sắp theo tid/method), không lấy
    đoạn đầu liền vốn chỉ gồm 1-2 method. C1 và C2 cùng `max_pairs` -> chấm trên cùng tập cặp."""
    if max_pairs is None or int(max_pairs) >= n_all:
        return np.arange(n_all)
    return np.unique(np.linspace(0, n_all - 1, int(max_pairs)).round().astype(int))


@torch.inference_mode()
def evaluate_part_probing(
    model: CompFFDMLLM,
    pair_ds: CounterfactualPairDataset,
    *,
    batch_size: int = 8,
    max_pairs: int | None = None,
    device=None,
    desc: str = "part probing",
    thresh: float = 0.5,
) -> tuple[dict, list[dict]]:
    """Chấm Nhóm C1 (Direct Part-Probing từ `"det"`) trên cặp `(I_real, I_rep(R))`:
    tính `Part-AUC` liên tục, `part_bacc`, `Region-F1`, `UR-HR`, `CFF`."""
    dev = torch.device(device or next(model.parameters()).device)
    sel = _spread_indices(len(pair_ds), max_pairs)
    n_total = len(sel)
    was_train = model.training
    prev_ad = model.active_adapter
    if model.cfg.dual_adapter and _has_adapter(model, "det") and prev_ad != "det":
        model.set_active_adapter("det")
    model.eval()

    records: list[dict] = []
    rep_probs_all, real_probs_all, rep_gts, rep_preds, real_preds = [], [], [], [], []
    f1_list, iou_list, ur_rep_list, ur_real_list, cff_list = [], [], [], [], []

    try:
        n_batches = (n_total + int(batch_size) - 1) // int(batch_size)
        for start in progress.bar(range(0, n_total, int(batch_size)), total=n_batches, desc=desc,
                                  unit="batch", leave=False):
            end = min(n_total, start + int(batch_size))
            items = [pair_ds[int(i)] for i in sel[start:end]]
            x_real = torch.stack([it["real_image"] for it in items]).to(dev)
            x_rep = torch.stack([it["rep_image"] for it in items]).to(dev)
            xv_real = torch.stack([it["real_vlm_image"] for it in items]).to(dev) if "real_vlm_image" in items[0] else None
            xv_rep = torch.stack([it["rep_vlm_image"] for it in items]).to(dev) if "rep_vlm_image" in items[0] else None

            with _autocast(dev):
                out_r = model.forward_direct_parts(x_real, x_vlm=xv_real, use_prefix_cache=True)
                out_p = model.forward_direct_parts(x_rep, x_vlm=xv_rep, use_prefix_cache=True)

            pr_r_mat = torch.sigmoid(out_r["part_logits"]).cpu().numpy()
            pr_p_mat = torch.sigmoid(out_p["part_logits"]).cpu().numpy()
            g_r = torch.sigmoid(out_r["logit"]).cpu().numpy()
            g_p = torch.sigmoid(out_p["logit"]).cpu().numpy()

            for idx_b, it in enumerate(items):
                gt = parse_gt_regions(it["regions"])
                rp_r = frozenset(r for j, r in enumerate(VALID_REGIONS) if pr_r_mat[idx_b, j] >= thresh)
                rp_p = frozenset(r for j, r in enumerate(VALID_REGIONS) if pr_p_mat[idx_b, j] >= thresh)
                rm_r = region_metrics_single(rp_r, frozenset(), is_real=True)
                rm_p = region_metrics_single(rp_p, gt, is_real=False)

                untouched = frozenset(VALID_REGIONS) - gt
                real_clean = (len(rp_r) == 0) and (float(g_r[idx_b]) < thresh)
                # Khớp CFF của C2 (answer == Yes): rep phải bị gọi là fake ở mức global VÀ chỉ đúng vùng bị sửa.
                rep_hit = (len(rp_p & gt) > 0) and (len(rp_p & untouched) == 0) and (float(g_p[idx_b]) >= thresh)

                f1_list.append(rm_p["f1"])
                iou_list.append(rm_p["iou"])
                ur_rep_list.append(rm_p["ur_hr"])
                ur_real_list.append(rm_r["real_halluc_any"])
                cff_list.append(1.0 if (real_clean and rep_hit) else 0.0)
                rep_probs_all.append(pr_p_mat[idx_b])
                real_probs_all.append(pr_r_mat[idx_b])
                rep_gts.append(gt)
                rep_preds.append(rp_p)
                real_preds.append(rp_r)

                records.append({
                    "tid": it["tid"],
                    "frame_idx": it["frame_idx"],
                    "method": it["method"],
                    "gt_regions": sorted(gt),
                    "real_global_prob": float(g_r[idx_b]),
                    "rep_global_prob": float(g_p[idx_b]),
                    "real_part_probs": {r: float(pr_r_mat[idx_b, j]) for j, r in enumerate(VALID_REGIONS)},
                    "rep_part_probs": {r: float(pr_p_mat[idx_b, j]) for j, r in enumerate(VALID_REGIONS)},
                    "real_pred_regions": sorted(rp_r),
                    "rep_pred_regions": sorted(rp_p),
                    "region_f1": rm_p["f1"],
                    "ur_hr_rep": rm_p["ur_hr"],
                })
    finally:
        if model.cfg.dual_adapter and _has_adapter(model, prev_ad) and model.active_adapter != prev_ad:
            model.set_active_adapter(prev_ad)
        model.train(was_train)

    diag = part_region_diagnostics(rep_preds, rep_gts, real_preds, [str(sorted(p)) for p in rep_preds])
    p_auc_rep, p_auc_pair = {}, {}
    if records:
        rep_mat = np.asarray(rep_probs_all, dtype=np.float64)
        real_mat = np.asarray(real_probs_all, dtype=np.float64)
        for j, r in enumerate(VALID_REGIONS):
            y_r = np.array([r in g for g in rep_gts], dtype=int)
            p_auc_rep[r] = float(stats.auc(y_r, rep_mat[:, j])) if len(np.unique(y_r)) == 2 else float("nan")
            y_p = np.concatenate([y_r, np.zeros(len(real_mat), dtype=int)])
            s_p = np.concatenate([rep_mat[:, j], real_mat[:, j]])
            p_auc_pair[r] = float(stats.auc(y_p, s_p)) if len(np.unique(y_p)) == 2 else float("nan")
    ar_vals = [v for v in p_auc_rep.values() if v == v]
    ap_vals = [v for v in p_auc_pair.values() if v == v]

    summary = {
        "n_pairs": int(len(records)),
        "part_auc_rep": p_auc_rep,
        "part_auc_pair": p_auc_pair,
        "part_auc_rep_macro": float(np.mean(ar_vals)) if ar_vals else float("nan"),
        "part_auc_pair_macro": float(np.mean(ap_vals)) if ap_vals else float("nan"),
        "region_f1": float(np.mean(f1_list)) if f1_list else 0.0,
        "region_iou": float(np.mean(iou_list)) if iou_list else 0.0,
        "ur_hr_rep": float(np.mean(ur_rep_list)) if ur_rep_list else 0.0,
        "ur_hr_real": float(np.mean(ur_real_list)) if ur_real_list else 0.0,
        "cff": float(np.mean(cff_list)) if cff_list else 0.0,
        **diag,
    }
    return summary, records


@torch.inference_mode()
def evaluate_counterfactual_rationales(
    model: CompFFDMLLM,
    pair_ds: CounterfactualPairDataset,
    *,
    batch_size: int = 4,
    max_pairs: int | None = None,
    max_new_tokens: int = 120,
    device=None,
    prompt: str = RATIONALE_PROMPTS[0],
    desc: str = "rationale",
    part_conditioned: bool | None = None,
) -> tuple[dict[str, float], list[dict]]:
    """Chấm Nhóm C2 (Rationale Mode từ `"explain"` hoặc adapter duy nhất) trên cặp `(I_real, I_rep(R))`."""
    dev = torch.device(device or next(model.parameters()).device)
    sel = _spread_indices(len(pair_ds), max_pairs)
    n_total = len(sel)
    was_train = model.training
    prev_ad = model.active_adapter
    use_cond = (
        bool(part_conditioned)
        if part_conditioned is not None
        else bool(model.cfg.part_conditioned_rationale and model.cfg.use_part_probing)
    )
    has_det = model.cfg.dual_adapter and _has_adapter(model, "det")
    has_exp = model.cfg.dual_adapter and _has_adapter(model, "explain")

    records: list[dict] = []
    fmt_flags: list[float] = []
    f1_list, iou_list, ur_rep_list, ur_real_list, cff_list = [], [], [], [], []
    acc_real_list, acc_rep_list = [], []
    rep_preds, rep_gts, real_preds, rep_texts = [], [], [], []

    try:
        n_batches = (n_total + int(batch_size) - 1) // int(batch_size)
        for start in progress.bar(range(0, n_total, int(batch_size)), total=n_batches, desc=desc,
                                  unit="batch", leave=False):
            end = min(n_total, start + int(batch_size))
            items = [pair_ds[int(i)] for i in sel[start:end]]
            x_real = torch.stack([it["real_image"] for it in items]).to(dev)
            x_rep = torch.stack([it["rep_image"] for it in items]).to(dev)
            xv_real = torch.stack([it["real_vlm_image"] for it in items]).to(dev) if "real_vlm_image" in items[0] else None
            xv_rep = torch.stack([it["rep_vlm_image"] for it in items]).to(dev) if "rep_vlm_image" in items[0] else None

            if use_cond:
                if has_det and model.active_adapter != "det":
                    model.set_active_adapter("det")
                model.eval()
                with _autocast(dev):
                    pr_r_out = model.forward_direct_parts(x_real, x_vlm=xv_real, use_prefix_cache=True)
                    pr_p_out = model.forward_direct_parts(x_rep, x_vlm=xv_rep, use_prefix_cache=True)
                prompts_real = [
                    format_part_conditioned_prompt(prompt, {k: float(v[j].item()) for k, v in pr_r_out["probs"].items()})
                    for j in range(len(items))
                ]
                prompts_rep = [
                    format_part_conditioned_prompt(prompt, {k: float(v[j].item()) for k, v in pr_p_out["probs"].items()})
                    for j in range(len(items))
                ]
            else:
                prompts_real = [prompt] * len(items)
                prompts_rep = [prompt] * len(items)

            if has_exp and model.active_adapter != "explain":
                model.set_active_adapter("explain")
            model.eval()

            with _autocast(dev):
                out_real = model.generate_rationale(
                    x_real, prompts_real, x_vlm=xv_real, num_return_sequences=1,
                    do_sample=False, max_new_tokens=max_new_tokens,
                )
                out_rep = model.generate_rationale(
                    x_rep, prompts_rep, x_vlm=xv_rep, num_return_sequences=1,
                    do_sample=False, max_new_tokens=max_new_tokens,
                )

            for it, txt_r, txt_p, prob_r, prob_p in zip(
                items, out_real["texts"], out_rep["texts"], out_real["answer_probs"], out_rep["answer_probs"]
            ):
                gt = parse_gt_regions(it["regions"])
                pr_r = parse_response(txt_r)
                pr_p = parse_response(txt_p)

                fmt_flags.extend([1.0 if pr_r.format_ok else 0.0, 1.0 if pr_p.format_ok else 0.0])
                rm_r = region_metrics_single(pr_r.pred_regions, frozenset(), is_real=True)
                rm_p = region_metrics_single(pr_p.pred_regions, gt, is_real=False)
                cf_r, _ = counterfactual_pair_bonus(pr_r, pr_p, gt)

                f1_list.append(rm_p["f1"] if pr_p.format_ok else 0.0)
                iou_list.append(rm_p["iou"] if pr_p.format_ok else 0.0)
                ur_rep_list.append(rm_p["ur_hr"] if pr_p.format_ok else 1.0)
                ur_real_list.append(rm_r["real_halluc_any"] if pr_r.format_ok else 1.0)
                cff_list.append(1.0 if cf_r >= 1.0 else 0.0)
                acc_real_list.append(1.0 if (pr_r.format_ok and pr_r.answer == "No") else 0.0)
                acc_rep_list.append(1.0 if (pr_p.format_ok and pr_p.answer == "Yes") else 0.0)
                rep_preds.append(pr_p.pred_regions if pr_p.format_ok else frozenset())
                real_preds.append(pr_r.pred_regions if pr_r.format_ok else frozenset())
                rep_gts.append(gt)
                rep_texts.append(txt_p)

                records.append({
                    "tid": it["tid"],
                    "frame_idx": it["frame_idx"],
                    "method": it["method"],
                    "gt_regions": sorted(gt),
                    "de_vis": it["de_vis"],
                    "real_text": txt_r,
                    "real_format_ok": pr_r.format_ok,
                    "real_answer": pr_r.answer,
                    "real_pred_regions": sorted(pr_r.pred_regions),
                    "real_prob": prob_r,
                    "rep_text": txt_p,
                    "rep_format_ok": pr_p.format_ok,
                    "rep_answer": pr_p.answer,
                    "rep_pred_regions": sorted(pr_p.pred_regions),
                    "rep_prob": prob_p,
                    "region_f1": rm_p["f1"],
                    "region_iou": rm_p["iou"],
                    "ur_hr_rep": rm_p["ur_hr"],
                    "cff_hit": bool(cf_r >= 1.0),
                })
    finally:
        if _has_adapter(model, prev_ad) and model.active_adapter != prev_ad:
            model.set_active_adapter(prev_ad)
        model.train(was_train)

    summary = {
        "n_pairs": int(len(records)),
        "fmt_rate": float(np.mean(fmt_flags)) if fmt_flags else 0.0,
        "region_f1": float(np.mean(f1_list)) if f1_list else 0.0,
        "region_iou": float(np.mean(iou_list)) if iou_list else 0.0,
        "ur_hr_rep": float(np.mean(ur_rep_list)) if ur_rep_list else 0.0,
        "ur_hr_real": float(np.mean(ur_real_list)) if ur_real_list else 0.0,
        "cff": float(np.mean(cff_list)) if cff_list else 0.0,
        "rationale_acc_real": float(np.mean(acc_real_list)) if acc_real_list else 0.0,
        "rationale_acc_rep": float(np.mean(acc_rep_list)) if acc_rep_list else 0.0,
    }
    summary.update(part_region_diagnostics(rep_preds, rep_gts, real_preds, rep_texts))
    return summary, records


@torch.inference_mode()
def causal_deletion_faithfulness(
    model: CompFFDMLLM,
    images_rgb: torch.Tensor,
    region_masks: list[dict[str, np.ndarray]],
    *,
    images_vlm: torch.Tensor | None = None,
    max_new_tokens: int = 120,
    seed: int = 0,
    prompt: str = RATIONALE_PROMPTS[0],
) -> dict[str, float]:
    """Đo Causal Deletion Faithfulness trên ảnh giả thật OOD.

    `region_masks` ở lưới 224 (theo `images_rgb`). Mỗi nhánh xoá vùng trên ảnh của chính nó: specialist trên 224,
    VLM trên `images_vlm` (mask phóng nearest). Không resample ảnh nên `base_prob` và ảnh bị xoá cùng độ phân giải."""
    dev = images_rgb.device
    rng = np.random.default_rng(seed)
    was_train = model.training
    prev_ad = model.active_adapter
    model.eval()

    def _delete(img: torch.Tensor, mask_224: np.ndarray) -> torch.Tensor:
        """Tô màu trung bình của chính `img` lên vùng mask, làm trực tiếp ở độ phân giải của `img` (224 hoặc VLM).
        Mask 224 được phóng bằng nearest, không resample ảnh -> base và ảnh bị xoá cùng độ phân giải."""
        hh, ww = img.shape[-2:]
        m = mask_224
        if m.shape != (hh, ww):
            m = cv2.resize(m.astype(np.uint8), (ww, hh), interpolation=cv2.INTER_NEAREST).astype(bool)
        mt = torch.from_numpy(m).to(img.device)
        mean_col = img.mean(dim=(1, 2), keepdim=True)
        return torch.where(mt[None, :, :], mean_col, img).unsqueeze(0)

    try:
        if model.cfg.dual_adapter and _has_adapter(model, "det"):
            model.set_active_adapter("det")
        with _autocast(dev):
            base_prob = torch.sigmoid(model.forward_direct_logit(images_rgb, x_vlm=images_vlm)["logit"]).cpu().numpy()
            if model.cfg.part_conditioned_rationale and model.cfg.use_part_probing:
                dp = model.forward_direct_parts(images_rgb, x_vlm=images_vlm, use_prefix_cache=True)["probs"]
                prompts = [
                    format_part_conditioned_prompt(prompt, {k: float(v[j].item()) for k, v in dp.items()})
                    for j in range(len(images_rgb))
                ]
            else:
                prompts = [prompt] * len(images_rgb)

        if model.cfg.dual_adapter and _has_adapter(model, "explain"):
            model.set_active_adapter("explain")
        with _autocast(dev):
            rat = model.generate_rationale(
                images_rgb, prompts, x_vlm=images_vlm, num_return_sequences=1,
                do_sample=False, max_new_tokens=max_new_tokens,
            )

        if model.cfg.dual_adapter and _has_adapter(model, "det"):
            model.set_active_adapter("det")

        drops_cited, drops_rand = [], []
        for i, txt in enumerate(rat["texts"]):
            pr = parse_response(txt)
            if not pr.format_ok or pr.answer != "Yes" or not pr.pred_regions:
                continue
            rmap = region_masks[i]
            h, w = images_rgb.shape[2], images_rgb.shape[3]
            cited_mask = np.zeros((h, w), dtype=bool)
            for reg in pr.pred_regions:
                if reg in rmap:
                    cited_mask |= np.asarray(rmap[reg], dtype=bool)
            area = int(cited_mask.sum())
            if area == 0:
                continue

            side = max(4, min(h, w, int(round(np.sqrt(area)))))
            y0 = int(rng.integers(0, max(1, h - side + 1)))
            x0 = int(rng.integers(0, max(1, w - side + 1)))
            rand_mask = np.zeros((h, w), dtype=bool)
            rand_mask[y0:y0 + side, x0:x0 + side] = True

            x_cited, x_rand = _delete(images_rgb[i], cited_mask), _delete(images_rgb[i], rand_mask)
            if images_vlm is not None:
                v_cited, v_rand = _delete(images_vlm[i], cited_mask), _delete(images_vlm[i], rand_mask)
            else:
                v_cited = v_rand = None

            with _autocast(dev):
                p_cited = float(torch.sigmoid(model.forward_direct_logit(x_cited, x_vlm=v_cited)["logit"]).item())
                p_rand = float(torch.sigmoid(model.forward_direct_logit(x_rand, x_vlm=v_rand)["logit"]).item())
            drops_cited.append(float(base_prob[i] - p_cited))
            drops_rand.append(float(base_prob[i] - p_rand))
    finally:
        if _has_adapter(model, prev_ad) and model.active_adapter != prev_ad:
            model.set_active_adapter(prev_ad)
        model.train(was_train)

    n = len(drops_cited)
    dc = float(np.mean(drops_cited)) if n else 0.0
    dr = float(np.mean(drops_rand)) if n else 0.0
    return {"n_evaluated": int(n), "delta_p_cited": dc, "delta_p_random": dr, "causal_gap": dc - dr}


def _result_markdown(res: dict, name: str) -> str:
    lines = [f"# Kết quả MLLM run `{name}`", ""]
    lines.append("| dataset | n_frames | AUC_frame | AUC_video | AP | ECE ↓ | FPR@95 ↓ | bACC(t0) | bACC(t_val) | SPEC(t_val) | ECE_cal ↓ | AUC_max_part | AUC_blend |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    f = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"
    for ds, blk in res.get("datasets", {}).items():
        if not isinstance(blk, dict) or "skipped" in blk:
            continue
        cb = blk.get("calib") or {}
        lines.append(
            f"| {ds} | {blk.get('n_frames', 0)} | {f(blk.get('auc'))} | {f(blk.get('auc_video'))} | "
            f"{f(blk.get('ap'))} | {f(blk.get('ece'))} | {f(blk.get('fpr_at_tpr95'))} | "
            f"{f(blk.get('bacc'))} | {f(cb.get('bacc'))} | {f(cb.get('spec'))} | {f(cb.get('ece'))} | "
            f"{f(blk.get('auc_max_part'))} | {f(blk.get('auc_blend'))} |"
        )

    if "rep_test_part_probing" in res:
        p = res["rep_test_part_probing"]
        regs = list(p.get("part_auc_rep", VALID_REGIONS))
        lines += [
            "",
            "## Đánh giá Khoanh vùng Trực tiếp (`rep_test`, Nhóm C1 — Direct Part-Probing `" + '"det"' + "`)",
            "",
            f"> {REP_TEST_NOTE}",
            "",
            "| n_pairs | Part-AUC (rep) ↑ | Part-AUC (pair) ↑ | Part-bACC (rep) ↑ | Region-F1 ↑ | UR-HR (rep) ↓ | UR-HR (real) ↓ | CFF ↑ |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| {p['n_pairs']} | {f(p.get('part_auc_rep_macro'))} | {f(p.get('part_auc_pair_macro'))} | "
            f"{f(p.get('part_bacc_rep_macro'))} | {f(p.get('region_f1'))} | "
            f"{f(p.get('ur_hr_rep'))} | {f(p.get('ur_hr_real'))} | {f(p.get('cff'))} |",
            "",
            "| | " + " | ".join(regs) + " | macro |",
            "|---|" + "---:|" * (len(regs) + 1),
            "| Part-AUC (rep) | " + " | ".join(f(p["part_auc_rep"].get(k)) for k in regs) + f" | {f(p.get('part_auc_rep_macro'))} |",
            "| Part-bACC (rep) | " + " | ".join(f(p["part_bacc_rep"].get(k)) for k in regs) + f" | {f(p.get('part_bacc_rep_macro'))} |",
        ]

    if "rep_test_rationale" in res:
        r = res["rep_test_rationale"]
        lines += [
            "",
            "## Đánh giá Giải thích & Chống Ảo giác (`rep_test`, Nhóm C2 — Rationale Mode)",
            "",
            f"> {REP_TEST_NOTE}",
            "",
            "| n_pairs | Fmt% ↑ | Region-F1 ↑ | Region-IoU ↑ | UR-HR (rep) ↓ | UR-HR (real) ↓ | CFF ↑ |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            f"| {r['n_pairs']} | {r['fmt_rate']:.4f} | {r['region_f1']:.4f} | {r['region_iou']:.4f} | "
            f"{r['ur_hr_rep']:.4f} | {r['ur_hr_real']:.4f} | {r['cff']:.4f} |",
        ]
        if "part_bacc_rep" in r:
            regs = list(r["part_bacc_rep"])
            lines += [
                "",
                "### Khoanh vùng theo từng bộ phận (bộ đoán hằng số luôn = 0.5000)",
                "",
                "| | " + " | ".join(regs) + " | macro |",
                "|---|" + "---:|" * (len(regs) + 1),
                "| bACC (rep) | " + " | ".join(f(r["part_bacc_rep"][k]) for k in regs)
                + f" | {f(r['part_bacc_rep_macro'])} |",
                "| bACC (rep + real) | " + " | ".join(f(r["part_bacc_pair"][k]) for k in regs)
                + f" | {f(r['part_bacc_pair_macro'])} |",
                "",
                f"Region-F1 = {r['region_f1']:.4f} so với **Region-F1 tốt nhất của tập vùng hằng số = "
                f"{r['region_f1_const_best']:.4f}**. Đa dạng đầu ra trên rep: "
                f"{r['n_distinct_rep_text']} text khác nhau, {r['n_distinct_rep_regions']} tập vùng khác nhau "
                f"/ {r['n_pairs']} cặp.",
            ]
    return "\n".join(lines) + "\n"


def _cfg_from_run_info(info: dict, data_root=None, specialist_run=None) -> MLLMConfig:
    d = dict(info["config"])
    for k in ("data_root", "specialist_run", "ckpt_root", "init_from"):
        if d.get(k) is not None:
            d[k] = Path(d[k])
    if data_root is not None:
        d["data_root"] = Path(data_root)
    if specialist_run is not None:
        d["specialist_run"] = Path(specialist_run)
    for k in ("lora_targets", "vlm_image_mean", "vlm_image_std",
              "vision_lora_targets", "specialist_tap_layers", "s1_part_weight_clip"):
        if d.get(k) is not None:
            d[k] = tuple(d[k])
    return MLLMConfig(**d)


def evaluate_mllm_run(
    run_dir,
    *,
    data_root=None,
    specialist_run=None,
    datasets: tuple[str, ...] = ("val", "ffpp_test", "celebdf"),
    eval_rep_test: bool = False,
    max_rep_pairs: int | None = None,
    device=None,
    batch_size: int | None = None,
    bootstrap_n: int = 1000,
    model: CompFFDMLLM | None = None,
    ckpt: str = "best",
) -> Path:
    """Chấm checkpoint `ckpt/` (mặc định `best/`) của một run MLLM (Direct Mode + Part-Probing + Rationale Mode)."""
    sfx = "" if ckpt == "best" else f"_{ckpt}"
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    cfg = _cfg_from_run_info(info, data_root=data_root, specialist_run=specialist_run)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    bs = int(batch_size) if batch_size is not None else cfg.eval_batch_size

    ckpt_dir = run_dir / ckpt
    avail_adapters: list[str] = []
    if model is None:
        tok = load_tokenizer(cfg)
        model = CompFFDMLLM(cfg, tokenizer=tok, device=dev)
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Thiếu thư mục checkpoint {ckpt_dir}")
        avail_adapters = model.available_adapters_in_ckpt(ckpt_dir)
        model.load_trainable(ckpt_dir)
    else:
        avail_adapters = model.available_adapters_in_ckpt(ckpt_dir) if ckpt_dir.exists() else (
            list(model.vlm.peft_config.keys()) if hasattr(model.vlm, "peft_config") else []
        )
    model.eval()

    score_dfs: dict[str, tuple[pd.DataFrame, int]] = {}
    for ds in datasets:
        df, dropped = load_eval_frames(cfg.data_root, ds)
        df = df.copy()
        sc = score_frames_direct(
            model, df, bs, dev, cfg.num_workers, desc=f"mllm eval {ds}",
            return_parts=cfg.use_part_probing,
        )
        if isinstance(sc, dict):
            for col, arr in sc.items():
                df[col] = arr.astype("float64")
            save_cols = _SCORE_COLS + ["logit_max_part"] + [f"logit_{r}" for r in VALID_REGIONS]
        else:
            df["logit"] = sc.astype("float64")
            save_cols = _SCORE_COLS
        write_parquet_atomic(df[save_cols].reset_index(drop=True), run_dir / f"scores_{ds}{sfx}.parquet")
        score_dfs[ds] = (df, dropped)

    cal = None
    cal_src = None
    vdf = None
    if "val" in score_dfs:
        vdf, cal_src = score_dfs["val"][0], "val"
    elif (run_dir / f"scores_val{sfx}.parquet").exists():
        vdf, cal_src = pd.read_parquet(run_dir / f"scores_val{sfx}.parquet"), f"val (scores_val{sfx}.parquet có sẵn)"
    blend_alpha = None
    if vdf is not None and vdf["label"].nunique() == 2:
        cal = calib.fit_calibration(vdf["logit"].to_numpy(), vdf["label"].to_numpy())
        if "logit_max_part" in vdf.columns:
            vy = vdf["label"].to_numpy(int)
            zg = vdf["logit"].to_numpy(np.float64)
            zmp = vdf["logit_max_part"].to_numpy(np.float64)
            best_a, best_auc = 1.0, -1.0
            for a in (0.0, 0.25, 0.5, 0.75, 1.0):
                auc_a = float(stats.auc(vy, a * zg + (1.0 - a) * zmp))
                if auc_a > best_auc:
                    best_auc, best_a = auc_a, a
            blend_alpha = best_a
    else:
        cal_src = None

    ds_results: dict = {}
    for ds, (df, dropped) in score_dfs.items():
        blk = evaluate_scores_df(df, dropped, cal=cal, bootstrap_n=bootstrap_n, blend_alpha=blend_alpha)
        if ds == "ffpp_test":
            blk["auc_per_method"] = metrics.auc_per_method(df)
        ds_results[ds] = blk

    res: dict = {
        "run_name": cfg.run_name,
        "ckpt": ckpt,
        "vlm_name": cfg.vlm_name,
        "fusion_mode": model.fusion_mode,
        "use_specialist": cfg.use_specialist,
        "calibration_fit_on": cal_src,
        "calibration": cal,
        "blend_alpha": blend_alpha,
        "datasets": ds_results,
    }

    if eval_rep_test:
        vlm_sz = (
            getattr(model.adapter, "img_size", None)
            if (cfg.vlm_native_resize and model.adapter.has_vision)
            else None
        )
        pair_ds = CounterfactualPairDataset(
            cfg.data_root, seed=cfg.seed, stage="eval", raw_split="test",
            aug_manifest="manifest_aug_test", filter_rep=False, vlm_image_size=vlm_sz,
        )
        if cfg.use_part_probing:
            pp_sum, _ = evaluate_part_probing(
                model, pair_ds, batch_size=bs, max_pairs=max_rep_pairs, device=dev, desc="rep_test part probing",
            )
            res["rep_test_part_probing"] = pp_sum
            res["rep_test_note"] = REP_TEST_NOTE

        run_rationale = (not cfg.dual_adapter) or ("explain" in avail_adapters)
        if run_rationale:
            rat_sum, rat_recs = evaluate_counterfactual_rationales(
                model, pair_ds, batch_size=cfg.rationale_batch_size, max_pairs=max_rep_pairs,
                max_new_tokens=cfg.grpo_max_new_tokens, device=dev, desc="rep_test rationale",
            )
            res["rep_test_rationale"] = rat_sum
            res["rep_test_note"] = REP_TEST_NOTE
            lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in rat_recs) + ("\n" if rat_recs else "")
            atomic_write_bytes(run_dir / f"rationales_rep_test{sfx}.jsonl", lines.encode("utf-8"))

    out_p = run_dir / f"result_mllm{sfx}.json"
    if out_p.exists():
        old_res = json.loads(out_p.read_text(encoding="utf-8"))
        merged_ds = dict(old_res.get("datasets") or {})
        merged_ds.update(res["datasets"])
        res["datasets"] = merged_ds
        if not eval_rep_test:
            for k in ("rep_test_part_probing", "rep_test_rationale", "rep_test_note"):
                if k in old_res:
                    res[k] = old_res[k]
    atomic_write_bytes(run_dir / f"result_mllm{sfx}.md", _result_markdown(res, cfg.run_name + sfx).encode("utf-8"))
    write_json_atomic(res, out_p)
    return out_p
