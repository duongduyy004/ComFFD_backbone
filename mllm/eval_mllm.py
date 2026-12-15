"""Đánh giá đầy đủ 3 nhóm metrics cho `detector/mllm`:

1. Nhóm A (Detection — Direct Mode): `auc`, `auc_video`, `auc_ci95`, `auc_video_ci95`, `ap`, `ap_video`, `auc_per_method`.
   Xuất đúng `scores_{dataset}.parquet` tương thích 100% với `ffd.metrics` và `ffd.calib`.
2. Nhóm B (Calibration & Thresholding — Direct Mode): `ece`, `bacc`, `macro_f1`, `spec`, `fpr_at_tpr95` (frame & video)
   ở cả ngưỡng `t=0` lẫn ngưỡng `t_val` (fit nhiệt độ `T` và Youden `tau` CHỈ trên `FF++ val`).
3. Nhóm C (Explainability & Anti-Hallucination — Rationale Mode): `fmt_rate`, `region_f1`, `region_iou`,
   `ur_hr_rep`, `ur_hr_real`, `cff` (trên `rep_test`), và `causal_deletion_faithfulness` (trên ảnh giả thật OOD).

Ngoại lệ có chủ đích với nguyên tắc 3 của CLAUDE.md ("test không dùng mask, annotation hay ảnh ghép cặp"):
`rep_test` dùng ảnh ghép cặp `(I_real, I_rep(R))` và annotation vùng trên các video thuộc split test của FF++.
Đây là bộ CHẨN ĐOÁN giải thích (Nhóm C), KHÔNG phải test detection: không dùng để chọn ngưỡng, hyperparameter
hay checkpoint, không trộn vào Nhóm A/B, và báo cáo tách riêng kèm ghi chú này (`res["rep_test_note"]`).
Nhóm A/B trên `ffpp_test` vẫn tuân thủ đầy đủ nguyên tắc 3.

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score, roc_curve

from ffd import calib, metrics, progress, stats
from ffd.io_utils import atomic_write_bytes, write_json_atomic, write_parquet_atomic
from .config import MLLMConfig, load_mllm_config
from .data import CounterfactualPairDataset, EvalFrameDataset, load_eval_frames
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
                       cal: dict | None = None, bootstrap_n: int = 1000) -> dict:
    """Tính trọn bộ Nhóm A + Nhóm B từ DataFrame `[video_id, label, logit]` (và `method` nếu có)."""
    base = metrics.frame_block(df, n_videos_dropped)
    y = df["label"].to_numpy(dtype=int)
    z = df["logit"].to_numpy(dtype=np.float64)
    prob = expit(z)

    vs = stats.video_scores(df)
    vy = vs["label"].to_numpy(dtype=int)
    vz = vs["score"].to_numpy(dtype=np.float64)
    vprob = expit(vz)

    # Bootstrap CI 95% cấp video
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


@torch.inference_mode()
def score_frames_direct(model: CompFFDMLLM, df: pd.DataFrame, batch_size: int, device,
                        num_workers: int = 0, desc: str = "eval direct") -> np.ndarray:
    """Chấm Direct Mode (`z = logit('Yes') - logit('No')`) cho từng dòng `df`."""
    ds = EvalFrameDataset(df["path"])
    loader = torch.utils.data.DataLoader(
        ds, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers),
        pin_memory=(torch.device(device).type == "cuda"),
    )
    was = model.training
    model.eval()
    outs: list[torch.Tensor] = []
    try:
        for x in progress.bar(loader, desc=desc, unit="batch", leave=False):
            x = x.to(device, non_blocking=True)
            with _autocast(device):
                outs.append(model.forward_direct_logit(x, prompt=DIRECT_PROMPT)["logit"].detach().float())
    finally:
        model.train(was)
    return torch.cat(outs).cpu().numpy() if outs else np.zeros(0, dtype=np.float32)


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
) -> tuple[dict[str, float], list[dict]]:
    """Chấm Nhóm C (`fmt_rate`, `region_f1`, `region_iou`, `ur_hr_rep`, `ur_hr_real`, `cff`) trên cặp `(I_real, I_rep(R))`."""
    dev = torch.device(device or next(model.parameters()).device)
    n_total = len(pair_ds) if max_pairs is None else min(len(pair_ds), int(max_pairs))
    was = model.training
    model.eval()

    records: list[dict] = []
    fmt_flags: list[float] = []
    f1_list, iou_list, ur_rep_list, ur_real_list, cff_list = [], [], [], [], []
    acc_real_list, acc_rep_list = [], []

    try:
        n_batches = (n_total + int(batch_size) - 1) // int(batch_size)
        for start in progress.bar(range(0, n_total, int(batch_size)), total=n_batches, desc=desc,
                                  unit="batch", leave=False):
            end = min(n_total, start + int(batch_size))
            items = [pair_ds[i] for i in range(start, end)]
            x_real = torch.stack([it["real_image"] for it in items]).to(dev)
            x_rep = torch.stack([it["rep_image"] for it in items]).to(dev)
            prompts = [prompt] * len(items)

            with _autocast(dev):
                out_real = model.generate_rationale(
                    x_real, prompts, num_return_sequences=1, do_sample=False, max_new_tokens=max_new_tokens
                )
                out_rep = model.generate_rationale(
                    x_rep, prompts, num_return_sequences=1, do_sample=False, max_new_tokens=max_new_tokens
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
        model.train(was)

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
    return summary, records


@torch.inference_mode()
def causal_deletion_faithfulness(
    model: CompFFDMLLM,
    images_rgb: torch.Tensor,
    region_masks: list[dict[str, np.ndarray]],
    *,
    max_new_tokens: int = 120,
    seed: int = 0,
    prompt: str = RATIONALE_PROMPTS[0],
) -> dict[str, float]:
    """Đo Causal Deletion Faithfulness trên ảnh giả thật OOD (Celeb-DF / DFDC):
    1) Sinh Rationale -> trích `pred_regions`.
    2) So sánh độ sụt giảm `p_fake` (Direct Mode) khi che mờ vùng MLLM nêu vs che vùng ngẫu nhiên cùng diện tích."""
    dev = images_rgb.device
    rng = np.random.default_rng(seed)
    was = model.training
    model.eval()
    try:
        with _autocast(dev):
            base_prob = torch.sigmoid(model.forward_direct_logit(images_rgb)["logit"]).cpu().numpy()
            rat = model.generate_rationale(
                images_rgb, [prompt] * len(images_rgb), num_return_sequences=1,
                do_sample=False, max_new_tokens=max_new_tokens,
            )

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

            # Tạo mask ngẫu nhiên cùng diện tích (hình chữ nhật gần vuông nằm trong ảnh)
            side = max(4, min(h, w, int(round(np.sqrt(area)))))
            y0 = int(rng.integers(0, max(1, h - side + 1)))
            x0 = int(rng.integers(0, max(1, w - side + 1)))
            rand_mask = np.zeros((h, w), dtype=bool)
            rand_mask[y0:y0 + side, x0:x0 + side] = True

            img = images_rgb[i]
            mean_col = img.mean(dim=(1, 2), keepdim=True)
            mc = torch.from_numpy(cited_mask).to(dev)
            mr = torch.from_numpy(rand_mask).to(dev)
            x_cited = torch.where(mc[None, :, :], mean_col, img).unsqueeze(0)
            x_rand = torch.where(mr[None, :, :], mean_col, img).unsqueeze(0)

            with _autocast(dev):
                p_cited = float(torch.sigmoid(model.forward_direct_logit(x_cited)["logit"]).item())
                p_rand = float(torch.sigmoid(model.forward_direct_logit(x_rand)["logit"]).item())
            drops_cited.append(float(base_prob[i] - p_cited))
            drops_rand.append(float(base_prob[i] - p_rand))
    finally:
        model.train(was)

    n = len(drops_cited)
    dc = float(np.mean(drops_cited)) if n else 0.0
    dr = float(np.mean(drops_rand)) if n else 0.0
    return {"n_evaluated": int(n), "delta_p_cited": dc, "delta_p_random": dr, "causal_gap": dc - dr}


def _result_markdown(res: dict, name: str) -> str:
    lines = [f"# Kết quả MLLM run `{name}`", ""]
    lines.append("| dataset | n_frames | AUC_frame | AUC_video | AP | ECE ↓ | FPR@95 ↓ | bACC(t0) | bACC(t_val) | SPEC(t_val) | ECE_cal ↓ |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds, blk in res.get("datasets", {}).items():
        if not isinstance(blk, dict) or "skipped" in blk:
            continue
        cb = blk.get("calib") or {}
        f = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"
        lines.append(
            f"| {ds} | {blk.get('n_frames', 0)} | {f(blk.get('auc'))} | {f(blk.get('auc_video'))} | "
            f"{f(blk.get('ap'))} | {f(blk.get('ece'))} | {f(blk.get('fpr_at_tpr95'))} | "
            f"{f(blk.get('bacc'))} | {f(cb.get('bacc'))} | {f(cb.get('spec'))} | {f(cb.get('ece'))} |"
        )
    if "rep_test_rationale" in res:
        r = res["rep_test_rationale"]
        lines += [
            "",
            "## Đánh giá Giải thích & Chống Ảo giác (`rep_test`, Rationale Mode)",
            "",
            f"> {REP_TEST_NOTE}",
            "",
            "| n_pairs | Fmt% ↑ | Region-F1 ↑ | Region-IoU ↑ | UR-HR (rep) ↓ | UR-HR (real) ↓ | CFF ↑ |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            f"| {r['n_pairs']} | {r['fmt_rate']:.4f} | {r['region_f1']:.4f} | {r['region_iou']:.4f} | "
            f"{r['ur_hr_rep']:.4f} | {r['ur_hr_real']:.4f} | {r['cff']:.4f} |",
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
    for k in ("lora_targets", "vlm_image_mean", "vlm_image_std"):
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
    """Chấm checkpoint `ckpt/` (mặc định `best/`) của một run MLLM (Direct Mode + tùy chọn Rationale Mode trên `rep_test`).
    Ghi `scores_{ds}{sfx}.parquet`, `result_mllm{sfx}.md`, `result_mllm{sfx}.json`, với `sfx = ""` khi `ckpt == "best"`,
    ngược lại `sfx = "_<ckpt>"` (không ghi đè kết quả của `best/`)."""
    sfx = "" if ckpt == "best" else f"_{ckpt}"
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    cfg = _cfg_from_run_info(info, data_root=data_root, specialist_run=specialist_run)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    bs = int(batch_size) if batch_size is not None else cfg.eval_batch_size

    if model is None:
        tok = load_tokenizer(cfg)
        model = CompFFDMLLM(cfg, tokenizer=tok, device=dev)
        best_dir = run_dir / ckpt
        if not best_dir.exists():
            raise FileNotFoundError(f"Thiếu thư mục checkpoint {best_dir}")
        model.load_trainable(best_dir)
    model.eval()

    score_dfs: dict[str, tuple[pd.DataFrame, int]] = {}
    for ds in datasets:
        df, dropped = load_eval_frames(cfg.data_root, ds)
        df = df.copy()
        df["logit"] = score_frames_direct(model, df, bs, dev, cfg.num_workers, desc=f"mllm eval {ds}").astype("float64")
        write_parquet_atomic(df[_SCORE_COLS].reset_index(drop=True), run_dir / f"scores_{ds}{sfx}.parquet")
        score_dfs[ds] = (df, dropped)

    # Calib (T, tau) CHỈ fit trên FF++ val: lấy từ lượt chấm này, hoặc từ `scores_val.parquet` đã có của cùng run
    # (khi chỉ chấm thêm tập OOD mới, vd `--datasets dfd`).
    cal = None
    cal_src = None
    vdf = None
    if "val" in score_dfs:
        vdf, cal_src = score_dfs["val"][0], "val"
    elif (run_dir / f"scores_val{sfx}.parquet").exists():
        vdf, cal_src = pd.read_parquet(run_dir / f"scores_val{sfx}.parquet"), f"val (scores_val{sfx}.parquet có sẵn)"
    if vdf is not None and vdf["label"].nunique() == 2:
        cal = calib.fit_calibration(vdf["logit"].to_numpy(), vdf["label"].to_numpy())
    else:
        cal_src = None

    ds_results: dict = {}
    for ds, (df, dropped) in score_dfs.items():
        blk = evaluate_scores_df(df, dropped, cal=cal, bootstrap_n=bootstrap_n)
        if ds == "ffpp_test":
            blk["auc_per_method"] = metrics.auc_per_method(df)
        ds_results[ds] = blk

    res = {
        "run_name": cfg.run_name,
        "ckpt": ckpt,
        "vlm_name": cfg.vlm_name,
        "use_specialist": cfg.use_specialist,
        "calibration_fit_on": cal_src,
        "calibration": cal,
        "datasets": ds_results,
    }

    if eval_rep_test:
        pair_ds = CounterfactualPairDataset(
            cfg.data_root, seed=cfg.seed, stage="eval", raw_split="test",
            aug_manifest="manifest_aug_test", filter_rep=False,
        )
        rat_sum, rat_recs = evaluate_counterfactual_rationales(
            model, pair_ds, batch_size=cfg.rationale_batch_size, max_pairs=max_rep_pairs,
            max_new_tokens=cfg.grpo_max_new_tokens, device=dev, desc="rep_test rationale",
        )
        res["rep_test_rationale"] = rat_sum
        res["rep_test_note"] = REP_TEST_NOTE
        lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in rat_recs) + ("\n" if rat_recs else "")
        atomic_write_bytes(run_dir / f"rationales_rep_test{sfx}.jsonl", lines.encode("utf-8"))

    # Gộp với kết quả cũ của cùng run: tập đã chấm trước đó (không chấm lại lần này) được giữ nguyên
    out_p = run_dir / f"result_mllm{sfx}.json"
    if out_p.exists():
        old_res = json.loads(out_p.read_text(encoding="utf-8"))
        merged_ds = dict(old_res.get("datasets") or {})
        merged_ds.update(res["datasets"])
        res["datasets"] = merged_ds
        if not eval_rep_test:
            for k in ("rep_test_rationale", "rep_test_note"):
                if k in old_res:
                    res[k] = old_res[k]
    atomic_write_bytes(run_dir / f"result_mllm{sfx}.md", _result_markdown(res, cfg.run_name + sfx).encode("utf-8"))
    write_json_atomic(res, out_p)
    return out_p
