"""Thu nhỏ LoRA lúc inference: W' = W + alpha * (lora_alpha/r) * B@A, alpha trong GRID = {0.25, 0.5, 0.75, 1.0}.

Suy diễn của ta (kiểu WiSE-FT áp lên LoRA), chưa có nguồn; xem `de_xuat_giam_fp_real_2026-11-28.md` mục 1.3.
Không đụng best.pt, không ghi đè scores/result gốc. Đầu ra: <run>/lora_scale/a{alpha:.2f}/scores_*.parquet
(cùng cột với evaluate.py) và <run>/lora_scale/choice.json.

Hai giai đoạn, tách để không nhìn Celeb-DF khi chọn alpha (chống leakage):
- select: chỉ chấm FF++ val ở mọi alpha; chọn alpha NHỎ NHẤT có AUC video val >= AUC video(alpha=1) - TOL;
  ghi choice.json (kèm ngưỡng Youden val từng alpha, vì thang logit đổi theo alpha).
- final: đọc choice.json, chấm ffpp_test + celebdf tại alpha đã chọn. Không có choice.json -> SystemExit.

Chạy: python -m ffd.cli lora-scale select --run <run_dir> [--data-root D]
      python -m ffd.cli lora-scale final  --run <run_dir> [--data-root D]
Trạng thái: chưa chạy thử trên GPU.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from . import evaluate as E
from .config import config_hash
from .data import ffpp as D
from .io_utils import write_json_atomic, write_parquet_atomic
from .model import Detector
from .train import score_frames

GRID = (0.25, 0.5, 0.75, 1.0)
TOL = 0.005  # AUC video val được phép giảm so với alpha=1


def load_model(run: Path, data_root=None, device=None):
    """Dựng Detector + nạp best.pt, kiểm hash như evaluate_run. Trả (model, cfg)."""
    for n in ("done.flag", "best.pt", "run_info.json"):
        if not (run / n).exists():
            raise ValueError(f"Thiếu {n} trong {run}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    cfg = E._cfg_from_info(info, data_root)
    if config_hash(cfg) != info.get("config_hash"):
        raise ValueError("config_hash dựng lại khác run_info")
    rec = info.get("data_hashes")
    if not rec:
        raise ValueError("run_info thiếu data_hashes")
    now = D.data_hashes(cfg.data_root)
    if now["manifest_sha256"]["raw"] != (rec.get("manifest_sha256") or {}).get("raw"):
        raise ValueError("manifest_raw khác lúc train")
    if now["params_json_sha256"] != rec.get("params_json_sha256"):
        raise ValueError("params.json khác lúc train")
    torch.manual_seed(cfg.seed)
    model = Detector(cfg).to(device)
    if model.trunk.commit != info.get("model_commit"):
        raise ValueError("commit model khác lúc train")
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model.load_trainable(ck["trainable"])
    model.eval()
    return model, cfg, device


def make_scaler(model):
    """Trả set_alpha(a): scaling mọi lớp LoRA = scaling gốc * a (đọc gốc một lần, nên gọi lặp không cộng dồn)."""
    layers = [m for m in model.modules() if hasattr(m, "scaling") and hasattr(m, "lora_A")]
    if not layers:
        raise RuntimeError("không thấy lớp LoRA nào (peft đổi API?)")
    base = [dict(m.scaling) for m in layers]

    def set_alpha(a: float):
        for m, b in zip(layers, base):
            for k in m.scaling:
                m.scaling[k] = b[k] * a
    return set_alpha


def video_auc(df: pd.DataFrame) -> float:
    g = df.groupby("video_id").agg(label=("label", "first"), s=("logit", "mean"))
    return float(roc_auc_score(g.label, g.s))


def youden(df: pd.DataFrame) -> float:
    fpr, tpr, th = roc_curve(df.label.values, df.logit.values)
    return float(th[np.argmax(tpr - fpr)])


def _score(model, cfg, ds, device, bs, desc) -> pd.DataFrame:
    df, _ = E._frames_of(cfg, ds)  # allow_read("eval", ...) gọi bên trong
    df = df.copy()
    df["logit"] = score_frames(model, df, bs, device, cfg.num_workers, desc).astype("float64")
    return df[E._SCORE_COLS].reset_index(drop=True)


def _out(run: Path, a: float) -> Path:
    d = run / "lora_scale" / f"a{a:.2f}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def select(run, data_root=None, batch_size: int = 32) -> Path:
    """Chấm FF++ val ở mọi alpha, chọn alpha theo luật đặt trước, ghi choice.json."""
    run = Path(run)
    model, cfg, device = load_model(run, data_root)
    set_alpha = make_scaler(model)
    rows = {}
    for a in GRID:
        set_alpha(a)
        df = _score(model, cfg, "val", device, batch_size, f"val a={a}")
        write_parquet_atomic(df, _out(run, a) / "scores_val.parquet")
        rows[a] = {"alpha": a, "auc_video_val": video_auc(df), "auc_frame_val": float(roc_auc_score(df.label, df.logit)),
                   "t_youden_val": youden(df)}
    ref = rows[1.0]["auc_video_val"]
    chosen = min(a for a in GRID if rows[a]["auc_video_val"] >= ref - TOL)  # alpha=1 luôn thỏa
    res = {"rule": f"alpha nhỏ nhất có AUC video val >= AUC video(alpha=1) - {TOL}", "grid": list(GRID),
           "chosen_alpha": chosen, "per_alpha": [rows[a] for a in GRID]}
    p = run / "lora_scale" / "choice.json"
    write_json_atomic(res, p)
    print(json.dumps(res, indent=1))
    return p


def final(run, data_root=None, batch_size: int = 32) -> Path:
    """Chấm ffpp_test + celebdf tại alpha đã chọn ở select."""
    run = Path(run)
    ch = run / "lora_scale" / "choice.json"
    if not ch.exists():
        raise SystemExit("chưa có choice.json: chạy `select` trước (không chọn alpha bằng test/Celeb-DF)")
    a = float(json.loads(ch.read_text(encoding="utf-8"))["chosen_alpha"])
    model, cfg, device = load_model(run, data_root)
    make_scaler(model)(a)
    out = _out(run, a)
    for ds in ("ffpp_test", "celebdf"):
        if ds == "celebdf" and not (D.celebdf_dir(cfg.data_root) / "manifest.parquet").exists():
            print("bỏ qua celebdf: thiếu manifest")
            continue
        df = _score(model, cfg, ds, device, batch_size, f"{ds} a={a}")
        write_parquet_atomic(df, out / f"scores_{ds}.parquet")
        print(f"{ds}: AUC frame {roc_auc_score(df.label, df.logit):.4f}, AUC video {video_auc(df):.4f}")
    print(f"xong alpha={a}. Ngưỡng Youden lấy từ {out / 'scores_val.parquet'} (không lấy từ test/Celeb-DF).")
    return out
