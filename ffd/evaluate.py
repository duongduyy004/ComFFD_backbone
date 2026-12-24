"""Chấm điểm best.pt của một run trên FF++ val, FF++ test, Celeb-DF; ghi `scores_{dataset}.parquet`, `result.json`
và `result.md` (bảng ACC/AUC/PREC/RECALL/F1 từng dataset), in bảng cột cố định ra stdout.

Quy ước:
- Cần `done.flag`, `best.pt`, `run_info.json`; Detector dựng lại từ `run_info["config"]`, commit trunk phải bằng
  `model_commit`; `manifest_sha256.raw`, `params_json_sha256` (và manifest Celeb-DF nếu lúc train đã có) của data
  hiện tại phải bằng giá trị lúc train (lệch -> ValueError). Mọi kiểm này chạy trước khi chấm: lỗi thì không ghi gì.
- Chấm Celeb-DF -> `config.manifest_sha256.celebdf` = hash manifest Celeb-DF hiện tại (provenance).
- `allow_read("eval", ...)` gọi ngay trước khi mở từng nguồn (ffpp_val / ffpp_test / celebdf).
- scores_{dataset}.parquet: video_id, frame_idx, label, method, logit (dataset ∈ val, ffpp_test, celebdf).
- Dataset không nằm trong `datasets` -> không có khóa trong result.json; celebdf thiếu dữ liệu ->
  {"skipped": "không có <data_root>/celebdf/manifest.parquet"}.
- run_info có `aug_stats` (arm raw_rep) -> chép nguyên vào result.json.
- result.md ghi nguyên tử TRƯỚC result.json (có result.json thì đã có result.md).
Trạng thái: chưa chạy thử trên GPU.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from . import metrics, tables
from .backbone import cast_frozen_bf16
from .config import TrainConfig, config_hash, drop_removed_keys, run_name_of
from .data import ffpp as D
from .guards import allow_read
from .io_utils import write_json_atomic, write_parquet_atomic
from .model import Detector
from .train import score_frames

DATASETS = ("val", "ffpp_test", "celebdf")
EXTERNAL = ("DFD", "UADFV", "WildDeepFake")  # do preprocessing/{dfd,uadfv,wilddeepfake}.py sinh, cùng định dạng với celebdf/
_GUARD = {"val": "ffpp_val", "ffpp_test": "ffpp_test", "celebdf": "celebdf"}
_SCORE_COLS = ["video_id", "frame_idx", "label", "method", "logit"]


def _cfg_from_info(info: dict, data_root=None) -> TrainConfig:
    d = info.get("config")
    if not d:
        raise ValueError("run_info.json không có khóa 'config'; không dựng lại được Detector")
    d = drop_removed_keys(d, "run_info.json")  # run cũ còn feat_norm/select_metric (giá trị mặc định)
    for k in ("data_root", "ckpt_root"):
        if d.get(k) is not None:
            d[k] = Path(d[k])
    if data_root is not None:  # eval trên máy khác: đường dẫn thay, nội dung vẫn phải trùng (kiểm hash)
        d["data_root"] = Path(data_root)
    for k in ("lora_targets", "tap_layers"):
        d[k] = tuple(d.get(k, ()))
    for k in ("image_mean", "image_std"):  # run cũ không có khóa -> mặc định của TrainConfig (CLIP)
        if k in d:
            d[k] = tuple(d[k])
    return TrainConfig(**d)


def check_external(data_root, name: str, d) -> None:
    """Bộ `name` ở thư mục `d` phải do script preprocessing chạy đủ (không --limit, không lỗi), manifest nguyên vẹn và crop cùng tham số với FF++."""
    d = Path(d)
    p = d / "_state" / "complete.json"
    if not p.exists() or not (d / "manifest.parquet").exists():
        raise ValueError(f"thiếu {p} hoặc manifest.parquet: bộ {name} chưa được preprocessing sinh xong")
    info = json.loads(p.read_text(encoding="utf-8"))
    if info.get("dataset") != name or info.get("limit") is not None or info.get("errors"):
        raise ValueError(f"bộ {name} chưa đủ (dataset={info.get('dataset')}, limit={info.get('limit')}, "
                         f"{len(info.get('errors') or [])} video lỗi); không chấm điểm")
    if hashlib.sha256((d / "manifest.parquet").read_bytes()).hexdigest() != info.get("manifest_sha256"):
        raise ValueError(f"{d / 'manifest.parquet'} khác lúc sinh (complete.json); không chấm điểm")
    ff = json.loads((D.ffpp_dir(data_root) / "params.json").read_text(encoding="utf-8")).get("config") or {}
    diff = {k: (v, ff.get(k)) for k, v in (info.get("crop_config") or {}).items() if v != ff.get(k)}
    if diff or not info.get("crop_config"):
        raise ValueError(f"bộ {name} crop khác tham số của FF++: {diff or 'thiếu crop_config'}")


def _frames_of(cfg: TrainConfig, ds: str, celebdf_name: str = "celebdf") -> tuple[pd.DataFrame, int]:
    allow_read("eval", _GUARD.get(ds, ds))  # ngay trước khi mở
    if ds == "val":
        return D.frames(cfg.data_root, "ffpp", "val"), D.dropped_videos(cfg.data_root, "ffpp", "val")
    if ds == "ffpp_test":
        return D.frames(cfg.data_root, "ffpp", "test"), D.dropped_videos(cfg.data_root, "ffpp", "test")
    return (D.frames(cfg.data_root, "celebdf", None, celebdf_name),
            D.dropped_videos(cfg.data_root, "celebdf", None, celebdf_name))


def evaluate_run(run, *, data_root=None, datasets=DATASETS, vision_config=None, device=None,
                 batch_size: int | None = None, celebdf_name: str = "celebdf",
                 external: str | None = None, external_dir=None, out_dir=None) -> Path:
    """Chấm best.pt của `run` trên `datasets`; ghi scores_*.parquet + result.json, trả đường dẫn result.json.

    `celebdf_name` != "celebdf" (vd "celebdf_full"): chỉ chấm Celeb-DF từ <data_root>/<celebdf_name>/, bỏ kiểm hash
    manifest Celeb-DF so với lúc train (tập preprocess khác), ghi scores_<name>.parquet + result_<name>.{json,md}
    và KHÔNG đụng result.json / scores_celebdf.parquet cũ. Trạng thái: chưa chạy thử.
    `external` (DFD | UADFV | WildDeepFake): chỉ chấm bộ đó ở `external_dir`; ghi scores.parquet (thêm cột cluster),
    result.{json,md} vào `out_dir`, không ghi gì vào thư mục run. Dùng qua `python -m ffd.cross_test`."""
    run = Path(run)
    if external is not None:
        if external not in EXTERNAL:
            raise ValueError(f"external={external!r} không hợp lệ; chỉ {list(EXTERNAL)}")
        if celebdf_name != "celebdf":
            raise ValueError("không dùng external cùng lúc với celebdf_name")
        if external_dir is None or out_dir is None or Path(out_dir).resolve() == run.resolve():
            raise ValueError("external cần external_dir và out_dir (khác thư mục run)")
        # đường dẫn tuyệt đối: <data_root> / <tuyệt đối> = chính nó, nên dùng lại nguyên phần đọc Celeb-DF
        celebdf_name, datasets = str(Path(external_dir).resolve()), ("celebdf",)
    datasets = tuple(datasets)
    alt = celebdf_name != "celebdf"
    if alt and datasets != ("celebdf",):
        raise ValueError(f"celebdf_name={celebdf_name!r} chỉ dùng với datasets=('celebdf',), nhận {datasets}")
    bad = [d for d in datasets if d not in DATASETS]
    if bad or not datasets:
        raise ValueError(f"datasets không hợp lệ {bad}; chỉ {list(DATASETS)} (không rỗng)")
    for n in ("done.flag", "best.pt", "run_info.json"):
        if not (run / n).exists():
            raise ValueError(f"Thiếu {n} trong {run}")
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    cfg = _cfg_from_info(info, data_root)
    if config_hash(cfg) != info.get("config_hash"):
        raise ValueError(f"config dựng lại có hash {config_hash(cfg)} != config_hash run_info {info.get('config_hash')}")
    rec = info.get("data_hashes")
    if not rec:
        raise ValueError("run_info thiếu data_hashes; không kiểm được dữ liệu có đổi không")
    rec_man = rec.get("manifest_sha256") or {}
    now = D.data_hashes(cfg.data_root, celebdf_name=celebdf_name)
    if now["manifest_sha256"]["raw"] != rec_man.get("raw"):
        raise ValueError("manifest_raw.parquet khác lúc train (dữ liệu tiền xử lý đã đổi); không chấm điểm")
    if now["params_json_sha256"] != rec.get("params_json_sha256"):
        raise ValueError("params.json khác lúc train (tham số tiền xử lý đã đổi); không chấm điểm")
    # Mọi kiểm hash dữ liệu làm trước khi chấm: lỗi -> không ghi scores/result nào.
    if external is not None:
        check_external(cfg.data_root, external, external_dir)
    celeb_ok = (D.celebdf_dir(cfg.data_root, celebdf_name) / "manifest.parquet").exists()
    celeb_rec = rec_man.get("celebdf")
    if not alt and "celebdf" in datasets and celeb_ok and celeb_rec is not None and now["manifest_sha256"]["celebdf"] != celeb_rec:
        raise ValueError("celebdf/manifest.parquet khác lúc train; không chấm điểm")

    if external is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    bs = int(batch_size) if batch_size is not None else (cfg.eval_batch_size or 32)  # mặc định 32 như trước 08/12/2026
    # Seed như train() trước khi dựng model: với vision_config ngẫu nhiên (test) phần đóng băng phải tái tạo y hệt.
    torch.manual_seed(cfg.seed)
    model = Detector(cfg, vision_config=vision_config).to(device)
    if model.trunk.commit != info.get("model_commit"):
        raise ValueError(f"commit model khác lúc train ({info.get('model_commit')} != {model.trunk.commit})")
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model.load_trainable(ck["trainable"])
    model.eval()
    # Không merge_adapter: gộp LoRA rồi ép bf16 làm tròn khác nhánh tách rời lúc train -> val ở đây lệch val chọn best
    # epoch. Chỉ ép bf16 phần đóng băng như train() (LoRA/LN/head giữ fp32), cùng phép toán dưới autocast.
    if device.type == "cuda":
        cast_frozen_bf16(model)

    done = json.loads((run / "done.flag").read_text(encoding="utf-8"))
    if done.get("best_epoch") is None:
        raise ValueError(f"done.flag không có best_epoch (không có checkpoint tốt nhất): {run}")
    res = {
        "arm": cfg.arm,
        "config": {
            "model_name": cfg.model_name, "model_commit": info["model_commit"], "lr": cfg.lr,
            "max_epochs": cfg.max_epochs, "patience": cfg.patience, "p_jpeg": cfg.p_jpeg,
            "batch_size": cfg.batch_size, "seed": cfg.seed,
            "lora": {"r": cfg.lora_r, "alpha": cfg.lora_alpha, "targets": list(cfg.lora_targets)},
            "peft": cfg.peft,
            # khóa Arm 1-4 và tinh chỉnh raw_rep: phân biệt các biến thể trong result.json
            "sampler": cfg.sampler, "rep_frac": cfg.rep_frac, "match_raw_steps": cfg.match_raw_steps,
            "rep_label": cfg.rep_label, "rep_label_min": cfg.rep_label_min, "rep_label_area": cfg.rep_label_area,
            "strong_aug": cfg.strong_aug, "mask_loss": cfg.mask_loss, "lambda_seg": cfg.lambda_seg,
            "lr_ln": cfg.lr_ln, "p_stress": cfg.p_stress, "stress_k": cfg.stress_k,
            "params_json_sha256": rec.get("params_json_sha256"),
            "manifest_sha256": {k: rec_man.get(k) for k in ("raw", "aug")},
        },
        "best_epoch": int(done["best_epoch"]), "epochs_run": int(done["epochs_run"]),
        "stopped_early": bool(done["stopped_early"]), "total_steps": int(done["total_steps"]),
    }
    if "aug_stats" in info:
        res["aug_stats"] = info["aug_stats"]
    if external is not None:
        datasets = (external,)
    for ds in datasets:
        if ds == "celebdf" and not celeb_ok:
            res[ds] = {"skipped": f"không có {cfg.data_root}/{celebdf_name}/manifest.parquet"}
            continue
        if ds in ("celebdf", external):  # provenance: hash manifest thực sự được chấm
            res["config"]["manifest_sha256"][ds] = now["manifest_sha256"]["celebdf"]
        df, dropped = _frames_of(cfg, ds, celebdf_name)
        df = df.copy()
        df["logit"] = score_frames(model, df, bs, device, cfg.num_workers, f"eval {ds}").astype("float64")
        cols = _SCORE_COLS + (["cluster"] if external else [])
        write_parquet_atomic(df[cols].reset_index(drop=True),
                             Path(out_dir) / "scores.parquet" if external else
                             run / f"scores_{celebdf_name if alt else ds}.parquet")
        res[ds] = metrics.frame_block(df, dropped)
        if ds == "ffpp_test":
            res[ds]["auc_per_method"] = metrics.auc_per_method(df)
    name = run_name_of(cfg)
    suffix = f"_{celebdf_name}" if alt and not external else ""
    dst = Path(out_dir) if external else run
    tables.write_text_atomic(tables.result_markdown(res, name), dst / f"result{suffix}.md")
    out = dst / f"result{suffix}.json"
    write_json_atomic(res, out)
    print(f"[{name}] kết quả best.pt (epoch {res['best_epoch']}/{res['epochs_run']}):\n{tables.result_text(res)}",
          flush=True)
    return out
