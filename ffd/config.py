"""TrainConfig, nạp YAML, hash config. Không còn prereg (exploratory, 1 run/arm).

Trạng thái: chưa chạy thử trên GPU.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

# R0 raw (đối chứng), R1 raw_rep (raw + mọi rep, không lọc), R2 raw_rep_filt (như raw_rep nhưng lọc rep yếu theo
# `data/augfilter.py`: r >= 0.75 và mask_frac_final >= median rep; thêm lại 06/12/2026 theo yêu cầu, tiêu chí lấy từ v1).
# Seam (real ghép vùng từ frame lân cận, nhãn REAL) và arm raw_aug (raw + rep + seam) đã bỏ ngày 02/12/2026
# (CompFFD/de_xuat_da_dang_fake_2026-12-02.md): ghép ảnh là chỉnh sửa nên không được mang nhãn REAL.
ARMS = ("raw", "raw_rep", "raw_rep_filt")
AUG_ARMS = ("raw_rep", "raw_rep_filt")  # đọc manifest_aug
FILTER_ARMS = ("raw_rep_filt",)  # lọc rep trước khi train
_PATH_FIELDS = ("data_root", "ckpt_root")
_TUPLE_FIELDS = ("lora_targets", "tap_layers", "image_mean", "image_std")
# Không băm đường dẫn/worker/tên run (không ảnh hưởng kết quả). grad_checkpointing: không đổi phép toán,
# chỉ đổi bộ nhớ/tốc độ (16/11). compile, eval_batch_size (08/12/2026): khóa tốc độ; cùng phép toán nhưng thứ tự làm
# tròn bf16 có thể khác ở mức sai số số học (không bằng từng bit), ghi vào run_info.
_HASH_SKIP = ("data_root", "ckpt_root", "num_workers", "grad_checkpointing", "run_name", "compile", "eval_batch_size")
# Khóa thêm ngày 03/12/2026 (chống overfit FF++). Bằng giá trị mặc định thì không vào hash, để config_hash của mọi run
# train trước đó (không có các khóa này) giữ nguyên.
# Khóa arm 1-4 (06/12/2026, CompFFD/ablation_arms_design.md) cũng theo quy tắc này.
NEW_DEFAULTS = {"peft": "lora", "feat_norm": False, "select_metric": "auc",
                "sampler": "epoch", "rep_label": 1.0, "strong_aug": False, "aug_manifest": "manifest_aug",
                "mask_loss": False, "lambda_seg": 0.3, "lr_ln": 2e-5, "p_stress": 0.0, "stress_k": 0.35}
PEFTS = ("lora", "ln", "lora+ln")
SAMPLERS = ("epoch", "balanced")
AUG_MANIFESTS = ("manifest_aug", "manifest_aug_blend")
SELECT_METRICS = ("auc", "bce")


@dataclass(frozen=True)
class TrainConfig:
    data_root: Path  # out_root của preprocessing (chứa manifest và ảnh)
    ckpt_root: Path = Path("checkpoints/clip")
    arm: Literal["raw", "raw_rep", "raw_rep_filt"] = "raw"
    run_name: str | None = None  # None -> dùng arm
    seed: int = 0
    # Backbone: đổi bằng config (backbones/<backbone>/<peft>/config.yaml), không sửa code. Xem ffd/backbone.py.
    model_class: str = "CLIPVisionModel"  # class trong transformers
    model_name: str = "openai/clip-vit-base-patch16"
    model_revision: str | None = None
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_targets: tuple = ("q_proj", "v_proj")
    # Chống overfit (03/12/2026; nguồn: Yermakov và cs., arXiv 2503.19683, Bảng 4):
    # peft "lora" = LoRA trên lora_targets (như cũ); "ln" = LN-tuning: chỉ mở LayerNorm của vision encoder
    # (khóa lora_* bị bỏ qua). feat_norm: chuẩn hóa L2 đặc trưng CLS trước head.
    peft: str = "lora"
    feat_norm: bool = False
    image_mean: tuple = (0.48145466, 0.4578275, 0.40821073)  # chuẩn hóa ảnh của backbone (RGB [0, 1]); mặc định CLIP
    image_std: tuple = (0.26862954, 0.26130258, 0.27577711)
    tap_layers: tuple = ()
    head: str = "binary"
    grad_checkpointing: bool = False  # không đổi phép toán, chỉ đổi bộ nhớ/tốc độ; ngoài hash
    batch_size: int = 32
    lr: float = 1e-4  # theo run thử lr1e-4_p0.5 (16/11); khớp backbones/*/*/config.yaml
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    max_epochs: int = 15  # ViT-L/v1: best epoch 4–8, dừng ở 8–13 -> cosine 30 epoch không kịp giảm lr (27/11)
    patience: int = 5
    select_metric: str = "auc"  # chọn best.pt và đếm patience theo "auc" (AUC frame val, như cũ) hoặc "bce" (BCE val)
    p_jpeg: float = 0.5
    jpeg_q: int = 95
    # Arm 1-4 (06/12/2026): sampler cân bằng 16/8/8, nhãn mềm rep, StrongAug, manifest rep_blend, đầu mask patch,
    # LoRA+LN (lr_ln riêng), Selective Patch Stress. Mặc định = hành vi Arm 0.
    sampler: str = "epoch"  # "epoch" | "balanced"
    rep_label: float = 1.0
    strong_aug: bool = False
    aug_manifest: str = "manifest_aug"  # "manifest_aug" | "manifest_aug_blend"
    mask_loss: bool = False
    lambda_seg: float = 0.3
    lr_ln: float = 2e-5
    p_stress: float = 0.0
    stress_k: float = 0.35
    num_workers: int = 8  # ViT-B nhanh hơn ViT-L ~3 lần mỗi bước -> đọc ảnh dễ thành nút cổ chai
    # Tốc độ (08/12/2026, ngoài hash): torch.compile trunk (inductor, cần triton) và batch size khi chấm val mỗi epoch
    # (None -> batch_size như cũ). Đo trước bằng `python -m ffd.cli bench`.
    compile: bool = False
    eval_batch_size: int | None = None


def load_train_config(path, overrides: dict | None = None) -> TrainConfig:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    d.update(overrides or {})
    names = {f.name for f in dataclasses.fields(TrainConfig)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"Khóa config không hợp lệ: {sorted(unknown)}")
    for k in _PATH_FIELDS:
        if d.get(k) is not None:
            d[k] = Path(d[k])
    for k in _TUPLE_FIELDS:
        if k in d:
            d[k] = tuple(d[k])
    try:
        cfg = TrainConfig(**d)
    except TypeError as e:
        raise ValueError(f"Thiếu khóa bắt buộc: {e}") from e
    if cfg.arm not in ARMS:
        raise ValueError(f"arm phải thuộc {ARMS}, nhận {cfg.arm!r}")
    if not 0.0 <= cfg.p_jpeg <= 1.0:
        raise ValueError(f"p_jpeg phải nằm trong [0, 1], nhận {cfg.p_jpeg}")
    if cfg.patience < 1:
        raise ValueError(f"patience phải >= 1, nhận {cfg.patience}")
    for k in ("image_mean", "image_std"):
        v = getattr(cfg, k)
        if len(v) != 3 or (k == "image_std" and min(v) <= 0):
            raise ValueError(f"{k} phải có 3 giá trị (RGB){', đều > 0' if k == 'image_std' else ''}, nhận {v}")
    if cfg.peft not in PEFTS:
        raise ValueError(f"peft phải thuộc {PEFTS}, nhận {cfg.peft!r}")
    if cfg.select_metric not in SELECT_METRICS:
        raise ValueError(f"select_metric phải thuộc {SELECT_METRICS}, nhận {cfg.select_metric!r}")
    if not isinstance(cfg.feat_norm, bool):
        raise ValueError(f"feat_norm phải là true/false, nhận {cfg.feat_norm!r}")
    if cfg.sampler not in SAMPLERS:
        raise ValueError(f"sampler phải thuộc {SAMPLERS}, nhận {cfg.sampler!r}")
    if cfg.aug_manifest not in AUG_MANIFESTS:
        raise ValueError(f"aug_manifest phải thuộc {AUG_MANIFESTS}, nhận {cfg.aug_manifest!r}")
    for k in ("strong_aug", "mask_loss", "compile"):
        if type(getattr(cfg, k)) is not bool:
            raise ValueError(f"{k} phải là true/false, nhận {getattr(cfg, k)!r}")
    for k in ("rep_label", "p_stress", "stress_k", "lambda_seg", "lr_ln"):
        v = getattr(cfg, k)
        if isinstance(v, bool) or not isinstance(v, (int, float)):  # chuỗi/bool không được so sánh khoảng giá trị
            raise ValueError(f"{k} phải là số, nhận {v!r}")
    if not 0.0 < cfg.rep_label <= 1.0:
        raise ValueError(f"rep_label phải nằm trong (0, 1], nhận {cfg.rep_label}")
    if not 0.0 <= cfg.p_stress <= 1.0:
        raise ValueError(f"p_stress phải nằm trong [0, 1], nhận {cfg.p_stress}")
    if not 0.0 < cfg.stress_k < 1.0:
        raise ValueError(f"stress_k phải nằm trong (0, 1), nhận {cfg.stress_k}")
    if cfg.lambda_seg < 0:
        raise ValueError(f"lambda_seg phải >= 0, nhận {cfg.lambda_seg}")
    if cfg.lr_ln <= 0:
        raise ValueError(f"lr_ln phải > 0, nhận {cfg.lr_ln}")
    if cfg.eval_batch_size is not None and (type(cfg.eval_batch_size) is not int or cfg.eval_batch_size < 1):
        raise ValueError(f"eval_batch_size phải là số nguyên >= 1 hoặc null, nhận {cfg.eval_batch_size!r}")
    if cfg.max_epochs < 1:
        raise ValueError(f"max_epochs phải >= 1, nhận {cfg.max_epochs}")
    return cfg


def run_name_of(cfg: TrainConfig) -> str:
    return cfg.run_name or cfg.arm


def config_hash(cfg: TrainConfig) -> str:
    d = {k: v for k, v in dataclasses.asdict(cfg).items()
         if k not in _HASH_SKIP and not (k in NEW_DEFAULTS and v == NEW_DEFAULTS[k])}
    s = json.dumps(d, sort_keys=True, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


def file_hash(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]
