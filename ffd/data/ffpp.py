"""Đọc dữ liệu đã tiền xử lý TỪ ĐĨA (không import preprocessing). Hợp đồng do preprocessing/ffpp_raw.py, ffpp_rep.py, celebdf.py sinh:

<data_root>/ffpp/{manifest_raw.parquet, manifest_aug.parquet, drops.parquet, params.json}, ảnh tại `path`
(posix, tương đối với <data_root>/ffpp); <data_root>/celebdf/{manifest.parquet, drops.parquet}.
Ảnh JPEG q95 ở kích thước gốc của crop (cột `w`, `h`, `jpeg_q`), mask PNG cùng kích thước; detector resize khi nạp
(`transforms.to_size`).
`video_id` của video fake FF++ (ví dụ "071_054") KHÔNG duy nhất giữa các method, nên `frames()` trả
`video_id = "<method>/<video_id>"` và giữ bản gốc ở `src_video_id`.
Trạng thái: chưa chạy thử trên dữ liệu thật.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import pandas as pd


def ffpp_dir(data_root) -> Path:
    return Path(data_root) / "ffpp"


def celebdf_dir(data_root, name: str = "celebdf") -> Path:
    return Path(data_root) / name


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Không thấy {path} (data_root có đúng out_root của preprocessing không?)")
    return pd.read_parquet(path)


def frames(data_root, dataset: Literal["ffpp", "celebdf"], split: str | None, celebdf_name: str = "celebdf") -> pd.DataFrame:
    """Frame một split FF++ (lọc `split`) hoặc toàn Celeb-DF. Cột: path (tuyệt đối), label, method, video_id,
    frame_idx (+ src_video_id với FF++). Celeb-DF: method = "real"/"fake" theo label."""
    if dataset == "ffpp":
        root = ffpp_dir(data_root)
        man = _read(root / "manifest_raw.parquet")
        man = man[man.split == split].copy()
        man["src_video_id"] = man.video_id.astype(str)
        man["video_id"] = man.method.astype(str) + "/" + man.src_video_id
    elif dataset == "celebdf":
        root = celebdf_dir(data_root, celebdf_name)
        man = _read(root / "manifest.parquet").copy()
        man["method"] = man.label.map({0: "real", 1: "fake"})
        man["video_id"] = man.video_id.astype(str)
    else:
        raise ValueError(f"dataset phải là 'ffpp' hoặc 'celebdf', nhận {dataset!r}")
    man["path"] = man.path.map(lambda p: root / p)
    return man.reset_index(drop=True)


AUG_MANIFESTS = ("manifest_aug", "manifest_aug_blend")


def aug_frames(data_root, manifest: str = "manifest_aug") -> pd.DataFrame:
    """Ảnh tăng cường rep (chỉ video train, label 1 = FAKE). `mask_path` tuyệt đối như `path`.
    `manifest` = "manifest_aug_blend" (Arm 2, do `preprocessing/build_rep_blend.py --write` sinh): thêm cột `soft`,
    `weight`, `target` (nhãn/trọng số mềm cho từng rep); thiếu file -> FileNotFoundError nêu cách sinh.

    Manifest sinh trước 02/12/2026 còn dòng `kind == "seam"` (nhãn 0): các dòng đó bị bỏ ở đây, không bao giờ vào
    train. Kind lạ khác hoặc rep có label != 1 -> ValueError."""
    if manifest not in AUG_MANIFESTS:
        raise ValueError(f"manifest phải thuộc {AUG_MANIFESTS}, nhận {manifest!r}")
    root = ffpp_dir(data_root)
    blend = manifest == "manifest_aug_blend"
    try:
        man = _read(root / f"{manifest}.parquet")
    except FileNotFoundError as e:
        if not blend:
            raise
        raise FileNotFoundError(f"{e}. Sinh bằng: python build_rep_blend.py <out_root> --write "
                                "(trong preprocessing/; chạy --check rồi dry-run trước)") from e
    man = man[man.kind != "seam"]
    odd = sorted(set(man.kind.astype(str)) - {"rep"})
    if odd:
        raise ValueError(f"manifest_aug có kind lạ {odd}; chỉ nhận rep")
    bad = man.label.astype(int) != 1
    if bad.any():
        raise ValueError(f"manifest_aug: {int(bad.sum())} dòng rep có label != 1")
    cols = ["path", "label", "kind", "tid", "video_id", "frame_idx", "method", "r", "mask_frac_final", "mask_path"]
    if blend:
        cols += ["soft", "weight", "target"]
    out = man[cols].copy()
    if blend and not (out.weight.between(0, 1).all() and (out.weight > 0).all()
                      and out.target.between(0, 1).all() and (out.target > 0).all()):
        raise ValueError("manifest_aug_blend: weight/target phải nằm trong (0, 1]")
    out["tid"] = out.tid.astype(str)
    out["path"] = out.path.map(lambda p: root / p)
    out["mask_path"] = out.mask_path.map(lambda p: root / p)
    return out.reset_index(drop=True)


def dropped_videos(data_root, dataset: Literal["ffpp", "celebdf"], split: str | None,
                   celebdf_name: str = "celebdf") -> int:
    """Số video bị loại hẳn (level == "video"; FF++ thêm kind == "" và đúng split), tính theo video duy nhất."""
    if dataset == "ffpp":
        d = _read(ffpp_dir(data_root) / "drops.parquet")
        d = d[(d.level == "video") & (d.kind == "") & (d.split == split)]
        return len(d[["method", "video_id"]].drop_duplicates())
    d = _read(celebdf_dir(data_root, celebdf_name) / "drops.parquet")
    return int(d[d.level == "video"].video_id.nunique())


def _sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def data_hashes(data_root, aug_manifest: str = "manifest_aug", celebdf_name: str = "celebdf") -> dict:
    """sha256 (hex) byte file của params.json và các manifest; file thiếu -> None. Khóa "aug" băm manifest rep mà
    run đọc (`aug_manifest`: manifest_aug hoặc manifest_aug_blend)."""
    f, c = ffpp_dir(data_root), celebdf_dir(data_root, celebdf_name)
    return {"params_json_sha256": _sha(f / "params.json"),
            "manifest_sha256": {"raw": _sha(f / "manifest_raw.parquet"), "aug": _sha(f / f"{aug_manifest}.parquet"),
                                "celebdf": _sha(c / "manifest.parquet")}}
