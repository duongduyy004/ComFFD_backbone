"""Kiểm (CHỈ ĐỌC) một data_root có đúng là dữ liệu preprocessing_v2 đã dùng cho các run chính hay không
(CompFFD/ket_qua_chinh_v2_2026-12-22.md). Không cần GPU, không mở ảnh.

    python -m ffd.check_v2 --data-root C:\\duy_output\\preprocessing_v2 [--celebdf-name celebdf_full] [--content]

Mặc định so sha256 của params.json và 3 manifest. `--content` dành cho dữ liệu SINH LẠI (byte parquet có thể khác dù nội
dung giống): so tập frame val/test/Celeb-DF và số rep trước/sau lọc. `--content` không so pixel hay hộp crop.
Mã thoát: 0 đạt, 1 không đạt. Trạng thái: chưa chạy thử trên dữ liệu v2 thật.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path

import pandas as pd

from .data import ffpp
from .data.augfilter import filter_aug

# Từ run_info.json của run raw / raw_rep_filt v2; Celeb-DF = bộ 518 video (result_celebdf_full.json)
HASHES = {
    "params.json": "62fff2342133d9bc6bd45b574115bd3f09c8b79be860b111ad43866f3aa12ad6",
    "manifest_raw.parquet": "9ff5c0b132a83d29c6bc57c3f01ab368305e7e44f22e9993350a76993156dc68",
    "manifest_aug.parquet": "e587a9f6f7d04bf265dc864730673dd48d98694ede00a0c9835d3d39db2ff3b8",
    "celebdf": "de49173138662a4c7d9a8a35808d8d2b7e431c4373b5be487d53bf8bf692ab5e",
}
SETS = (("val", "ffpp", "val"), ("ffpp_test", "ffpp", "test"), ("celebdf", "celebdf", None))
# (số frame, số video, sha256 tập "video_id|frame_idx") tính từ scores_*.parquet của run raw v2
FRAMES = {
    "val": (24598, 776, "77ca2f7b5c6eb40a0f09ba63b0d9d15549ccebc9e0f80cbbc97d327fa7170067"),
    "ffpp_test": (24058, 756, "7474f189ad264abab2ba20313a6c97a38f0aabbb837e1d402b7e52bcd0ad4226"),
    "celebdf": (16576, 518, "3789fa73782d2f4114fd5758ce26022b3618e036d78d7c191e0c14dc39b6546d"),
}
REP = (94402, 31407, 0.044642730765342226)  # số rep, số rep sau lọc, tau_m


def frame_digest(df: pd.DataFrame) -> tuple[int, int, str]:
    """(số frame, số video, sha256 của các khóa "video_id|frame_idx" đã sắp xếp)."""
    keys = sorted(df.video_id.astype(str) + "|" + df.frame_idx.astype(int).astype(str))
    return len(df), int(df.video_id.nunique()), hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()


def _check_hashes(root: Path, celebdf_name: str) -> list[str]:
    h = ffpp.data_hashes(root, celebdf_name)
    man = h["manifest_sha256"]
    got = {"params.json": h["params_json_sha256"], "manifest_raw.parquet": man["raw"],
           "manifest_aug.parquet": man["aug"], "celebdf": man["celebdf"]}
    label = {k: f"ffpp/{k}" for k in got} | {"celebdf": f"{celebdf_name}/manifest.parquet"}
    errs = []
    for k, want in HASHES.items():
        if got[k] is None:
            errs.append(f"{label[k]}: thiếu file")
        elif got[k] != want:
            errs.append(f"{label[k]}: sha256 {got[k][:12]}… khác bản v2 {want[:12]}…")
    return errs


def _check_content(root: Path, celebdf_name: str) -> list[str]:
    errs = []
    for name, dataset, split in SETS:
        try:
            got = frame_digest(ffpp.frames(root, dataset, split, celebdf_name))
        except FileNotFoundError as e:
            errs.append(f"{name}: {e}")
            continue
        if got != tuple(FRAMES[name]):
            n, v, _ = FRAMES[name]
            errs.append(f"{name}: {got[0]} frame / {got[1]} video, v2 có {n} / {v} (hoặc cùng số nhưng khác tập frame)")
    try:
        _, st = filter_aug(ffpp.aug_frames(root))
    except (FileNotFoundError, ValueError) as e:
        return errs + [f"rep: {e}"]
    n, kept, tau = REP
    if (st["n_rep_before"], st["n_rep_kept"]) != (n, kept) or not math.isclose(st["tau_m"], tau, rel_tol=1e-9):
        errs.append(f"rep: {st['n_rep_before']} -> {st['n_rep_kept']} sau lọc, tau_m={st['tau_m']:.9g}; "
                    f"v2 có {n} -> {kept}, tau_m={tau:.9g}")
    return errs


def check_v2(data_root: Path, celebdf_name: str = "celebdf", content: bool = False) -> list[str]:
    """Danh sách lỗi; rỗng = đạt. `content=True`: so nội dung thay cho sha256 file."""
    return (_check_content if content else _check_hashes)(Path(data_root), celebdf_name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Kiểm data_root có phải dữ liệu preprocessing_v2 (chỉ đọc)")
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--celebdf-name", default="celebdf", help="thư mục chứa bộ Celeb-DF 518 video")
    ap.add_argument("--content", action="store_true", help="so nội dung (dữ liệu sinh lại) thay cho sha256")
    a = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    errs = check_v2(a.data_root, a.celebdf_name, a.content)
    for e in errs:
        print(f"[lệch] {e}")
    print("KHÔNG ĐẠT" if errs else "ĐẠT: " + ("nội dung khớp v2" if a.content else "đúng dữ liệu v2 (sha256 khớp)"))
    return int(bool(errs))


if __name__ == "__main__":
    raise SystemExit(main())
