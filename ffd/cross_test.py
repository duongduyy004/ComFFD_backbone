"""Chấm các run trên bộ cross-dataset theo file config (configs/cross_test.yaml), rồi lập báo cáo.

    python -m ffd.cross_test --config configs/cross_test.yaml [--force] [--report-only]

Đổi dòng `test` trong config để chọn bộ. Run đã chấm thì bỏ qua (--force để chấm lại). Chỉ ghi vào `out`, không đụng thư
mục checkpoint. Báo cáo cần đủ 9 run (3 arm × 3 seed) của bộ đó.
Trạng thái: chưa chạy thử trên GPU và dữ liệu thật.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

from . import cross_report as R

KEYS = {"test", "data", "data_root", "ckpt_root", "arms", "seeds", "out"}


def load(path) -> dict:
    c = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if set(c) != KEYS:
        raise ValueError(f"{path}: thiếu khóa {sorted(KEYS - set(c))}, khóa lạ {sorted(set(c) - KEYS)}")
    c["test"] = [c["test"]] if isinstance(c["test"], str) else list(c["test"] or [])
    bad = [d for d in c["test"] if d not in R.DATASETS]
    if bad or not c["test"]:
        raise ValueError(f"test={c['test']}: chỉ nhận {list(R.DATASETS)}, ít nhất một bộ")
    miss = [d for d in c["test"] if d not in (c["data"] or {})]
    if miss:
        raise ValueError(f"data chưa có đường dẫn của {miss}")
    return c


def score(c: dict, force: bool = False, **kw) -> None:
    """Chấm mọi run của từng bộ trong `test`. Kiểm đủ file trước khi chấm run đầu tiên."""
    runs = [Path(c["ckpt_root"]) / R.run_name(a, s) for s in c["seeds"] for a in c["arms"]]
    need = [r / n for r in runs for n in ("best.pt", "run_info.json", "done.flag")]
    need += [Path(c["data"][d]) / "manifest.parquet" for d in c["test"]]
    miss = [str(p) for p in need if not p.is_file()]
    if miss:
        raise ValueError(f"thiếu {len(miss)} file: {miss[:5]}")
    from .evaluate import evaluate_run

    sha = {d: hashlib.sha256((Path(c["data"][d]) / "manifest.parquet").read_bytes()).hexdigest() for d in c["test"]}
    jobs = [(d, r) for d in c["test"] for r in runs]
    for i, (d, run) in enumerate(jobs, 1):
        out = Path(c["out"]) / d / run.name
        if (out / "result.json").is_file() and not force:
            old = json.loads((out / "result.json").read_text(encoding="utf-8"))["config"]["manifest_sha256"].get(d)
            if old != sha[d]:
                raise ValueError(f"{out} được chấm trên dữ liệu {d} khác bản hiện tại; chạy lại với --force")
            print(f"[{i}/{len(jobs)}] {d} {run.name}: đã chấm, bỏ qua", flush=True)
            continue
        print(f"[{i}/{len(jobs)}] {d} {run.name}", flush=True)
        evaluate_run(run, data_root=c["data_root"], external=d, external_dir=c["data"][d], out_dir=out, **kw)


def main(argv=None, **kw) -> int:
    ap = argparse.ArgumentParser(description="Chấm cross-dataset theo config.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true", help="chấm lại và ghi đè run đã chấm")
    ap.add_argument("--report-only", action="store_true", help="không chấm, chỉ lập lại báo cáo")
    ap.add_argument("--no-progress", action="store_true", help="tắt thanh tiến trình")
    a = ap.parse_args(argv)
    if a.no_progress:
        from . import progress

        progress.ENABLED = False
    try:
        c = load(a.config)
        if not a.report_only:
            score(c, a.force, **kw)
        R.write(c["out"])
    except (ValueError, FileNotFoundError) as e:
        print(f"Lỗi cross_test: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
