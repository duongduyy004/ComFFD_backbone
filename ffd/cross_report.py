"""Báo cáo cross-dataset: 3 arm × 3 seed trên DFD, UADFV, WildDeepfake, từ <out>/<bộ>/<run>/ do ffd.cross_test ghi.

Điểm video = trung bình logit các frame. CI 95%: bootstrap theo cột `cluster` (danh tính), dùng chung một
lần rút cho mọi run nên so sánh ghép cặp. CI này chưa tính hết dao động giữa các seed. Không import torch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import stats
from .io_utils import write_json_atomic
from .tables import md, write_text_atomic

DATASETS = ("DFD", "UADFV", "WildDeepFake")
ARMS = ("raw", "raw_rep", "raw_rep_filt")
SEEDS = (42, 321, 2026)
PAIRS = (("raw_rep", "raw"), ("raw_rep_filt", "raw"), ("raw_rep_filt", "raw_rep"))
# Chốt trước khi chấm (24/12/2026; 25/12/2026 thay DFDC bằng UADFV vì chưa có DFDC kèm nhãn, khi chưa chấm bộ nào). Không sửa sau khi đã xem kết quả.
CRITERION = ("`raw_rep` được coi là có lợi nếu chênh lệch AUC video so với `raw` (trung bình 3 seed) dương trên CẢ 3 bộ "
             "(DFD, UADFV, WildDeepfake) "
             "và CI 95% nằm hẳn trên 0 ở ít nhất một bộ. `raw_rep_filt` chỉ báo cáo, không có tiêu chí riêng.")


def run_name(arm: str, seed: int) -> str:
    return f"{arm}_s{seed}"


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    m = int(y.sum())
    n = len(y) - m
    return float((rankdata(s)[y == 1].sum() - m * (m + 1) / 2) / (m * n))


def bootstrap_aucs(y, scores: dict, clusters, n: int = 2000, seed: int = 0) -> dict:
    """khóa -> mảng n AUC; mỗi lần rút cụm dùng chung cho mọi khóa. Lần rút chỉ có một lớp được rút lại."""
    y = np.asarray(y).astype(int)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n) for k in scores}
    done = tries = 0
    while done < n:
        tries += 1
        if tries > 100 * n + 1000:
            raise ValueError("không rút được resample có đủ hai lớp")
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        for k, s in scores.items():
            out[k][done] = _fast_auc(yy, s[idx])
        done += 1
    return out


def _ci(a) -> list[float]:
    return [float(v) for v in np.quantile(a, [0.025, 0.975])]


def analyze(y, scores: dict, clusters, seeds=SEEDS, n_boot: int = 2000) -> dict:
    """scores: (arm, seed) -> điểm video, cùng thứ tự với y và clusters."""
    y = np.asarray(y).astype(int)
    b = bootstrap_aucs(y, scores, clusters, n_boot)
    point = {k: stats.auc(y, s) for k, s in scores.items()}
    out = {"n_clusters": int(len(np.unique(np.asarray(clusters)))), "arms": {}, "diffs": {}}
    for arm in dict.fromkeys(a for a, _ in scores):
        v = [point[arm, s] for s in seeds]
        out["arms"][arm] = {"per_seed": dict(zip(map(str, seeds), v)), "mean": float(np.mean(v)),
                            "std": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                            "ci95": _ci(np.mean([b[arm, s] for s in seeds], axis=0))}
    for a, c in PAIRS:
        if a not in out["arms"] or c not in out["arms"]:
            continue
        d = [point[a, s] - point[c, s] for s in seeds]
        out["diffs"][f"{a} - {c}"] = {
            "per_seed": dict(zip(map(str, seeds), d)),
            "delong_p": {str(s): stats.delong_paired(y, scores[a, s], scores[c, s])[2] for s in seeds},
            "mean": float(np.mean(d)), "ci95": _ci(np.mean([b[a, s] - b[c, s] for s in seeds], axis=0))}
    return out


def load_dataset(root, ds: str):
    """(y, scores, clusters, results) của một bộ; None nếu chưa đủ 9 run. Các run lệch dữ liệu → ValueError."""
    keys = [(a, s) for a in ARMS for s in SEEDS]
    miss = [run_name(*k) for k in keys if not (Path(root) / ds / run_name(*k) / "result.json").is_file()]
    if miss:
        if len(miss) < len(keys):
            print(f"[{ds}] mới chấm {len(keys) - len(miss)}/{len(keys)} run, chưa lập báo cáo; thiếu {miss}", file=sys.stderr)
        return None
    base, sha, scores, results = None, None, {}, {}
    for k in keys:
        d = Path(root) / ds / run_name(*k)
        r = json.loads((d / "result.json").read_text(encoding="utf-8"))
        if (r["arm"], int(r["config"]["seed"])) != k:
            raise ValueError(f"{d}: result ghi arm/seed {(r['arm'], r['config']['seed'])}")
        df = pd.read_parquet(d / "scores.parquet")
        v = stats.video_scores(df).set_index("video_id")
        v["cluster"] = df.drop_duplicates("video_id").set_index("video_id").cluster
        h = r["config"]["manifest_sha256"][ds]
        if base is None:
            base, sha = v, h
        elif h != sha or not v[["label", "cluster"]].equals(base[["label", "cluster"]]):
            raise ValueError(f"{d}: chấm trên manifest {ds} khác các run còn lại; chấm lại với --force")
        scores[k], results[k] = v.score.to_numpy(), r[ds]
    return base.label.to_numpy(), scores, base.cluster.to_numpy(), results


def frame_means(results: dict) -> dict:
    """arm -> trung bình seed của các chỉ số mức frame (ngưỡng xác suất 0.5); tnr = tỉ lệ nhận đúng frame thật."""
    out = {}
    for arm in ARMS:
        rs = [results[arm, s] for s in SEEDS]
        m = {k: float(np.mean([r[k] for r in rs])) for k in ("auc", "acc", "precision", "recall", "f1")}
        m["tnr"] = float(np.mean([r["confusion_matrix"][0][0] / sum(r["confusion_matrix"][0]) for r in rs]))
        out[arm] = m
    return out


def verdict(per_ds: dict) -> str:
    """Áp CRITERION. Chưa đủ 3 bộ → chưa kết luận."""
    miss = [d for d in DATASETS if d not in per_ds]
    if miss:
        return f"CHƯA KẾT LUẬN: chưa chấm {', '.join(miss)}"
    d = [per_ds[x]["diffs"]["raw_rep - raw"] for x in DATASETS]
    ok = all(x["mean"] > 0 for x in d) and any(x["ci95"][0] > 0 for x in d)
    return "ĐẠT: raw_rep có lợi theo tiêu chí" if ok else "KHÔNG ĐẠT: không claim raw_rep có lợi"


def to_markdown(per_ds: dict, title: str = "Cross-dataset: L/14, 3 arm × 3 seed", concl: bool = True) -> str:
    L = [f"# {title}", ""]
    if concl:
        L += [f"**Tiêu chí (chốt trước khi chấm):** {CRITERION}", "", f"**Kết quả:** {verdict(per_ds)}", ""]
    for ds, r in per_ds.items():
        L += [f"## {ds}", "", f"{r['n_real']} real + {r['n_fake']} fake được chấm, {r['n_videos_dropped']} video bị bỏ vì "
              f"không có frame dùng được; {r['n_clusters']} cụm bootstrap.", ""]
        rows = []
        for a, v in r["arms"].items():
            f = r["frame"][a]
            rows.append([f"`{a}`", f"{v['mean']:.4f} ± {v['std']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]",
                         *(f"{f[k]:.4f}" for k in ("auc", "acc", "precision", "recall", "tnr", "f1"))])
        L += [md(["arm", "AUC video [CI 95%]", "AUC frame", "ACC", "PREC", "RECALL", "TNR", "F1"], rows), ""]
        rows = [[f"`{k}`", *(f"{v['per_seed'][str(s)]:+.4f} (p={v['delong_p'][str(s)]:.3f})" for s in SEEDS),
                 f"{v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"] for k, v in r["diffs"].items()]
        L += [md(["chênh lệch AUC video", *(f"seed {s} (DeLong)" for s in SEEDS), "mean [CI 95%]"], rows), ""]
    L += ["CI lấy mẫu lại theo danh tính, chưa tính hết dao động giữa các seed. UADFV chỉ có 98 video nên CI rộng; cụm "
          "theo cặp real/fake. WildDeepfake dùng ảnh mặt cắt sẵn của bộ dữ "
          "liệu, khác cách crop lúc train; cụm theo file tar.", ""]
    return "\n".join(L)


def build(root, n_boot: int = 2000) -> dict:
    per = {}
    for ds in DATASETS:
        got = load_dataset(root, ds)
        if got is None:
            continue
        y, scores, cl, results = got
        drop = {int(r["n_videos_dropped"]) for r in results.values()}
        per[ds] = {**analyze(y, scores, cl, n_boot=n_boot), "frame": frame_means(results), "n_real": int((y == 0).sum()),
                   "n_fake": int((y == 1).sum()), "n_videos_dropped": max(drop)}
    return per


def write(root, n_boot: int = 2000) -> dict:
    """<root>/<bộ>/report.{md,json} cho từng bộ đủ 9 run, và <root>/summary.{md,json} kèm kết luận theo tiêu chí."""
    root, per = Path(root), build(root, n_boot)
    for ds, r in per.items():
        write_json_atomic(r, root / ds / "report.json")
        write_text_atomic(to_markdown({ds: r}, f"{ds}: L/14, 3 arm × 3 seed", concl=False), root / ds / "report.md")
    if per:
        write_json_atomic({"criterion": CRITERION, "verdict": verdict(per), "datasets": per}, root / "summary.json")
        text = to_markdown(per)
        write_text_atomic(text, root / "summary.md")
        print(text)
    return per
