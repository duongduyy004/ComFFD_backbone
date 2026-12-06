"""Test Arm 5: hiệu chỉnh nhiệt độ/ngưỡng trên FF++ val và pooling top-k video. Dữ liệu MINH HỌA (tổng hợp)."""
import json

import numpy as np
import pandas as pd
import pytest

from ffd import calib as C


def _sig(z):
    return 1 / (1 + np.exp(-z))


def test_fit_calibration_recovers_known_temperature():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2.0, 20000)  # logit đã hiệu chỉnh
    y = (rng.random(20000) < _sig(z)).astype(int)
    cal = C.fit_calibration(3.0 * z, y)  # mô hình quá tự tin gấp 3
    assert abs(cal["T"] - 3.0) < 0.3 and {"T", "tau", "youden_j", "tau_logit", "T_at_bound"} <= set(cal)
    assert 0.0 < cal["tau"] < 1.0 and 0.0 <= cal["youden_j"] <= 1.0


def test_fit_separable_val_keeps_T_in_bounds():
    y = np.array([0] * 50 + [1] * 50)
    z = np.where(y == 1, 5.0, -5.0) + np.random.default_rng(0).normal(0, 0.1, 100)
    assert 0.05 <= C.fit_calibration(z, y)["T"] <= 20.0  # tách hoàn toàn: BCE giảm dần khi T -> 0, nhưng bị chặn


def test_tau_maximizes_youden():
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.5).astype(int)
    z = rng.normal(0, 1, 400) + 1.5 * (2 * y - 1)
    cal = C.fit_calibration(z, y)
    p = C.apply_calibration(z, cal)

    def j(t):
        pred = p >= t
        return pred[y == 1].mean() - pred[y == 0].mean()

    best = max(j(t) for t in np.unique(p))
    assert cal["youden_j"] == pytest.approx(best) and j(cal["tau"]) == pytest.approx(best)


def test_tau_tie_breaks_toward_half():
    # tau 0.9 và 0.7 cùng J = 0.5: chọn 0.7 (gần 0.5 hơn)
    assert C.best_tau(np.array([0.9, 0.7, 0.8, 0.1]), np.array([1, 1, 0, 0]))[0] == pytest.approx(0.7)
    # tau 0.6 và 0.4 cách 0.5 như nhau: chọn tau nhỏ hơn
    assert C.best_tau(np.array([0.6, 0.4, 0.5, 0.1]), np.array([1, 1, 0, 0]))[0] == pytest.approx(0.4)


def test_fit_raises_on_single_class_and_constant_logits():
    with pytest.raises(ValueError, match="một lớp"):
        C.fit_calibration(np.array([0.1, 0.2, 0.3]), np.array([1, 1, 1]))
    with pytest.raises(ValueError, match="hằng"):
        C.fit_calibration(np.zeros(6), np.array([0, 1, 0, 1, 0, 1]))
    with pytest.raises(ValueError):
        C.fit_calibration(np.array([0.0, np.nan, 1.0, 2.0]), np.array([0, 1, 0, 1]))


def _df(spec):
    rows = [(v, lab, p) for v, lab, ps in spec for p in ps]
    return pd.DataFrame(rows, columns=["video_id", "label", "prob"])


def test_video_topk_ceil_and_single_frame():
    df = _df([("a", 1, [0.9, 0.1]), ("b", 0, [0.4]), ("c", 1, list(np.arange(10) / 10)), ("d", 0, list(np.arange(7) / 10))])
    out = C.video_topk(df, 0.3).set_index("video_id")
    assert list(C.video_topk(df).columns) == ["video_id", "label", "p_video"]
    assert out.p_video["a"] == pytest.approx(0.9)  # ceil(0.3*2) = 1
    assert out.p_video["b"] == pytest.approx(0.4)  # 1 frame: k >= 1
    assert out.p_video["c"] == pytest.approx(np.mean([0.9, 0.8, 0.7]))  # ceil(0.3*10) = 3 (không bị lỗi float thành 4)
    assert out.p_video["d"] == pytest.approx(np.mean([0.6, 0.5, 0.4]))  # ceil(0.3*7) = 3
    assert out.label.to_dict() == {"a": 1, "b": 0, "c": 1, "d": 0}
    with pytest.raises(ValueError):
        C.video_topk(df, 0.0)


def test_video_topk_ties_deterministic():
    df = _df([("a", 1, [0.5, 0.5, 0.5, 0.2, 0.5]), ("b", 0, [0.1, 0.1, 0.1])])
    a = C.video_topk(df)
    b = C.video_topk(df.sample(frac=1, random_state=3))
    assert a.equals(b) and a.set_index("video_id").p_video["a"] == pytest.approx(0.5)
    mixed = _df([("a", 1, [0.5]), ("a", 0, [0.4])])
    with pytest.raises(ValueError, match="nhãn"):
        C.video_topk(mixed)


def _scores(rng, n_vid, n_fr, shift, prefix):
    rows = []
    for v in range(n_vid):
        lab = v % 2
        for f in range(n_fr):
            rows.append({"video_id": f"{prefix}{v}", "frame_idx": f, "label": lab, "method": "real" if not lab else "DF",
                         "logit": float(rng.normal(shift * (2 * lab - 1), 1.5))})
    return pd.DataFrame(rows)


@pytest.fixture
def run_dir(tmp_path):
    rng = np.random.default_rng(0)
    d = tmp_path / "run"
    d.mkdir()
    _scores(rng, 20, 6, 1.0, "v").to_parquet(d / "scores_val.parquet")
    _scores(rng, 10, 6, 0.8, "t").to_parquet(d / "scores_ffpp_test.parquet")
    _scores(rng, 10, 6, 0.3, "c").to_parquet(d / "scores_celebdf.parquet")
    (d / "result.json").write_text(json.dumps({"val": {"n_videos_dropped": 0}, "ffpp_test": {"n_videos_dropped": 1},
                                               "celebdf": {"n_videos_dropped": 2}}), encoding="utf-8")
    return d


def test_calibrate_run_uses_only_val_for_fit(run_dir, monkeypatch):
    seen = []
    orig = C.fit_calibration

    def spy(logits, labels):
        seen.append((np.asarray(logits).copy(), np.asarray(labels).copy()))
        return orig(logits, labels)

    monkeypatch.setattr(C, "fit_calibration", spy)
    C.calibrate_run(run_dir)
    val = pd.read_parquet(run_dir / "scores_val.parquet")
    assert len(seen) == 1 and np.array_equal(seen[0][0], val.logit.to_numpy()) and np.array_equal(seen[0][1], val.label.to_numpy())


def test_calibrate_run_writes_json(run_dir):
    p = C.calibrate_run(run_dir)
    assert p == run_dir / "result_calib.json"
    r = json.loads(p.read_text(encoding="utf-8"))
    assert {"T", "tau", "val_youden_j"} <= set(r) and r["fit_on"] == "val" and r["topk"] == 0.3
    for ds, dropped in (("val", 0), ("ffpp_test", 1), ("celebdf", 2)):
        b = r["datasets"][ds]
        assert {"acc", "precision", "recall", "f1", "auc_frame", "auc_video_mean", "auc_video_topk", "n_frames", "n_videos",
                "n_videos_dropped"} <= set(b)
        assert b["n_videos_dropped"] == dropped and b["n_videos"] in (20, 10) and 0 <= b["auc_video_topk"] <= 1
    raw = pd.read_parquet(run_dir / "scores_ffpp_test.parquet")
    from ffd.stats import auc
    assert r["datasets"]["ffpp_test"]["auc_frame"] == pytest.approx(auc(raw.label, raw.logit))  # T đơn điệu: AUC frame không đổi


def test_calibrate_run_missing_val_or_video_id(tmp_path, run_dir):
    (run_dir / "scores_val.parquet").unlink()
    with pytest.raises((FileNotFoundError, ValueError), match="scores_val"):
        C.calibrate_run(run_dir)
    d = tmp_path / "r2"
    d.mkdir()
    pd.DataFrame({"label": [0, 1], "logit": [0.0, 1.0]}).to_parquet(d / "scores_val.parquet")
    with pytest.raises(ValueError, match="video_id"):
        C.calibrate_run(d)


def test_cli_calib(run_dir):
    from ffd.cli import build_parser, main

    assert build_parser().parse_args(["calib", "--run", "x"]).run == "x"
    assert main(["calib", "--run", str(run_dir)]) == 0 and (run_dir / "result_calib.json").exists()


# ---- sau review cuối ----
def test_separable_val_does_not_saturate_auc_or_tau():
    rng = np.random.default_rng(0)
    y = np.array([0] * 500 + [1] * 500)
    z = np.where(y == 1, 6.0, -6.0) + rng.normal(0, 1, 1000)
    cal = C.fit_calibration(z, y)
    assert cal["T_at_bound"] is True and cal["T"] == pytest.approx(0.05, abs=1e-6)
    assert abs(cal["tau_logit"]) < 1e3 and 0.0 < cal["youden_j"] <= 1.0  # ngưỡng thật nằm ở logit, không mất do tau = 1.0
    yt = np.array([0] * 500 + [1] * 500)
    zt = np.where(yt == 1, 6.0, 0.0) + rng.normal(0, 3, 1000)
    from ffd.stats import auc
    df = pd.DataFrame({"video_id": [f"v{i}" for i in range(1000)], "frame_idx": 0, "label": yt, "method": "x", "logit": zt})
    assert C._block(df, cal, 0)["auc_frame"] == pytest.approx(auc(yt, zt))  # T đơn điệu: AUC frame = AUC logit
    assert "tau_logit" in cal


def test_calibrate_run_records_val_hash_and_t_bound(run_dir):
    import hashlib

    r = json.loads(C.calibrate_run(run_dir).read_text(encoding="utf-8"))
    assert r["scores_val_sha256"] == hashlib.sha256((run_dir / "scores_val.parquet").read_bytes()).hexdigest()
    assert r["T_at_bound"] in (True, False)
