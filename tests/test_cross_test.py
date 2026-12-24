"""Test chấm bộ cross-dataset (ffd.cross_test) và báo cáo ffd.cross_report. Dữ liệu tổng hợp (MINH HỌA)."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ffd import cross_report as R
from ffd import cross_test as T
from ffd import stats

CROP = {"n_candidates": 48, "n_keep": 32, "crop_margin_w": 0.125, "crop_margin_h": 0.125, "jpeg_quality": 95}


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_run(root, arm, seed, ds, y, shift, rng, sha="m1"):
    d = root / ds / R.run_name(arm, seed)
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"video_id": f"v{i:03d}", "frame_idx": f, "label": int(t), "method": "x", "logit": t * shift + e,
             "cluster": f"c{i // 4}"}
            for i, t in enumerate(y) for f, e in enumerate(rng.normal(size=2) * 0.3 + rng.normal())]
    pd.DataFrame(rows).to_parquet(d / "scores.parquet")
    block = {"auc": .8, "acc": .7, "precision": .7, "recall": .7, "f1": .7, "confusion_matrix": [[3, 1], [1, 3]],
             "n_videos_dropped": 2}
    (d / "result.json").write_text(json.dumps(
        {"arm": arm, "config": {"seed": seed, "manifest_sha256": {ds: sha}}, ds: block}), encoding="utf-8")


def _world(root, shifts, datasets=R.DATASETS):
    y = np.array([0, 1] * 60)
    for ds in datasets:
        for arm in R.ARMS:
            for s in R.SEEDS:
                _write_run(root, arm, s, ds, y, shifts[arm], np.random.default_rng(s))
    return root


def test_report_pass_and_fail(tmp_path):
    out = _world(tmp_path / "a", {"raw": 0.5, "raw_rep": 2.0, "raw_rep_filt": 0.5})
    R.write(out, 200)
    rep = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert rep["verdict"].startswith("ĐẠT") and set(rep["datasets"]) == set(R.DATASETS)
    d = rep["datasets"]["DFD"]
    assert d["n_clusters"] == 30 and (d["n_real"], d["n_fake"]) == (60, 60) and d["n_videos_dropped"] == 2
    assert d["frame"]["raw"]["tnr"] == 0.75 and d == json.loads((out / "DFD/report.json").read_text(encoding="utf-8"))
    x = d["diffs"]["raw_rep_filt - raw"]  # cùng điểm số: chênh lệch đúng 0
    assert x["mean"] == 0 and x["ci95"] == [0, 0] and set(x["delong_p"].values()) == {1.0}
    assert R.CRITERION in (out / "summary.md").read_text(encoding="utf-8")
    one = (out / "UADFV/report.md").read_text(encoding="utf-8")
    assert "## UADFV" in one and "## DFD" not in one and "Tiêu chí" not in one
    b = _world(tmp_path / "b", {"raw": 2.0, "raw_rep": 0.5, "raw_rep_filt": 2.0})
    assert R.verdict(R.build(b, 100)).startswith("KHÔNG ĐẠT")


def test_verdict_rules():
    def per(*means_lo):
        return {ds: {"diffs": {"raw_rep - raw": {"mean": m, "ci95": [lo, 1]}}} for ds, (m, lo) in zip(R.DATASETS, means_lo)}
    assert R.verdict(per((.01, -.01), (.01, .001), (.01, -.01))).startswith("ĐẠT")
    assert R.verdict(per((.01, -.01), (.01, -.001), (.01, -.01))).startswith("KHÔNG ĐẠT")  # không CI nào trên 0
    assert R.verdict(per((.05, .02), (.05, .02), (-.001, -.01))).startswith("KHÔNG ĐẠT")  # một bộ âm
    assert R.verdict(per((.05, .02), (.05, .02))).startswith("CHƯA KẾT LUẬN")


def test_partial_and_mismatched(tmp_path, capsys):
    root = _world(tmp_path, dict.fromkeys(R.ARMS, 1.0), datasets=("DFD",))
    assert set(R.build(root, 50)) == {"DFD"}
    p = root / "DFD/raw_s42/result.json"
    keep = p.read_text(encoding="utf-8")
    p.unlink()
    assert R.write(root, 50) == {} and "8/9" in capsys.readouterr().err and not (root / "summary.md").exists()
    p.write_text(keep.replace('"m1"', '"khac"'), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        R.build(root, 50)


def test_fast_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 300), rng.normal(size=300).round(1)  # có điểm trùng
    assert R._fast_auc(y, s) == pytest.approx(stats.auc(y, s), abs=1e-12)


# ---------------- evaluate_run(external=...) ----------------


@pytest.fixture(scope="module")
def ext(data_root, tmp_path_factory):
    """Run tí hon + thư mục DFD riêng ngoài data_root (chép từ celebdf tổng hợp, thêm cột cluster). params.json có `config` để kiểm tham số crop."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import CLIPVisionConfig

    from ffd.config import TrainConfig
    from ffd.train import train

    root = tmp_path_factory.mktemp("ext") / "dr"
    shutil.copytree(data_root, root)
    (root / "ffpp/params.json").write_text(json.dumps({"config": CROP}), encoding="utf-8")
    dfd = root.parent / "DFD"
    shutil.copytree(root / "celebdf", dfd)
    man = pd.read_parquet(dfd / "manifest.parquet")
    man.assign(cluster=man.video_id).to_parquet(dfd / "manifest.parquet")
    (dfd / "_state").mkdir()
    info = {"dataset": "DFD", "limit": None, "errors": [], "crop_config": CROP,
            "manifest_sha256": _sha(dfd / "manifest.parquet")}
    (dfd / "_state/complete.json").write_text(json.dumps(info), encoding="utf-8")
    vc = CLIPVisionConfig(hidden_size=32, intermediate_size=37, num_hidden_layers=24, num_attention_heads=4,
                          image_size=224, patch_size=14)
    cfg = TrainConfig(data_root=root, ckpt_root=tmp_path_factory.mktemp("ck"), run_name="raw_s42", arm="raw", seed=42, batch_size=32,
                      max_epochs=1, patience=5, num_workers=0, model_name="local-tiny", lora_r=4, lora_alpha=8,
                      lora_dropout=0.0, lora_targets=("q_proj", "v_proj"), grad_checkpointing=False)
    return train(cfg, vision_config=vc, allow_cpu=True), vc, root


def _config(tmp_path, ext, **kw):
    run, _, root = ext
    c = {"test": "DFD", "data": {"DFD": str(root.parent / "DFD")}, "data_root": str(root), "ckpt_root": str(run.parent),
         "arms": ["raw"], "seeds": [42], "out": str(tmp_path / "cross-test"), **kw}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(c), encoding="utf-8")
    return ["--config", str(p)]


def test_cross_test_end_to_end(ext, tmp_path, capsys):
    from ffd.evaluate import evaluate_run

    run, vc, root = ext
    kw = {"vision_config": vc, "device": "cpu"}
    before = sorted(p.name for p in run.iterdir())
    argv = _config(tmp_path, ext)
    assert T.main(argv, **kw) == 0
    d = tmp_path / "cross-test/DFD/raw_s42"
    assert sorted(p.name for p in d.iterdir()) == ["result.json", "result.md", "scores.parquet"]
    assert sorted(p.name for p in run.iterdir()) == before  # không ghi gì vào checkpoint
    r = json.loads((d / "result.json").read_text(encoding="utf-8"))
    assert "auc_video" in r["DFD"] and "celebdf" not in r and "| DFD |" in (d / "result.md").read_text(encoding="utf-8")
    assert r["config"]["manifest_sha256"]["DFD"] == _sha(root.parent / "DFD/manifest.parquet")
    a = pd.read_parquet(d / "scores.parquet")
    assert (a.cluster == a.video_id).all()
    capsys.readouterr()
    assert T.main(argv, **kw) == 0 and "đã chấm, bỏ qua" in capsys.readouterr().out
    (d / "result.json").write_text(json.dumps({"config": {"manifest_sha256": {"DFD": "cu"}}}), encoding="utf-8")
    assert T.main(argv, **kw) == 1 and "--force" in capsys.readouterr().err  # dữ liệu đã đổi
    assert T.main([*argv, "--force"], **kw) == 0
    evaluate_run(run, data_root=root, datasets=("celebdf",), **kw)
    assert np.array_equal(a.logit, pd.read_parquet(run / "scores_celebdf.parquet").logit)  # cùng ảnh → cùng điểm


def test_config_refuses(ext, tmp_path, capsys):
    for kw, msg in (({"test": ["dfd"]}, "chỉ nhận"), ({"test": []}, "ít nhất"), ({"test": ["UADFV"]}, "đường dẫn"),
                    ({"la": 1}, "khóa lạ"), ({"seeds": [42, 7]}, "raw_s7")):
        assert T.main(_config(tmp_path, ext, **kw)) == 1
        assert msg in capsys.readouterr().err
    assert not (tmp_path / "cross-test").exists()


def test_repo_config_is_valid():
    c = T.load(Path(__file__).parents[1] / "configs/cross_test.yaml")
    assert set(c["data"]) == set(R.DATASETS) and tuple(c["arms"]) == R.ARMS and tuple(c["seeds"]) == R.SEEDS


@pytest.mark.parametrize("change,msg", [({"limit": 3}, "chưa đủ"), ({"errors": ["v0"]}, "chưa đủ"),
                                        ({"manifest_sha256": "x"}, "manifest"),
                                        ({"crop_config": {**CROP, "crop_margin_w": 0.3}}, "crop khác"),
                                        ({"crop_config": None}, "crop khác")])
def test_check_external_refuses(ext, tmp_path, change, msg):
    from ffd.evaluate import check_external

    root = tmp_path / "dr"
    for src, sub in ((ext[2], "ffpp/params.json"), (ext[2].parent, "DFD/manifest.parquet"),
                     (ext[2].parent, "DFD/_state/complete.json")):
        (root / sub).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / sub, root / sub)
    check_external(root, "DFD", root / "DFD")
    p = root / "DFD/_state/complete.json"
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), **change}), encoding="utf-8")
    with pytest.raises(ValueError, match=msg):
        check_external(root, "DFD", root / "DFD")
