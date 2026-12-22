"""Test CLI v2 (parse lệnh, kiểm tham số trước khi chạy). Trạng thái: chưa chạy thử trên GPU."""
import subprocess
import sys

import pytest

from ffd.cli import build_parser, parse_sets


def run_cli(args):
    return subprocess.run([sys.executable, "-m", "ffd.cli", *args], capture_output=True, text=True)


def test_cli_parses_commands():
    p = build_parser()
    for argv in (["train", "--config", "c.yaml", "--set", "lr=1e-4"],
                 ["train", "--config", "c.yaml", "--resume"], ["train", "--config", "c.yaml", "--force"],
                 ["eval", "--run", "r"], ["eval", "--run", "r", "--data-root", "d"],
                 ["eval", "--run", "r", "--datasets", "val", "--force", "--no-progress"],
                 ["smoke", "--config", "c.yaml", "--steps", "5"]):
        a = p.parse_args(argv)
        assert a.cmd == argv[0] and callable(a.fn)
    with pytest.raises(SystemExit):
        p.parse_args(["report", "--runs-root", "r"])  # lệnh cũ đã bỏ
    # main, diagnose, lora-scale gỡ 09/12/2026
    for old in (["compare", "--ckpt-root", "ck"], ["main-v2", "--config", "c.yaml"], ["main", "--config", "c.yaml"],
                ["diagnose", "--ckpt-root", "ck"], ["lora-scale", "select", "--run", "r"]):
        with pytest.raises(SystemExit):
            p.parse_args(old)


def test_no_pilot_command():
    """Lệnh pilot đã bỏ (16/11): parser từ chối, không còn trong danh sách lệnh."""
    p = build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["pilot", "--config", "c.yaml"])
    assert "pilot" not in p.format_help()
    r = run_cli(["pilot", "--config", "c.yaml"])
    assert r.returncode != 0 and "invalid choice" in r.stderr


def test_parse_set():
    assert parse_sets(["lr=1e-4", "seed=2", "arm=raw_rep_filt", "num_workers=0", "grad_checkpointing=false",
                       "tap_layers=[8,16]"]) == \
        {"lr": 1e-4, "seed": 2, "arm": "raw_rep_filt", "num_workers": 0, "grad_checkpointing": False, "tap_layers": [8, 16]}
    with pytest.raises(ValueError):
        parse_sets(["noequals"])


def _cfg(tmp_path):
    c = tmp_path / "c.yaml"
    c.write_text(f"data_root: {tmp_path.as_posix()}/data\nckpt_root: {tmp_path.as_posix()}/ck\n", encoding="utf-8")
    return c


def test_train_resume_and_force_rejected(tmp_path):
    r = run_cli(["train", "--config", str(_cfg(tmp_path)), "--resume", "--force"])
    assert r.returncode != 0 and "--resume" in r.stderr and "Traceback" not in r.stderr
    assert not (tmp_path / "ck").exists()


def test_bad_config_key_clean_exit(tmp_path):
    r = run_cli(["train", "--config", str(_cfg(tmp_path)), "--set", "lrr=1"])
    assert r.returncode != 0 and "lrr" in r.stderr and "Traceback" not in r.stderr
    assert not (tmp_path / "ck").exists()


def test_malformed_set_clean_exit(tmp_path):
    r = run_cli(["train", "--config", str(_cfg(tmp_path)), "--set", "x=["])
    assert r.returncode != 0 and "Traceback" not in r.stderr


def test_smoke_steps_lt_2():
    pytest.importorskip("torch")
    from ffd.smoke import smoke

    with pytest.raises(ValueError):
        smoke(None, 1)


def test_smoke_dump_samples(data_root, tmp_path):
    """16 ảnh rep, trải đều theo manifest_aug, chép nguyên file (dữ liệu tổng hợp MINH HỌA)."""
    pytest.importorskip("torch")
    from ffd.smoke import N_SAMPLES, dump_samples

    assert dump_samples(data_root, "rep", tmp_path) == N_SAMPLES
    assert len(list(tmp_path.glob("rep_*.jpg"))) == 16 and not list(tmp_path.glob("seam_*"))


def test_eval_refuses_overwrite_without_force(tmp_path):
    run = tmp_path / "raw_rep_filt"
    run.mkdir()
    (run / "result.json").write_text("{}")
    r = run_cli(["eval", "--run", str(run)])
    assert r.returncode != 0 and "--force" in r.stderr and "Traceback" not in r.stderr
    assert (run / "result.json").read_text() == "{}"


def test_eval_rejects_bad_datasets(tmp_path):
    run = tmp_path / "raw_rep_filt"
    run.mkdir()
    r = run_cli(["eval", "--run", str(run), "--datasets", "bogus"])
    assert r.returncode != 0 and "bogus" in r.stderr and "Traceback" not in r.stderr


# ---- YAML 3 arm chính (raw, raw_rep, raw_rep_filt; bỏ mask/stress/blend) ----
def test_l14_arm_yamls_load():
    from pathlib import Path

    from ffd.config import config_hash, load_train_config

    root = Path(__file__).resolve().parents[1] / "backbones" / "clip_vit_l14" / "lora"
    assert {p.stem for p in root.glob("*.yaml")} == {"config", "raw", "raw_rep", "raw_rep_filt"}

    raw = load_train_config(root / "raw.yaml")
    rep = load_train_config(root / "raw_rep.yaml")
    filt = load_train_config(root / "raw_rep_filt.yaml")
    assert raw.run_name == "raw" and raw.arm == "raw" and raw.sampler == "balanced" and raw.strong_aug is True
    for c, arm in ((rep, "raw_rep"), (filt, "raw_rep_filt")):
        assert c.run_name == arm and c.arm == arm and c.sampler == "balanced" and c.strong_aug is True
        assert c.rep_frac == 0.25 and c.match_raw_steps is False
        assert c.rep_label == 0.9 and c.rep_label_min is None
        assert c.mask_loss is False and c.p_stress == 0.0 and c.peft == "lora"
    assert config_hash(raw) == "a1031788ec1f"
    assert len({config_hash(c) for c in (raw, rep, filt)}) == 3


def test_readme_lists_arm_commands():
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "| YAML (`backbones/clip_vit_l14/lora/`) |" in text
    assert "| `raw` | `raw.yaml` |" in text
    assert "| `raw_rep` | `raw_rep.yaml` |" in text
    assert "| `raw_rep_filt` | `raw_rep_filt.yaml` |" in text
    assert "ffd.cli train --config backbones/clip_vit_l14/lora/raw.yaml" in text
    assert "ffd.cli train --config backbones/clip_vit_l14/lora/raw_rep.yaml" in text
    assert "ffd.cli train --config backbones/clip_vit_l14/lora/raw_rep_filt.yaml" in text
    assert re.search(r"ffd\.cli eval +--run", text)
    assert "ffd.cli calib --run" in text
    assert "build_rep_blend.py" not in text


def test_cli_train_auto_runs_eval(tmp_path, monkeypatch):
    import ffd.cli as C
    import ffd.evaluate as E
    import ffd.train as T

    cfg_p = _cfg(tmp_path)
    calls = []

    def fake_train(cfg, *, resume=False, force=False):
        calls.append(("train", cfg.run_name, resume, force))
        return tmp_path / "ck" / (cfg.run_name or cfg.arm)

    def fake_eval(run, *, datasets=None):
        calls.append(("eval", run, datasets))
        return run / "result.json"

    monkeypatch.setattr(T, "train", fake_train)
    monkeypatch.setattr(E, "evaluate_run", fake_eval)

    assert C.main(["train", "--config", str(cfg_p)]) == 0
    assert calls == [
        ("train", None, False, False),
        ("eval", tmp_path / "ck" / "raw_rep_filt", C.EVAL_DATASETS),
    ]

    calls.clear()
    assert C.main(["train", "--config", str(cfg_p), "--no-eval"]) == 0
    assert calls == [("train", None, False, False)]

    # Không còn ngoại lệ run_name pilot/... (gỡ 09/12/2026): run nào cũng tự eval đủ EVAL_DATASETS
    calls.clear()
    assert C.main(["train", "--config", str(cfg_p), "--set", "run_name=pilot/x"]) == 0
    assert calls == [
        ("train", "pilot/x", False, False),
        ("eval", tmp_path / "ck" / "pilot/x", C.EVAL_DATASETS),
    ]


def test_cli_train_auto_eval_error_clean_exit(tmp_path, monkeypatch):
    import ffd.cli as C
    import ffd.evaluate as E
    import ffd.train as T

    monkeypatch.setattr(T, "train", lambda cfg, *, resume=False, force=False: tmp_path / "ck" / "raw_rep_filt")

    def boom(run, *, datasets=None):
        raise ValueError("hash lệch")

    monkeypatch.setattr(E, "evaluate_run", boom)
    with pytest.raises(SystemExit, match="Lỗi eval: hash lệch"):
        C.main(["train", "--config", str(_cfg(tmp_path))])
