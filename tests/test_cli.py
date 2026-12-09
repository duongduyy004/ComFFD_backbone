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


# ---- Arm 1-5: YAML và lệnh chạy (06/12/2026) ----
ARM_YAMLS = ["raw_rep_filt", "raw_rep_filt_blend", "raw_rep_filt_mask", "raw_rep_filt_stress"]
INTRODUCES = {  # khóa mỗi arm được phép đổi so với arm liền trước (ngoài run_name) và khóa bắt buộc phải đổi
    "raw_rep_filt": ({"arm", "sampler", "rep_label", "strong_aug"}, {"sampler", "rep_label", "strong_aug"}),
    "raw_rep_filt_blend": ({"aug_manifest"}, {"aug_manifest"}),
    "raw_rep_filt_mask": ({"mask_loss", "lambda_seg"}, {"mask_loss"}),
    "raw_rep_filt_stress": ({"peft", "lr_ln", "p_stress", "stress_k"}, {"peft", "p_stress"}),
}


def _arm_cfgs():
    import dataclasses
    from pathlib import Path

    from ffd.config import load_train_config

    root = Path(__file__).resolve().parents[1] / "backbones" / "clip_vit_l14" / "lora"
    arm0 = load_train_config(root / "config.yaml", {"arm": "raw_rep_filt"})  # Arm 0 = config L14 + arm raw_rep_filt
    return root, [arm0] + [load_train_config(root / f"{n}.yaml") for n in ARM_YAMLS], dataclasses


def test_all_arm_yamls_load_and_chain():
    from ffd.config import config_hash, load_train_config

    _, cfgs, dc = _arm_cfgs()
    for prev, cur, name in zip(cfgs, cfgs[1:], ARM_YAMLS):
        a, b = dc.asdict(prev), dc.asdict(cur)
        diff = {k for k in b if a[k] != b[k]} - {"run_name"}
        allowed, required = INTRODUCES[name]
        assert required <= diff <= allowed, (name, sorted(diff))
        assert cur.run_name == name and cur.arm == "raw_rep_filt"
    assert len({config_hash(c) for c in cfgs}) == len(cfgs)  # Arm 0-4 có hash khác nhau
    root = _arm_cfgs()[0]  # config.yaml + đối chứng raw, raw_rep + Arm 1-4 + nhánh thử nghiệm (Arm 1 + Mask, bỏ Arm 2)
    extra_yamls = {"raw_rep_filt_mask_noblend"}
    assert {p.stem for p in root.glob("*.yaml")} == {"config", "raw", "raw_rep", *ARM_YAMLS, *extra_yamls}
    # Arm 1 + Mask Loss (bỏ qua Arm 2 / rep_blend): chỉ khác raw_rep_filt ở mask_loss (và run_name), giữ manifest_aug
    arm1 = cfgs[1]
    arm1_mask = load_train_config(root / "raw_rep_filt_mask_noblend.yaml")
    a1, am = dc.asdict(arm1), dc.asdict(arm1_mask)
    assert {k for k in am if a1[k] != am[k]} - {"run_name"} == {"mask_loss"}
    assert arm1_mask.run_name == "raw_rep_filt_mask_noblend"
    assert arm1_mask.aug_manifest == "manifest_aug" and arm1_mask.mask_loss is True and arm1_mask.lambda_seg == 0.3
    assert config_hash(arm1_mask) not in {config_hash(c) for c in cfgs}


def test_strong_aug_baseline_yamls_load():
    from pathlib import Path

    from ffd.config import config_hash, load_train_config

    root = Path(__file__).resolve().parents[1] / "backbones" / "clip_vit_l14" / "lora"
    want = {"raw": ("raw", "balanced"), "raw_rep": ("raw_rep", "balanced")}
    cfgs = []
    for name, (arm, sampler) in want.items():
        c = load_train_config(root / f"{name}.yaml")
        assert c.run_name == name and c.arm == arm and c.sampler == sampler and c.strong_aug is True
        cfgs.append(c)
    assert config_hash(cfgs[0]) == "a1031788ec1f" and config_hash(cfgs[1]) == "f165a0967345"  # = trước 09/12/2026
    arm1 = load_train_config(root / "raw_rep_filt.yaml")
    assert len({config_hash(c) for c in [*cfgs, arm1]}) == len(cfgs) + 1


def test_readme_lists_arm_commands():
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    # README 09/12/2026: bảng arm ghi thư mục ở tiêu đề cột, mỗi dòng một `<arm>.yaml`; lệnh train trỏ tới Arm 1
    assert "| YAML (`backbones/clip_vit_l14/lora/`) |" in text
    for n in ARM_YAMLS:
        assert re.search(rf"^\| \d \| `{n}\.yaml` \|", text, re.M), n
    assert "ffd.cli train --config backbones/clip_vit_l14/lora/raw_rep_filt.yaml" in text
    assert re.search(r"ffd\.cli eval +--run", text)
    for s in ("ffd.cli calib --run", "build_rep_blend.py", "--check", "--write"):
        assert s in text, s
    assert text.index("--check") < text.index("--write")  # đúng thứ tự: kiểm, dry-run, rồi ghi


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
