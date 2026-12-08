"""Test config v2. Trạng thái: chưa chạy thử trên GPU (test CPU)."""
from pathlib import Path

import pytest

from ffd.config import ARMS, config_hash, file_hash, load_train_config, run_name_of


def wr(tmp_path, text="data_root: D:/x\n"):
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_defaults(tmp_path):
    c = load_train_config(wr(tmp_path))
    assert (c.model_name, c.max_epochs, c.patience, c.p_jpeg, c.jpeg_q, c.arm) == \
        ("openai/clip-vit-base-patch16", 15, 5, 0.5, 95, "raw")
    assert run_name_of(c) == "raw" and ARMS == ("raw", "raw_rep", "raw_rep_filt")
    assert isinstance(c.data_root, Path) and isinstance(c.ckpt_root, Path)
    assert c.ckpt_root == Path("checkpoints/clip") and c.lora_targets == ("q_proj", "v_proj")
    assert c.tap_layers == () and c.batch_size == 32 and c.seed == 0
    assert c.lr == 1e-4 and c.grad_checkpointing is False
    assert c.model_class == "CLIPVisionModel" and len(c.image_mean) == 3 and len(c.image_std) == 3


def test_backbone_keys_validated(tmp_path):
    c = load_train_config(wr(tmp_path, "data_root: x\nimage_mean: [0.5, 0.5, 0.5]\nimage_std: [0.5, 0.5, 0.5]\n"))
    assert c.image_mean == (0.5, 0.5, 0.5) and isinstance(c.image_std, tuple)
    for k, v in (("image_mean", [0.5, 0.5]), ("image_std", [0.5, 0.0, 0.5])):
        with pytest.raises(ValueError, match=k):
            load_train_config(wr(tmp_path), {k: v})
    a, b = load_train_config(wr(tmp_path)), load_train_config(wr(tmp_path), {"model_class": "Dinov2Model"})
    assert config_hash(a) != config_hash(b)


def test_types_and_run_name(tmp_path):
    c = load_train_config(wr(tmp_path, "data_root: x\nlora_targets: [q_proj]\ntap_layers: [8]\nrun_name: foo\n"))
    assert c.lora_targets == ("q_proj",) and c.tap_layers == (8,) and run_name_of(c) == "foo"
    assert run_name_of(load_train_config(wr(tmp_path), {"arm": "raw_rep"})) == "raw_rep"


def test_rejects_old_keys(tmp_path):
    for k in ("prereg: null", "rho: 0.5", "total_steps: 10", "mode: raw", "selfblend: {}",
              "grad_accum: 1", "eval_every: 1", "ckpt_every: 1", "runs_root: r", "ffpp_root: r"):
        with pytest.raises(ValueError):
            load_train_config(wr(tmp_path, f"data_root: x\n{k}\n"))


def test_missing_data_root(tmp_path):
    with pytest.raises(ValueError):
        load_train_config(wr(tmp_path, "seed: 1\n"))


def test_validation(tmp_path):
    for k, v in (("arm", "bogus"), ("p_jpeg", 1.5), ("p_jpeg", -0.1), ("patience", 0), ("max_epochs", 0)):
        with pytest.raises(ValueError):
            load_train_config(wr(tmp_path), {k: v})


def test_arms(tmp_path):
    from ffd.config import AUG_ARMS
    assert AUG_ARMS == ("raw_rep", "raw_rep_filt")
    for arm in ARMS:
        assert load_train_config(wr(tmp_path), {"arm": arm}).arm == arm
    # arm cũ đã gỡ: _filt (còn ở tag detector_v1), raw_aug (có seam, bỏ 02/12/2026)
    for old in ("raw_aug", "raw_aug_filt", "raw_aug_filt_loc"):
        with pytest.raises(ValueError):
            load_train_config(wr(tmp_path), {"arm": old})


def test_hash_ignores_paths_and_workers(tmp_path):
    a = load_train_config(wr(tmp_path))
    b = load_train_config(wr(tmp_path), {"data_root": "E:/y", "ckpt_root": "z", "num_workers": 0, "run_name": "n"})
    c = load_train_config(wr(tmp_path), {"lr": 2e-4})  # khác mặc định 1e-4
    assert config_hash(a) == config_hash(b) != config_hash(c) and len(config_hash(a)) == 12


def test_hash_ignores_grad_checkpointing(tmp_path):
    """grad_checkpointing chỉ đổi bộ nhớ/tốc độ, không đổi phép toán -> cùng config_hash."""
    a = load_train_config(wr(tmp_path), {"grad_checkpointing": True})
    b = load_train_config(wr(tmp_path), {"grad_checkpointing": False})
    assert config_hash(a) == config_hash(b)


def test_file_hash(tmp_path):
    p = tmp_path / "f"; p.write_bytes(b"abc")
    assert len(file_hash(p)) == 12 and file_hash(p) == file_hash(p)


def test_backbone_folders_valid():
    """backbones/<backbone>/ có README.md; mỗi backbones/<backbone>/<peft>/ có config.yaml hợp lệ với peft = tên thư mục
    và ckpt_root = thư mục checkpoints/ của chính nó."""
    root = Path(__file__).resolve().parents[1]
    bbs = sorted(d for d in (root / "backbones").iterdir() if d.is_dir())
    assert "clip_vit_b16" in {d.name for d in bbs}
    hashes, n = set(), 0
    for bb in bbs:
        assert (bb / "README.md").is_file(), bb
        fts = sorted(d for d in bb.iterdir() if d.is_dir() and (d / "config.yaml").is_file())
        assert fts, f"{bb} không có thư mục kiểu fine-tune nào"
        for d in fts:
            assert (d / "checkpoints").is_dir(), d
            c = load_train_config(d / "config.yaml")
            assert c.peft == d.name, d
            assert c.ckpt_root == Path("backbones") / bb.name / d.name / "checkpoints", d
            assert c.arm == "raw" and (c.lr, c.p_jpeg, c.max_epochs) == (1e-4, 0.5, 15)
            hashes.add(config_hash(c))
            n += 1
    assert len(hashes) == n  # cấu hình khác -> config_hash khác
    lora = load_train_config(root / "backbones/clip_vit_b16/lora/config.yaml")
    assert lora.model_name == "openai/clip-vit-base-patch16" and lora.model_class == "CLIPVisionModel"
    assert config_hash(lora) == "5a15b889d0bf"  # trùng run B16 v2: so trực tiếp được
    ln = load_train_config(root / "backbones/clip_vit_b16/ln/config.yaml")
    assert (ln.peft, ln.feat_norm, ln.select_metric) == ("ln", True, "bce")


def test_new_options_default_keep_old_hash(tmp_path):
    """Khóa peft/feat_norm/select_metric ở giá trị mặc định không vào hash: run cũ giữ config_hash."""
    import dataclasses
    import hashlib
    import json

    from ffd.config import _HASH_SKIP, NEW_DEFAULTS, config_hash

    c = load_train_config(wr(tmp_path))
    old = {k: v for k, v in dataclasses.asdict(c).items() if k not in _HASH_SKIP and k not in NEW_DEFAULTS}
    want = hashlib.sha256(json.dumps(old, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
    assert config_hash(c) == want
    for kv in ({"peft": "ln"}, {"feat_norm": True}, {"select_metric": "bce"}):
        assert config_hash(load_train_config(wr(tmp_path), kv)) != want, kv
    for bad in ({"peft": "full"}, {"select_metric": "acc"}, {"feat_norm": "yes"}):
        with pytest.raises(ValueError):
            load_train_config(wr(tmp_path), bad)


ARM_KEYS = {"sampler": "epoch", "rep_label": 1.0, "strong_aug": False, "aug_manifest": "manifest_aug",
            "mask_loss": False, "lambda_seg": 0.3, "lr_ln": 2e-5, "p_stress": 0.0, "stress_k": 0.35}


def test_new_keys_default_do_not_change_hash(tmp_path):
    """Khóa arm 1-4 ở giá trị mặc định không đổi config_hash; config L14 hiện có giữ hash đã ghi (06/12/2026)."""
    a = load_train_config(wr(tmp_path))
    b = load_train_config(wr(tmp_path), dict(ARM_KEYS))
    assert config_hash(a) == config_hash(b)
    root = Path(__file__).resolve().parents[1]
    assert config_hash(load_train_config(root / "backbones/clip_vit_l14/lora/config.yaml")) == "b28cbdfdc1f8"


def test_new_key_changes_hash(tmp_path):
    base = config_hash(load_train_config(wr(tmp_path)))
    for kv in ({"sampler": "balanced", "arm": "raw_rep"}, {"rep_label": 0.9}, {"strong_aug": True}, {"mask_loss": True},
               {"aug_manifest": "manifest_aug_blend"}, {"lambda_seg": 0.5}, {"lr_ln": 1e-5}, {"p_stress": 0.5},
               {"stress_k": 0.5}, {"peft": "lora+ln"}):
        assert config_hash(load_train_config(wr(tmp_path), kv)) != base, kv  # (arm đổi cũng đổi hash: kiểm khóa còn lại ở test khác)


def test_invalid_values_rejected(tmp_path):
    bad = ({"sampler": "x"}, {"rep_label": 1.5}, {"rep_label": 0.0}, {"p_stress": 1.2}, {"p_stress": -0.1},
           {"stress_k": 0}, {"stress_k": 1}, {"aug_manifest": "x"}, {"mask_loss": 1}, {"strong_aug": 1},
           {"strong_aug": "yes"}, {"lambda_seg": -1}, {"lr_ln": 0})
    for kv in bad:
        with pytest.raises(ValueError):
            load_train_config(wr(tmp_path), kv)
    assert load_train_config(wr(tmp_path), {"peft": "lora+ln"}).peft == "lora+ln"


def test_numeric_arm_keys_reject_strings_and_bools_with_valueerror(tmp_path):
    for k in ("rep_label", "p_stress", "stress_k", "lambda_seg", "lr_ln"):
        for bad in ("0.5", True, None, [0.5]):
            with pytest.raises(ValueError, match=k):
                load_train_config(wr(tmp_path), {k: bad})


def test_balanced_sampler_allowed_for_raw_and_rep_arms(tmp_path):
    assert load_train_config(wr(tmp_path), {"sampler": "balanced", "arm": "raw"}).sampler == "balanced"
    assert load_train_config(wr(tmp_path), {"sampler": "balanced", "arm": "raw_rep"}).sampler == "balanced"
    assert load_train_config(wr(tmp_path), {"sampler": "balanced", "arm": "raw_rep_filt"}).sampler == "balanced"


def test_sampler_changes_hash_at_fixed_arm(tmp_path):
    for arm in ("raw", "raw_rep"):
        a = config_hash(load_train_config(wr(tmp_path), {"arm": arm}))
        assert a != config_hash(load_train_config(wr(tmp_path), {"arm": arm, "sampler": "balanced"}))
