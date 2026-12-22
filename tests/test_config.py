"""Test config. Trạng thái: chưa chạy thử trên GPU (test CPU)."""
import dataclasses
from pathlib import Path

import pytest

from ffd.config import ARMS, TrainConfig, config_hash, file_hash, load_train_config, run_name_of


def wr(tmp_path, text="data_root: D:/x\n"):
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_defaults(tmp_path):
    c = load_train_config(wr(tmp_path))
    assert (c.model_name, c.max_epochs, c.patience, c.p_jpeg, c.jpeg_q, c.arm) == \
        ("openai/clip-vit-base-patch16", 15, 5, 0.5, 95, "raw_rep_filt")
    assert run_name_of(c) == "raw_rep_filt" and ARMS == ("raw", "raw_rep", "raw_rep_filt")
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
    assert run_name_of(load_train_config(wr(tmp_path), {"arm": "raw_rep_filt"})) == "raw_rep_filt"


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
    import ffd.config as C
    assert C.AUG_ARMS == ("raw_rep", "raw_rep_filt") and C.FILTER_ARMS == ("raw_rep_filt",)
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
    """backbones/<backbone>/ có README.md; mỗi YAML trong backbones/<backbone>/<peft>/ hợp lệ với peft = tên thư mục
    và ckpt_root = thư mục checkpoints/ của chính nó."""
    root = Path(__file__).resolve().parents[1]
    bbs = sorted(d for d in (root / "backbones").iterdir() if d.is_dir())
    assert "clip_vit_b16" in {d.name for d in bbs}
    hashes, n = set(), 0
    for bb in bbs:
        assert (bb / "README.md").is_file(), bb
        fts = sorted(d for d in bb.iterdir() if d.is_dir() and any(d.glob("*.yaml")))
        assert fts, f"{bb} không có thư mục kiểu fine-tune nào"
        for d in fts:
            assert (d / "checkpoints").is_dir(), d
            for y in sorted(d.glob("*.yaml")):
                c = load_train_config(y)
                assert c.peft == d.name, y
                assert c.ckpt_root == Path("backbones") / bb.name / d.name / "checkpoints", y
                assert c.arm == ("raw_rep_filt" if y.stem == "config" else y.stem), y
                assert (c.lr, c.p_jpeg, c.max_epochs) == (1e-4, 0.5, 15), y
                hashes.add(config_hash(c))
                n += 1
    assert len(hashes) == n  # cấu hình khác -> config_hash khác
    lora = load_train_config(root / "backbones/clip_vit_b16/lora/raw.yaml")
    assert lora.model_name == "openai/clip-vit-base-patch16" and lora.model_class == "CLIPVisionModel"
    # Tắt balanced + StrongAug thì trùng hash run B16 cũ (arm raw)
    old = dataclasses.replace(lora, sampler=TrainConfig.sampler, strong_aug=TrainConfig.strong_aug)
    assert config_hash(old) == "5a15b889d0bf"
    assert not (root / "backbones/clip_vit_b16/ln").exists()  # LN-tuning thuần đã gỡ 09/12/2026


def test_new_options_default_keep_old_hash(tmp_path):
    """Khóa peft ở giá trị mặc định không vào hash: run cũ giữ config_hash."""
    import dataclasses
    import hashlib
    import json

    from ffd.config import _HASH_SKIP, NEW_DEFAULTS, config_hash

    c = load_train_config(wr(tmp_path))
    old = {k: v for k, v in dataclasses.asdict(c).items() if k not in _HASH_SKIP and k not in NEW_DEFAULTS}
    want = hashlib.sha256(json.dumps(old, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
    assert config_hash(c) == want
    assert config_hash(load_train_config(wr(tmp_path), {"peft": "lora+ln"})) != want
    for bad in ({"peft": "full"}, {"select_metric": "acc"}, {"feat_norm": "yes"}):
        with pytest.raises(ValueError):
            load_train_config(wr(tmp_path), bad)


ARM_KEYS = {"sampler": "epoch", "rep_frac": 0.25, "match_raw_steps": False,
            "rep_label": 1.0, "rep_label_min": None, "rep_label_area": 0.10, "strong_aug": False,
            "mask_loss": False, "lambda_seg": 0.3, "lr_ln": 2e-5, "p_stress": 0.0, "stress_k": 0.35}


def test_new_keys_default_do_not_change_hash(tmp_path):
    """Khóa arm ở giá trị mặc định không đổi config_hash; config L14 hiện có giữ hash đã ghi."""
    a = load_train_config(wr(tmp_path))
    b = load_train_config(wr(tmp_path), dict(ARM_KEYS))
    assert config_hash(a) == config_hash(b)
    root = Path(__file__).resolve().parents[1] / "backbones/clip_vit_l14/lora"
    l14 = load_train_config(root / "config.yaml")
    assert config_hash(dataclasses.replace(l14, arm="raw")) == "b28cbdfdc1f8"
    assert config_hash(load_train_config(root / "raw.yaml")) == "a1031788ec1f"


def test_new_key_changes_hash(tmp_path):
    base = config_hash(load_train_config(wr(tmp_path)))
    for kv in ({"sampler": "balanced"}, {"rep_frac": 0.125}, {"match_raw_steps": True},
               {"rep_label": 0.9}, {"rep_label_min": 0.7}, {"rep_label_area": 0.2},
               {"strong_aug": True}, {"mask_loss": True},
               {"lambda_seg": 0.5}, {"lr_ln": 1e-5}, {"p_stress": 0.5},
               {"stress_k": 0.5}, {"peft": "lora+ln"}):
        assert config_hash(load_train_config(wr(tmp_path), kv)) != base, kv


def test_invalid_values_rejected(tmp_path):
    bad = ({"sampler": "x"}, {"rep_label": 1.5}, {"rep_label": 0.0},
           {"rep_frac": 0.0}, {"rep_frac": 0.5}, {"rep_frac": -0.1}, {"match_raw_steps": 1},
           {"rep_label_min": 0.0}, {"rep_label": 0.8, "rep_label_min": 0.9}, {"rep_label_min": True},
           {"rep_label_area": 0.0}, {"rep_label_area": -0.1},
           {"p_stress": 1.2}, {"p_stress": -0.1},
           {"stress_k": 0}, {"stress_k": 1}, {"aug_manifest": "manifest_aug_blend"}, {"mask_loss": 1}, {"strong_aug": 1},
           {"strong_aug": "yes"}, {"lambda_seg": -1}, {"lr_ln": 0})
    for kv in bad:
        with pytest.raises(ValueError):
            load_train_config(wr(tmp_path), kv)
    assert load_train_config(wr(tmp_path), {"peft": "lora+ln"}).peft == "lora+ln"


def test_numeric_arm_keys_reject_strings_and_bools_with_valueerror(tmp_path):
    for k in ("rep_label", "rep_frac", "rep_label_area", "p_stress", "stress_k", "lambda_seg", "lr_ln"):
        for bad in ("0.5", True, None, [0.5]):
            with pytest.raises(ValueError, match=k):
                load_train_config(wr(tmp_path), {k: bad})


def test_balanced_sampler_allowed(tmp_path):
    assert load_train_config(wr(tmp_path), {"sampler": "balanced", "arm": "raw_rep_filt"}).sampler == "balanced"


def test_sampler_changes_hash_at_fixed_arm(tmp_path):
    for arm in ARMS:
        a = config_hash(load_train_config(wr(tmp_path), {"arm": arm}))
        assert a != config_hash(load_train_config(wr(tmp_path), {"arm": arm, "sampler": "balanced"}))


# ---- Khóa đã gỡ 09/12/2026: feat_norm, select_metric, peft "ln", arm raw/raw_rep ----
def test_removed_keys_default_values_accepted_and_dropped(tmp_path):
    """Config/run_info cũ còn feat_norm/select_metric/aug_manifest mặc định vẫn đọc được; khóa bị bỏ, không vào TrainConfig."""
    from ffd.config import REMOVED_KEYS
    assert REMOVED_KEYS == {"feat_norm": False, "select_metric": "auc", "aug_manifest": "manifest_aug"}
    names = {f.name for f in dataclasses.fields(TrainConfig)}
    assert not names & set(REMOVED_KEYS)
    c = load_train_config(wr(tmp_path, "data_root: x\nfeat_norm: false\nselect_metric: auc\naug_manifest: manifest_aug\n"))
    assert c == load_train_config(wr(tmp_path, "data_root: x\n"))
    for kv in ({"feat_norm": False}, {"select_metric": "auc"}):  # qua overrides (--set) cũng vậy
        assert load_train_config(wr(tmp_path, "data_root: x\n"), kv) == c, kv


def test_removed_keys_other_values_rejected(tmp_path):
    for kv in ({"feat_norm": True}, {"select_metric": "bce"}, {"peft": "ln"}):
        with pytest.raises(ValueError):
            load_train_config(wr(tmp_path), kv)
    with pytest.raises(ValueError, match="feat_norm"):
        load_train_config(wr(tmp_path, "data_root: x\nfeat_norm: true\n"))
    with pytest.raises(ValueError, match="select_metric"):
        load_train_config(wr(tmp_path, "data_root: x\nselect_metric: bce\n"))


def test_removed_keys_do_not_change_hash(tmp_path):
    base = load_train_config(wr(tmp_path))
    for text in ("feat_norm: false\n", "select_metric: auc\n", "feat_norm: false\nselect_metric: auc\n"):
        assert config_hash(load_train_config(wr(tmp_path, "data_root: D:/x\n" + text))) == config_hash(base), text


def test_drop_removed_keys_does_not_mutate_input():
    from ffd.config import drop_removed_keys
    d = {"data_root": "x", "feat_norm": False, "select_metric": "auc"}
    assert drop_removed_keys(d, "t") == {"data_root": "x"} and "feat_norm" in d
    with pytest.raises(ValueError, match="run_info"):
        drop_removed_keys({"select_metric": "bce"}, "run_info")


@pytest.mark.parametrize("arm,want", [("raw", "a1031788ec1f"), ("raw_rep", "f165a0967345"),
                                      ("raw_rep_filt", "b515c790bd9b")])
def test_arm_yaml_matches_main_run(arm, want):
    """YAML 3 arm phải ra đúng config_hash của run chính."""
    cfg = load_train_config(Path(__file__).resolve().parents[1] / f"backbones/clip_vit_l14/lora/{arm}.yaml")
    assert config_hash(cfg) == want
    assert str(cfg.data_root).endswith("preprocessing_v2")
