"""Test vòng train theo epoch. Trạng thái: chưa chạy thử trên GPU.
Dữ liệu: data_root tổng hợp (MINH HỌA), CLIP tí hon ngẫu nhiên, CPU."""
import dataclasses
import json
import re

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from ffd import train as T  # noqa: E402
from ffd.config import TrainConfig  # noqa: E402
from ffd.train import epoch_batches, is_better, train  # noqa: E402

COLS = ["epoch", "step", "train_loss", "lr", "val_auc_frame", "val_bce", "val_acc", "val_precision", "val_recall",
        "val_f1", "frac_real", "frac_rep", "frac_jpeg", "seconds", "data_seconds", "val_seconds"]
OLD_COLS = ["epoch", "step", "train_loss", "lr", "val_auc_frame", "val_bce",
            "frac_real", "frac_rep", "frac_seam", "frac_jpeg", "seconds"]  # log trước 16/11


@pytest.fixture
def cfg_tiny(tiny, data_root, tmp_path):
    kw = {k: v for k, v in tiny.items() if k != "vision_config"}
    return TrainConfig(data_root=data_root, ckpt_root=tmp_path / "ck", arm="raw", seed=0, batch_size=32,
                       max_epochs=3, patience=5, num_workers=0, **kw)


def run(cfg, tiny, **kw):
    return train(cfg, vision_config=tiny["vision_config"], allow_cpu=True, **kw)


def scripted(monkeypatch, aucs, bce=0.5):
    """Thay val bằng chuỗi AUC (và BCE: số hoặc list) cho sẵn theo thứ tự gọi; trả list đếm số lần gọi."""
    calls = []

    def fake(model, val_df, cfg, device, loader=None):
        calls.append(1)
        b = bce[len(calls) - 1] if isinstance(bce, (list, tuple)) else bce
        return {"auc_frame": aucs[len(calls) - 1], "bce": b, "acc": 0.5, "precision": 0.5, "recall": 0.5,
                "f1": 0.5}

    monkeypatch.setattr(T, "_validate", fake)
    return calls


def test_train_writes_outputs(cfg_tiny, tiny):
    d = run(cfg_tiny, tiny)
    assert d == cfg_tiny.ckpt_root / "raw"
    log = pd.read_csv(d / "train_log.csv")
    assert list(log.columns) == COLS and len(COLS) == 16
    assert (log.data_seconds >= 0).all() and (log.val_seconds > 0).all()
    assert (log.data_seconds + log.val_seconds <= log.seconds + 1e-6).all()
    for c in ("val_auc_frame", "val_acc", "val_precision", "val_recall", "val_f1"):
        assert log[c].notna().all() and ((log[c] >= 0) & (log[c] <= 1)).all(), c
    done = json.loads((d / "done.flag").read_text())
    assert (d / "best.pt").exists() and done["epochs_run"] == len(log) == 3
    assert list(log.epoch) == [1, 2, 3] and list(log.step) == [3, 6, 9]  # 96 ảnh / 32 = 3 bước/epoch
    assert done["total_steps"] == 9 and done["stopped_early"] is False
    assert np.isfinite(log.train_loss).all() and (log.seconds > 0).all()
    assert ((log.val_auc_frame >= 0) & (log.val_auc_frame <= 1)).all()
    assert (log.frac_real == 16 / 96).all() and (log.frac_rep == 0).all()
    best = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
    assert set(best) == {"trainable", "epoch", "step", "auc_frame", "bce"} and best["epoch"] == done["best_epoch"]
    last = torch.load(d / "last.pt", map_location="cpu", weights_only=False)
    assert {"trainable", "optimizer", "scheduler", "rng", "epoch", "step", "best", "best_state",
            "bad_epochs"} <= set(last) and last["epoch"] == 3
    info = json.loads((d / "run_info.json").read_text(encoding="utf-8"))
    assert info["model_commit"] == "local" and info["config"]["arm"] == "raw"


def test_epoch_visits_each_item_once():
    b = epoch_batches(10, 4, seed=0, epoch=1)
    assert [len(x) for x in b] == [4, 4, 2]  # batch cuối nhỏ vẫn giữ
    flat = [i for x in b for i in x]
    assert sorted(flat) == list(range(10))
    g = torch.Generator().manual_seed(0 * 100_003 + 1)
    assert flat == torch.randperm(10, generator=g).tolist()
    assert flat != [i for x in epoch_batches(10, 4, seed=0, epoch=2) for i in x]


def test_tie_break_by_bce():
    assert is_better((0.99995, 0.20), (0.99990, 0.30)) and not is_better((0.99995, 0.40), (0.99990, 0.30))
    assert is_better((0.98, 0.9), None)
    assert is_better((0.99, 0.5), (0.98, 0.1)) and not is_better((0.97, 0.1), (0.98, 0.5))


def test_early_stopping(cfg_tiny, tiny, monkeypatch):
    calls = scripted(monkeypatch, [0.6, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.9, 0.9, 0.9])
    d = run(dataclasses.replace(cfg_tiny, max_epochs=10, batch_size=96), tiny)
    done = json.loads((d / "done.flag").read_text())
    assert len(calls) == 7 and done == {"epochs_run": 7, "best_epoch": 2, "stopped_early": True, "total_steps": 7}
    assert torch.load(d / "best.pt", map_location="cpu", weights_only=False)["epoch"] == 2


def test_resume_keeps_patience(cfg_tiny, tiny, monkeypatch, tmp_path):
    aucs = [0.6, 0.7, 0.7, 0.7, 0.7]
    c = dataclasses.replace(cfg_tiny, max_epochs=5, patience=2)
    scripted(monkeypatch, aucs)
    ref = run(dataclasses.replace(c, ckpt_root=tmp_path / "ref"), tiny)
    assert json.loads((ref / "done.flag").read_text())["epochs_run"] == 4

    class Stop(Exception):
        pass

    save = T._atomic_save

    def save_then_stop(obj, path):
        save(obj, path)
        if path.name == "last.pt" and obj["epoch"] == 3:
            raise Stop

    calls = scripted(monkeypatch, aucs)
    monkeypatch.setattr(T, "_atomic_save", save_then_stop)
    with pytest.raises(Stop):
        run(c, tiny)
    d = c.ckpt_root / "raw"
    assert not (d / "done.flag").exists() and len(pd.read_csv(d / "train_log.csv")) == 3
    monkeypatch.setattr(T, "_atomic_save", save)
    with pytest.raises(FileExistsError):
        run(c, tiny)  # còn kết quả dở: phải resume hoặc force
    run(c, tiny, resume=True)  # bad_epochs = 1 đọc từ last.pt -> dừng sau epoch 4
    assert len(calls) == 4
    a, b = pd.read_csv(ref / "train_log.csv"), pd.read_csv(d / "train_log.csv")
    timing = ["seconds", "data_seconds", "val_seconds"]  # thời gian thực, khác nhau giữa hai lần chạy
    pd.testing.assert_frame_equal(a.drop(columns=timing), b.drop(columns=timing))
    assert json.loads((ref / "done.flag").read_text()) == json.loads((d / "done.flag").read_text())
    ba = torch.load(ref / "best.pt", map_location="cpu", weights_only=False)
    bb = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
    assert ba["epoch"] == bb["epoch"] == 2
    assert all(torch.equal(ba["trainable"][k], bb["trainable"][k]) for k in ba["trainable"])


def test_resume_with_old_11_col_log(cfg_tiny, tiny, monkeypatch, capsys):
    """Log cũ 11 cột (có frac_seam, trước 16/11): resume ghi lại header 16 cột hiện tại, ô thiếu để trống, cột
    frac_seam bị bỏ, epoch mới đủ chỉ số. In dòng epoch đúng mẫu."""
    c = dataclasses.replace(cfg_tiny, max_epochs=2, batch_size=96)
    save = T._atomic_save

    class Stop(Exception):
        pass

    def save_then_stop(obj, path):
        save(obj, path)
        if path.name == "last.pt" and obj["epoch"] == 1:
            raise Stop

    monkeypatch.setattr(T, "_atomic_save", save_then_stop)
    with pytest.raises(Stop):
        run(c, tiny)
    monkeypatch.setattr(T, "_atomic_save", save)
    p = c.ckpt_root / "raw" / "train_log.csv"
    pd.read_csv(p).assign(frac_seam=0.0)[OLD_COLS].to_csv(p, index=False)  # giả lập log định dạng cũ
    run(c, tiny, resume=True)
    log = pd.read_csv(p)
    assert list(log.columns) == COLS and list(log.epoch) == [1, 2]
    assert log.loc[0, ["val_acc", "val_precision", "val_recall", "val_f1"]].isna().all()
    assert log.loc[1, ["val_acc", "val_precision", "val_recall", "val_f1"]].between(0, 1).all()
    err = capsys.readouterr().err
    assert re.search(r"\[raw\] epoch 2: loss \d+\.\d{4} \| val ACC \d\.\d{4} AUC \d\.\d{4} PREC \d\.\d{4} "
                     r"REC \d\.\d{4} F1 \d\.\d{4} BCE \d+\.\d{4} \| best e\d+, bad \d+/5", err)


def test_refuse_finished_run(cfg_tiny, tiny):
    d = cfg_tiny.ckpt_root / "raw"
    d.mkdir(parents=True)
    (d / "result.json").write_text("{}")
    with pytest.raises(FileExistsError):
        run(cfg_tiny, tiny)


def test_raw_rep_fracs(cfg_tiny, tiny):
    """Dữ liệu tổng hợp: raw 96 ảnh (16 real), rep 16; dòng seam cũ trong manifest bị bỏ qua."""
    c = dataclasses.replace(cfg_tiny, max_epochs=1, p_jpeg=1.0)
    raw = pd.read_csv(run(c, tiny) / "train_log.csv")
    assert (raw.frac_rep == 0).all() and (raw.frac_jpeg == 1.0).all() and "frac_seam" not in raw.columns
    aug = pd.read_csv(run(dataclasses.replace(c, arm="raw_rep"), tiny) / "train_log.csv")
    assert (aug.frac_rep == 16 / 112).all() and (aug.frac_real == 16 / 112).all()


def test_nan_loss_writes_error(cfg_tiny, tiny, monkeypatch):
    from ffd.heads.binary import BinaryHead

    monkeypatch.setattr(BinaryHead, "loss", lambda self, pred, tg: (pred["logit"].sum() * float("nan"), {}))
    with pytest.raises(FloatingPointError):
        run(cfg_tiny, tiny)
    err = json.loads((cfg_tiny.ckpt_root / "raw" / "error.json").read_text(encoding="utf-8"))
    assert err["epoch"] == 1 and err["step"] == 1 and err["video_ids"]


def test_missing_cuda_raises(cfg_tiny, tiny, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        train(cfg_tiny, vision_config=tiny["vision_config"])


def test_score_frames_order(cfg_tiny, tiny):
    from ffd.data.ffpp import frames
    from ffd.model import Detector

    m = Detector(cfg_tiny, vision_config=tiny["vision_config"]).eval()
    df = frames(cfg_tiny.data_root, "ffpp", "val").iloc[:5]
    a = T.score_frames(m, df, 2, "cpu", 0, "t")
    b = T.score_frames(m, df.iloc[::-1], 3, "cpu", 0, "t")
    assert a.shape == (5,) and np.allclose(a, b[::-1], atol=1e-5)


def test_stopped_early_false_when_patience_hits_at_max_epochs(cfg_tiny, tiny, monkeypatch):
    """Đủ patience đúng ở epoch cuối (= max_epochs) -> stopped_early False (dừng vì hết epoch)."""
    scripted(monkeypatch, [0.6, 0.6, 0.6])
    d = run(dataclasses.replace(cfg_tiny, max_epochs=3, patience=2, batch_size=96), tiny)
    done = json.loads((d / "done.flag").read_text())
    assert done["epochs_run"] == 3 and done["stopped_early"] is False


def test_train_with_spawn_worker(cfg_tiny, tiny):
    """Hồi quy spawn (Windows): DataLoader num_workers=1 phải pickle được dataset/worker_init_fn. 1 epoch, 1 bước."""
    d = run(dataclasses.replace(cfg_tiny, max_epochs=1, num_workers=1, batch_size=96), tiny)
    assert json.loads((d / "done.flag").read_text())["epochs_run"] == 1


# ---- arm raw_rep ----
def test_train_aug_arms_record_aug_stats(cfg_tiny, tiny):
    d = run(dataclasses.replace(cfg_tiny, arm="raw_rep", run_name="raw_rep", max_epochs=1), tiny)
    info = json.loads((d / "run_info.json").read_text(encoding="utf-8"))
    assert info["aug_stats"] == {"n_rep": 16} and "arm_constants" not in info
    d = run(dataclasses.replace(cfg_tiny, max_epochs=1), tiny)
    assert "aug_stats" not in json.loads((d / "run_info.json").read_text(encoding="utf-8"))


# ---- chống overfit: select_metric, peft ln (03/12/2026) ----
def test_is_better_and_improved_bce():
    assert T.is_better((0.90, 0.20), (0.99, 0.30), metric="bce")  # BCE thấp hơn thắng dù AUC thấp hơn
    assert not T.is_better((0.99, 0.30), (0.90, 0.20), metric="bce")
    assert T.is_better((0.95, 0.20), (0.90, 0.20 + 5e-5), metric="bce")  # hòa BCE -> AUC cao hơn
    assert T.improved((0.5, 0.19), (0.5, 0.2), metric="bce") and not T.improved((0.9, 0.2), (0.5, 0.2), metric="bce")
    assert T.is_better((0.99, 0.30), (0.90, 0.20)) and T.improved((0.99, 0.3), (0.9, 0.2))  # mặc định auc như cũ


def test_select_metric_bce_picks_lowest_val_bce(cfg_tiny, tiny, monkeypatch):
    """AUC tăng dần nhưng BCE thấp nhất ở epoch 1 -> best.pt epoch 1, dừng sau patience epoch không giảm BCE."""
    scripted(monkeypatch, [0.90, 0.95, 0.99, 0.995], bce=[0.10, 0.20, 0.30, 0.40])
    c = dataclasses.replace(cfg_tiny, select_metric="bce", max_epochs=4, patience=2, batch_size=96)
    d = run(c, tiny)
    done = json.loads((d / "done.flag").read_text())
    assert done["best_epoch"] == 1 and done["epochs_run"] == 3 and done["stopped_early"] is True
    assert torch.load(d / "best.pt", map_location="cpu", weights_only=False)["bce"] == 0.10


def test_ln_tuning_trains_only_layernorm_and_head(cfg_tiny, tiny):
    c = dataclasses.replace(cfg_tiny, peft="ln", max_epochs=1, batch_size=96)
    d = run(c, tiny)
    sd = torch.load(d / "best.pt", map_location="cpu", weights_only=False)["trainable"]
    assert sd and all("norm" in k or k.startswith("head.") for k in sd)  # pre_layrnorm, layer_norm1/2, post_layernorm
    assert not any("lora_" in k for k in sd)
    info = json.loads((d / "run_info.json").read_text(encoding="utf-8"))
    assert info["config"]["peft"] == "ln" and info["n_trainable"] == sum(v.numel() for v in sd.values())
    assert "attn_implementation" in info


def test_ln_tuning_layernorm_has_no_weight_decay(cfg_tiny, tiny, monkeypatch):
    seen = {}
    orig = torch.optim.AdamW

    def spy(groups, **kw):
        seen["groups"] = groups
        return orig(groups, **kw)

    monkeypatch.setattr(torch.optim, "AdamW", spy)
    run(dataclasses.replace(cfg_tiny, peft="ln", max_epochs=1, batch_size=96), tiny)
    g = seen["groups"]
    assert len(g) == 2 and g[1]["weight_decay"] == 0.0 and g[0]["weight_decay"] == cfg_tiny.weight_decay
    assert len(g[0]["params"]) == 2  # chỉ head (weight, bias)
    seen.clear()
    run(dataclasses.replace(cfg_tiny, run_name="lora1", max_epochs=1, batch_size=96), tiny)
    assert len(seen["groups"]) == 1  # LoRA: một nhóm như cũ


def test_epoch_sampler_matches_set_epoch(data_root):
    """Chỉ số (epoch, i) cho đúng ảnh như set_epoch(epoch) + i: persistent worker không đổi dữ liệu."""
    from ffd.data.trainset import TrainList

    ds = TrainList(data_root, "raw_rep", 0, 0.5, 95)
    s = T.EpochBatchSampler(len(ds), 32, 0)
    s.set_epoch(3)
    assert [list(b) for b in s] == [[(3, i) for i in b] for b in T.epoch_batches(len(ds), 32, 0, 3)]
    ds.set_epoch(3)
    for i in (0, 7, len(ds) - 1):
        a, b = ds[(3, i)], ds[i]
        assert torch.equal(a["image"], b["image"]) and a["jpeg"] == b["jpeg"]
    ds.set_epoch(1)
    assert torch.equal(ds[(3, 7)]["image"], b["image"] if i == 7 else ds[(3, 7)]["image"])


def test_persistent_workers_same_result(cfg_tiny, tiny):
    """num_workers = 1 (worker sống qua 2 epoch) cho cùng train_loss với num_workers = 0."""
    a = pd.read_csv(run(dataclasses.replace(cfg_tiny, max_epochs=2, batch_size=96), tiny) / "train_log.csv")
    b = pd.read_csv(run(dataclasses.replace(cfg_tiny, run_name="w1", num_workers=1, max_epochs=2, batch_size=96),
                        tiny) / "train_log.csv")
    assert np.allclose(a.train_loss, b.train_loss, rtol=1e-5) and np.allclose(a.val_auc_frame, b.val_auc_frame)


# ---- Arm 1: sampler cân bằng 16/8/8 (06/12/2026) ----
QUOTA = {"real": 0.5, "fake": 0.25, "rep": 0.25}


def _groups(nr=50, nf=30, np_=20):
    return np.array(["real"] * nr + ["fake"] * nf + ["rep"] * np_)


def _comp(g, batch):
    return {k: sum(g[i] == k for i in batch) for k in QUOTA}


def test_balanced_batch_composition():
    g = _groups()
    s = T.BalancedEpochBatchSampler(g, 32, 0, QUOTA, n_batches=7)
    s.set_epoch(1)
    assert len(s.batches) == 7
    for b in s.batches:  # kể cả batch cuối
        assert _comp(g, b) == {"real": 16, "fake": 8, "rep": 8}
    first = [list(b) for b in s.batches]
    s.set_epoch(1)
    assert [list(b) for b in s.batches] == first
    s.set_epoch(2)
    assert [list(b) for b in s.batches] != first


def test_balanced_len_equals_arm0_batches():
    import math

    s = T.BalancedEpochBatchSampler(_groups(), 32, 0, QUOTA, n_batches=math.ceil(100 / 32))
    assert len(s) == 4 == len(list(iter(s)))


def test_balanced_real_cycles_uniformly():
    g = _groups()
    s = T.BalancedEpochBatchSampler(g, 32, 0, QUOTA, n_batches=7)  # 7*16 = 112 lượt real / 50 ảnh
    real_draws = [i for b in s.batches for i in b if g[i] == "real"]
    cnt = np.bincount(real_draws, minlength=50)[:50]
    assert set(cnt.tolist()) <= {2, 3} and cnt.sum() == 112
    half = len(s.batches) // 2
    for part in (s.batches[:half], s.batches[half:]):
        assert all(_comp(g, b)["real"] == 16 for b in part)


def test_balanced_occ_increments_and_seeds_differ(data_root, monkeypatch):
    from ffd.data import trainset as TS
    from ffd.data.trainset import TrainList

    g = np.array(["real"] * 4 + ["fake"] * 4 + ["rep"] * 3)  # rep (3) < quota (8): chọn có hoàn lại
    s = T.BalancedEpochBatchSampler(g, 32, 0, QUOTA, n_batches=2)
    s.set_epoch(1)
    keys = [k for b in s for k in b]
    seen, occ = {}, {}
    for e, i, o in keys:
        assert e == 1 and o == occ.get(i, 0)  # occ = số lần i đã được bốc trước đó trong epoch
        occ[i] = o + 1
    assert max(occ.values()) > 1 and any(o > 0 for _, _, o in keys)
    states = []
    orig = TS.train_transform

    def spy(img, rng, *a, **k):
        states.append(str(rng.bit_generator.state["state"]))
        return orig(img, rng, *a, **k)

    monkeypatch.setattr(TS, "train_transform", spy)
    ds = TrainList(data_root, "raw", 0, 0.5, 95)
    ds[(1, 3)], ds[(1, 3, 0)], ds[(1, 3, 1)], ds[(1, 3, 2)]
    assert states[0] == states[1] and len({states[1], states[2], states[3]}) == 3


def test_quota_rounding_and_invalid_quota_raise():
    g = _groups()
    assert T.BalancedEpochBatchSampler(g, 32, 0, QUOTA, 1).counts == {"real": 16, "fake": 8, "rep": 8}
    for bs, q in ((30, QUOTA), (2, QUOTA), (32, {"real": 0.5, "fake": 0.5, "rep": 0.5})):
        with pytest.raises(ValueError):
            T.BalancedEpochBatchSampler(g, bs, 0, q, 1)


def test_trainlist_int_key_unchanged(data_root):
    from ffd.data.trainset import TrainList

    ds = TrainList(data_root, "raw_rep", 0, 0.5, 95)
    ds.set_epoch(2)
    a, b, c = ds[5], ds[(2, 5)], ds[(2, 5, 0)]
    assert torch.equal(a["image"], b["image"]) and torch.equal(a["image"], c["image"]) and a["jpeg"] == c["jpeg"]


def test_balanced_empty_group_raises():
    g = np.array(["real"] * 10 + ["fake"] * 10)
    with pytest.raises(ValueError, match="rep"):
        T.BalancedEpochBatchSampler(g, 32, 0, QUOTA, 2)


def test_balanced_small_group_resamples():
    g = np.array(["real"] * 20 + ["fake"] * 20 + ["rep"] * 3)
    s = T.BalancedEpochBatchSampler(g, 32, 0, QUOTA, 3)
    for b in s.batches:
        assert _comp(g, b) == {"real": 16, "fake": 8, "rep": 8}
        assert all(0 <= i < len(g) for i in b)
    assert {i for b in s.batches for i in b if g[i] == "rep"} <= {40, 41, 42}


def test_train_uses_balanced_sampler(cfg_tiny, tiny):
    c = dataclasses.replace(cfg_tiny, arm="raw_rep", run_name="bal", sampler="balanced", max_epochs=2)
    d = run(c, tiny)  # raw_rep tổng hợp: 112 ảnh -> 4 batch/epoch như Arm 0
    log = pd.read_csv(d / "train_log.csv")
    assert (log.frac_real == 0.5).all() and (log.frac_rep == 0.25).all()
    assert json.loads((d / "done.flag").read_text())["total_steps"] == 2 * 4


def test_train_arm2_reads_blend_manifest(cfg_tiny, tiny, tmp_path):
    """Arm 2 trên dữ liệu tổng hợp: manifest blend, sampler cân bằng, batch/epoch theo N của Arm 0 (104 -> 4)."""
    import hashlib

    from synth_ffpp import make_data_root

    root = make_data_root(tmp_path / "d", blend=True)
    c = dataclasses.replace(cfg_tiny, data_root=root, arm="raw_rep_filt", run_name="a2", sampler="balanced",
                            aug_manifest="manifest_aug_blend", rep_label=0.9, strong_aug=True, max_epochs=2)
    d = run(c, tiny)
    log = pd.read_csv(d / "train_log.csv")
    assert (log.frac_real == 0.5).all() and (log.frac_rep == 0.25).all()  # 7 rep < hạn ngạch 8: bốc có hoàn lại
    assert json.loads((d / "done.flag").read_text())["total_steps"] == 2 * 4
    info = json.loads((d / "run_info.json").read_text(encoding="utf-8"))
    assert info["aug_stats"]["n_rep_before_blend_drop"] == 8 and info["aug_stats"]["n_rep"] == 7
    assert info["data_hashes"]["manifest_sha256"]["aug"] == hashlib.sha256(
        (root / "ffpp" / "manifest_aug_blend.parquet").read_bytes()).hexdigest()


def test_train_step_with_mask_loss_runs(cfg_tiny, tiny):
    c = dataclasses.replace(cfg_tiny, arm="raw_rep", run_name="m3", mask_loss=True, lambda_seg=0.3, max_epochs=1)
    d = run(c, tiny)
    log = pd.read_csv(d / "train_log.csv")
    assert len(log) == 1 and np.isfinite(log.train_loss).all()
    ck = torch.load(d / "last.pt", map_location="cpu", weights_only=False)
    assert any(k.startswith("mask_head.") for k in ck["trainable"])


# ---- Arm 4a: nhóm tham số LoRA+LN (06/12/2026) ----
def _opt_groups(tiny, **kw):
    from ffd.model import Detector

    kw = {"lora_r": 4, "lora_alpha": 8, "data_root": "x", **kw}
    m = Detector(TrainConfig(**kw), vision_config=tiny["vision_config"])
    return m, T.build_param_groups(m, TrainConfig(**kw))


def test_lora_ln_optimizer_groups_lrs(tiny):
    m, g = _opt_groups(tiny, peft="lora+ln", lr=1e-4, lr_ln=2e-5, weight_decay=0.01)
    assert [(x["lr"], x["weight_decay"]) for x in g] == [(1e-4, 0.01), (2e-5, 0.0)]
    ln = {id(p) for n, p in m.named_parameters() if n in m.no_decay_names()}
    assert {id(p) for p in g[1]["params"]} == ln and len(ln) > 0
    assert any(p.ndim == 1 for p in g[0]["params"])  # bias của head giữ weight decay như peft lora


def test_lora_only_groups_unchanged(tiny):
    """peft lora, không đầu mask: đúng một nhóm như cũ (state_dict optimizer của last.pt cũ vẫn nạp được)."""
    m, g = _opt_groups(tiny, peft="lora", lr=1e-4, weight_decay=0.01)
    assert len(g) == 1 and set(g[0]) == {"params", "weight_decay"} and g[0]["weight_decay"] == 0.01
    assert [id(p) for p in g[0]["params"]] == [id(p) for _, p in m.named_parameters() if p.requires_grad]
    m, g = _opt_groups(tiny, peft="ln")
    assert len(g) == 2 and all(set(x) == {"params", "weight_decay"} for x in g) and g[1]["weight_decay"] == 0.0


def test_mask_head_in_lr_group_and_param_count_matches(tiny):
    m, g = _opt_groups(tiny, peft="lora+ln", mask_loss=True, lr=1e-4, lr_ln=2e-5)
    mh = {id(p) for n, p in m.named_parameters() if n.startswith("mask_head.")}
    assert mh
    assert g[0]["lr"] == 1e-4
    assert mh <= {id(p) for p in g[0]["params"]} and not mh & {id(p) for p in g[1]["params"]}
    assert sum(p.numel() for x in g for p in x["params"]) == sum(p.numel() for p in m.parameters() if p.requires_grad)
    for kw in ({"peft": "lora", "mask_loss": True}, {"peft": "ln", "mask_loss": True}):  # mask_head không bao giờ rơi
        m, g = _opt_groups(tiny, **kw)
        assert sum(len(x["params"]) for x in g) == sum(1 for p in m.parameters() if p.requires_grad)


def test_train_lora_ln_runs_three_opt_groups(cfg_tiny, tiny):
    c = dataclasses.replace(cfg_tiny, peft="lora+ln", run_name="a4a", max_epochs=2, mask_loss=True)
    d = run(c, tiny)
    ck = torch.load(d / "last.pt", map_location="cpu", weights_only=False)
    assert [g["initial_lr"] for g in ck["optimizer"]["param_groups"]] == [1e-4, 2e-5]  # cosine giữ tỉ lệ lr
    assert ck["epoch"] == 2
    assert (d / "best.pt").exists()


def test_draw_stress_mask_never_real_and_rng_neutral_at_zero():
    labels = torch.tensor([0.0] * 50 + [1.0] * 50)
    torch.manual_seed(0)
    s0 = torch.get_rng_state()
    assert not T.draw_stress_mask(labels, 0.0).any() and torch.equal(torch.get_rng_state(), s0)  # p=0: không đụng RNG
    m = T.draw_stress_mask(labels, 1.0)
    assert not m[:50].any() and m[50:].all()
    frac = T.draw_stress_mask(torch.ones(2000), 0.5).float().mean()
    assert abs(float(frac) - 0.5) < 0.05


def test_real_rows_never_stressed_and_stressed_rows_zero_mask_weight(cfg_tiny, tiny, monkeypatch):
    pairs, mw = [], []
    orig_draw, orig_ml = T.draw_stress_mask, T.mask_loss

    def spy_draw(labels, p, generator=None):
        m = orig_draw(labels, p, generator)
        pairs.append((labels.clone(), m.clone()))
        return m

    def spy_ml(logit, gt, w, lam):
        mw.append(w.detach().clone().cpu())
        return orig_ml(logit, gt, w, lam)

    monkeypatch.setattr(T, "draw_stress_mask", spy_draw)
    monkeypatch.setattr(T, "mask_loss", spy_ml)
    c = dataclasses.replace(cfg_tiny, arm="raw_rep", run_name="a4b", peft="lora+ln", mask_loss=True, p_stress=1.0,
                            stress_k=0.35, max_epochs=1)
    run(c, tiny)
    assert len(pairs) == len(mw) == 4
    for (lab, sm), w in zip(pairs, mw):
        assert not (sm & (lab == 0)).any() and sm.any()  # real không bao giờ bị stress
        assert (w[sm] == 0).all()  # hàng bị stress: mask_w = 0
        assert (w[~sm & (lab == 0)] == 1).all()


# ---- sau review: nhóm seed riêng, stress tất định theo batch, frac_jpeg, balanced+raw ----
def test_balanced_groups_use_independent_permutations():
    g = np.array(["real"] * 20 + ["fake"] * 20 + ["rep"] * 20)
    s = T.BalancedEpochBatchSampler(g, 32, 0, QUOTA, n_batches=5)  # fake, rep cùng cỡ 20: không được cùng hoán vị
    fake = [i - 20 for b in s.batches for i in b if g[i] == "fake"]
    rep = [i - 40 for b in s.batches for i in b if g[i] == "rep"]
    assert fake != rep and sorted(fake[:20]) == list(range(20))


def test_draw_stress_mask_deterministic_given_generator():
    labels = torch.ones(64)
    a = T.draw_stress_mask(labels, 0.5, torch.Generator().manual_seed(7))
    b = T.draw_stress_mask(labels, 0.5, torch.Generator().manual_seed(7))
    c = T.draw_stress_mask(labels, 0.5, torch.Generator().manual_seed(8))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_stress_noise_reproducible_per_batch_seed(tiny):
    from ffd.model import Detector

    d = Detector(TrainConfig(data_root="x", lora_r=4, lora_alpha=8, peft="lora+ln"), vision_config=tiny["vision_config"]).train()
    x, sm = torch.randn(2, 3, 224, 224), torch.tensor([True, True])
    d.seed_stress(11)
    a = d(x, sm)["logit"]
    d.seed_stress(11)  # như sau resume: cùng (seed, epoch, bước) -> cùng nhiễu dù generator đã bị dùng trước đó
    b = d(x, sm)["logit"]
    d.seed_stress(12)
    c = d(x, sm)["logit"]
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_balanced_with_raw_arm_uses_half_real_half_fake(cfg_tiny, tiny):
    g = np.array(["real"] * 20 + ["fake"] * 60)
    s = T.BalancedEpochBatchSampler(g, 32, 0, T.BALANCED_RAW_QUOTA, n_batches=3)
    assert s.counts == {"real": 16, "fake": 16}
    assert all(sum(g[i] == "real" for i in b) == 16 and sum(g[i] == "fake" for i in b) == 16 for b in s.batches)
    c = dataclasses.replace(cfg_tiny, sampler="balanced", arm="raw", run_name="raw_bal", strong_aug=True, max_epochs=2)
    d = run(c, tiny)
    log = pd.read_csv(d / "train_log.csv")
    assert (log.frac_real == 0.5).all() and (log.frac_rep == 0.0).all()
    assert log.frac_jpeg.isna().all()


def test_frac_jpeg_blank_when_strong_aug(cfg_tiny, tiny):
    c = dataclasses.replace(cfg_tiny, arm="raw_rep", run_name="sa", strong_aug=True, max_epochs=1)
    assert pd.read_csv(run(c, tiny) / "train_log.csv").frac_jpeg.isna().all()
    c0 = dataclasses.replace(cfg_tiny, run_name="nosa", max_epochs=1, p_jpeg=1.0)
    assert (pd.read_csv(run(c0, tiny) / "train_log.csv").frac_jpeg == 1.0).all()


def test_compile_keys_outside_hash_and_validated(cfg_tiny, tmp_path):
    from ffd.config import config_hash, load_train_config

    assert config_hash(dataclasses.replace(cfg_tiny, compile=True, eval_batch_size=128)) == config_hash(cfg_tiny)
    y = tmp_path / "c.yaml"
    y.write_text(f"data_root: {tmp_path.as_posix()}\n", encoding="utf-8")
    for bad in ({"compile": "yes"}, {"eval_batch_size": 0}, {"eval_batch_size": 1.5}):
        with pytest.raises(ValueError):
            load_train_config(y, bad)


def test_compile_trunk_keeps_checkpoint_keys_and_outputs(tiny):
    from ffd.model import Detector

    cfg = TrainConfig(data_root=".", **{k: v for k, v in tiny.items() if k != "vision_config"})
    torch.manual_seed(0)
    m = Detector(cfg, vision_config=tiny["vision_config"])
    x = torch.rand(2, 3, 224, 224)
    ref, keys = m(x)["logit"].detach(), list(m.trainable_state_dict())
    T.compile_trunk(m, "cpu", backend="aot_eager")
    out = m(x)["logit"]
    out.sum().backward()
    assert torch.allclose(out.detach(), ref, atol=1e-5) and list(m.trainable_state_dict()) == keys


def test_train_with_compile_and_eval_batch_size(cfg_tiny, tiny, monkeypatch):
    monkeypatch.setenv("FFD_COMPILE_BACKEND", "aot_eager")
    seen = []
    orig = T.score_frames

    def spy(model, df, bs, *a, **kw):
        seen.append(bs)
        return orig(model, df, bs, *a, **kw)

    monkeypatch.setattr(T, "score_frames", spy)
    d = run(dataclasses.replace(cfg_tiny, compile=True, eval_batch_size=7, max_epochs=1), tiny)
    info = json.loads((d / "run_info.json").read_text(encoding="utf-8"))
    assert info["compile"] is True and info["eval_batch_size"] == 7 and seen == [7]
    ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
    assert not any("_orig_mod" in k for k in ck["trainable"])
