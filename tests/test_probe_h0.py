"""Test probe H0 trên CPU với CLIP tí hon và dữ liệu tổng hợp (MINH HỌA)."""
import json
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from ffd.guards import LeakageError
from mllm import probe_h0 as H
from mllm.rewards import VALID_REGIONS

REGIONS = ("eyes", "nose+skin", "mouth", "eyes+nose+mouth+skin")


@pytest.fixture
def root(data_root, tmp_path):
    """data_root riêng có manifest_aug_val và nhãn vùng đa dạng ở cả train lẫn val."""
    r = tmp_path / "d"
    shutil.copytree(data_root, r)
    ff = r / "ffpp"
    aug = pd.read_parquet(ff / "manifest_aug.parquet")
    raw = pd.read_parquet(ff / "manifest_raw.parquet")
    aug = aug[aug.kind == "rep"].reset_index(drop=True)
    aug["r"], aug["mask_frac_final"] = 1.0, 0.1
    aug["regions"] = [REGIONS[i % 4] for i in range(len(aug))]
    aug.to_parquet(ff / "manifest_aug.parquet", index=False)
    vr = raw[(raw.split == "val") & (raw.label == 0)].reset_index(drop=True)
    val = aug.iloc[:len(vr)].copy()
    val["tid"], val["frame_idx"], val["path"] = vr.tid, vr.frame_idx, vr.path
    val["in_cprf"] = [i % 2 == 0 for i in range(len(val))]
    val.to_parquet(ff / "manifest_aug_val.parquet", index=False)
    return r


@pytest.fixture
def spec(tiny, tmp_path):
    from ffd.config import TrainConfig
    from ffd.model import Detector
    from mllm.specialist import FrozenSpecialist

    torch.manual_seed(0)
    det = Detector(TrainConfig(data_root=tmp_path, lora_r=4, lora_alpha=8), vision_config=tiny["vision_config"])
    with torch.no_grad():  # LoRA khởi tạo B = 0 nên trùng CLIP gốc; đặt khác 0 để phân biệt hai trunk
        for n, p in det.named_parameters():
            if "lora_B" in n:
                p.normal_(std=0.1)
    return FrozenSpecialist(detector=det, tap_layers=(12, 24))


def test_run_probe_end_to_end(spec, root, tmp_path):
    before = {k: v.clone() for k, v in spec.state_dict().items()}
    res = H.run_probe(spec, root, tmp_path / "o", epochs=2, batch_size=4, specialist_raw_sha="x")
    assert len(res["rows"]) == 2 * 2 * 2 and res["primary"] == "lora_L24_rep"
    assert res["n_val"] == 8 and res["same_data_as_specialist"] is False
    assert all(torch.equal(v, before[k]) for k, v in spec.state_dict().items())
    saved = json.loads((tmp_path / "o" / "result_h0.json").read_text(encoding="utf-8"))
    assert saved["verdict"] == res["verdict"] == "too_small"  # mẫu nhỏ không được ra kết luận
    assert len(pd.read_parquet(tmp_path / "o" / "scores_h0.parquet")) == 8
    assert "manifest_raw khác" in (tmp_path / "o" / "result_h0.md").read_text(encoding="utf-8")


def test_extract_maps_sources_and_trunks(spec):
    b = {"rep": torch.rand(2, 3, 224, 224), "real": torch.rand(2, 3, 224, 224), "y": torch.zeros(2, 4)}
    t = H.extract(spec, b, H.TRUNKS, "cpu")
    # layer cuối đúng là patch_last mà LLM nhận
    torch.testing.assert_close(t["lora_L24_rep"], spec(b["rep"])["patch_last"], atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(t["lora_L24_real"], spec(b["real"])["patch_last"], atol=1e-4, rtol=1e-3)
    assert not torch.allclose(t["clip_L24_rep"], t["lora_L24_rep"], atol=1e-3)
    # tắt adapter chỉ trong lúc trích: lần gọi sau vẫn có LoRA
    torch.testing.assert_close(spec(b["rep"])["patch_last"], t["lora_L24_rep"], atol=1e-4, rtol=1e-3)


def test_load_pairs_guards(root):
    with pytest.raises(LeakageError):
        H.load_pairs(root, "test")
    p = root / "ffpp" / "manifest_aug_val.parquet"
    d = pd.read_parquet(p)
    d.loc[0, "tid"] = "000"  # tid của train
    d.to_parquet(p, index=False)
    with pytest.raises(LeakageError, match="ngoài split"):
        H.load_pairs(root, "val")


def test_filter_modes_apply_to_train_and_val(spec, root, tmp_path):
    p = root / "ffpp" / "manifest_aug.parquet"
    d = pd.read_parquet(p)
    d.loc[::2, "r"] = 0.25  # rep mờ: chỉ bộ lọc cũ mới bỏ
    d.to_parquet(p, index=False)
    n = {m: (len(H.load_pairs(root, "train", m)), len(H.load_pairs(root, "val", m))) for m in H.FILTER_MODES}
    assert n["none"] == n["stratified"] == (len(d), 8) and n["cprf"][0] < len(d) and n["cprf"][1] == 4
    res = H.run_probe(spec, root, tmp_path / "o", epochs=1, batch_size=4, filter_mode="stratified", max_train=8)
    assert res["config"]["filter_mode"] == "stratified" and res["n_train"] == 8 and res["n_val"] == 8
    assert "`stratified`" in (tmp_path / "o" / "result_h0.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="filter_mode"):
        H.load_pairs(root, "train", "x")


def test_old_prefiltered_val_manifest_is_refused(root):
    p = root / "ffpp" / "manifest_aug_val.parquet"
    pd.read_parquet(p).drop(columns="in_cprf").to_parquet(p, index=False)
    with pytest.raises(ValueError, match="in_cprf"):
        H.load_pairs(root, "val")


def test_stratified_fills_rare_cells_first():
    df = pd.DataFrame({"regions": ["skin"] * 90 + ["nose"] * 3 + ["eyes"] * 30, "method": "NT", "i": range(123)})
    s = H.stratified(df, 43, 0)
    assert s.regions.value_counts().to_dict() == {"skin": 20, "eyes": 20, "nose": 3} and s.i.is_unique
    assert s.equals(H.stratified(df, 43, 0)) and len(H.stratified(df, None, 0)) == 123


def test_mask_target_grid(root):
    df = H.load_pairs(root, "train")
    it = H.PairData(df, 16)[0]
    m = it["mask"].reshape(16, 16)
    g = cv2.imread(str(df.mask_path[0]), 0)
    assert m[8, 6] == 1.0 and m[0, 0] == 0.0 and m[8, 12] == 0.0  # hộp lệch trái, giữa ảnh
    assert float(m.mean()) == pytest.approx(g.mean() / 255, abs=0.02)


@pytest.mark.parametrize("signal", [True, False])
def test_probe_finds_planted_region_only_if_present(signal):
    """Vùng r bị thay -> dấu vết ở patch của r. Có tín hiệu: AUC cao; không: quanh 0.5."""
    torch.manual_seed(0)
    n, d = 1200, 24
    y = (torch.rand(n, 4) < 0.5).float()
    x = torch.randn(n, 16, d)
    for r in range(4):
        x[:, r * 4:(r + 1) * 4, r] += 3.0  # token cho biết patch thuộc bộ phận nào
        if signal:
            x[:, r * 4:(r + 1) * 4, 10] += 2.5 * y[:, r:r + 1]  # hướng "giả" dùng chung cho mọi vùng
    pr = H.Probe(d)
    opt = torch.optim.AdamW(pr.parameters(), lr=1e-2)
    for _ in range(150):
        i = torch.randint(0, 800, (128,))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(pr(x[i])[0], y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    pr.eval()
    a = H.part_auc(y[800:].numpy().astype(int), pr(x[800:])[0].detach().numpy()).mean()
    assert a > 0.85 if signal else 0.42 < a < 0.58


def test_metrics_and_verdict():
    assert H.patch_auc(np.array([1.0, 0.8, 0.3, 0.0]), np.array([3.0, 2.0, 9.0, 1.0])) == 1.0  # patch biên bị bỏ
    assert np.isnan(H.patch_auc(np.zeros(4), np.arange(4.0)))
    y = np.array([[1, 1], [0, 1], [1, 1], [0, 1]])
    a = H.part_auc(y, y.astype(float))
    assert a[0] == 1.0 and np.isnan(a[1])
    assert H.verdict(0.9, [0.87, 0.93], 0.5)[0] == "has_info"
    assert H.verdict(0.6, [0.58, 0.62], 0.5)[0] == "lacks_info"
    assert H.verdict(0.7, [0.68, 0.72], 0.5)[0] == "partial"
    assert H.verdict(0.9, [0.87, 0.93], 0.7)[0] == "confounded"
    assert H.verdict(float("nan"), [0, 1], 0.5)[0] == "invalid"
    assert "Chưa chắc chắn" in H.verdict(0.81, [0.78, 0.84], 0.5)[1]


def test_requires_last_layer(spec, root, tmp_path):
    spec.tap_layers = (12,)
    with pytest.raises(ValueError, match="layer cuối"):
        H.run_probe(spec, root, tmp_path)


def test_region_order_matches_eval():
    assert VALID_REGIONS == ("eyes", "nose", "mouth", "skin")
