"""Test đầu vùng trên CPU với CLIP tí hon và dữ liệu tổng hợp (MINH HỌA)."""
import json
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from ffd.guards import LeakageError
from mllm import region_head as H

LABS = [(1, 0, 0, -1), (0, 1, 0, 1), (0, 0, 1, 0), (1, 1, -1, 0)]


@pytest.fixture
def root(data_root, tmp_path):
    r = tmp_path / "d"
    shutil.copytree(data_root, r)
    ff = r / "ffpp"
    aug, raw = pd.read_parquet(ff / "manifest_aug.parquet"), pd.read_parquet(ff / "manifest_raw.parquet")
    raw["eye_dist"] = 66.07
    raw.to_parquet(ff / "manifest_raw.parquet", index=False)
    aug = aug[aug.kind == "rep"].reset_index(drop=True)
    aug["blur1_k"], aug["blur2_k"], aug["blur2_sigma"] = 5, 5, 5.0
    (ff / "e0").mkdir()
    for sp in ("train", "val", "test"):
        d = aug
        if sp != "train":
            vr = raw[(raw.split == sp) & (raw.label == 0)].reset_index(drop=True)
            d = aug.iloc[:len(vr)].copy()
            d["tid"], d["frame_idx"], d["path"] = vr.tid, vr.frame_idx, vr.path
        d.to_parquet(ff / ("manifest_aug.parquet" if sp == "train" else f"manifest_aug_{sp}.parquet"), index=False)
        lab = d[H.KEY].reset_index(drop=True)
        for j, g in enumerate(H.REGIONS):
            lab[f"lab_{g}"] = lab[f"vis_{g}"] = [LABS[i % 4][j] for i in range(len(d))]
        lab.sample(frac=1, random_state=0).to_parquet(ff / f"e0/labels_rep_{sp}.parquet", index=False)
        if sp == "train":
            continue
        fk = raw[(raw.split == sp) & (raw.label == 1)].reset_index(drop=True)
        f = fk[[*H.KEY, "path"]].assign(status="ok", mask_path="")
        for j, g in enumerate(H.REGIONS):
            f[f"vis_{g}"] = [LABS[i % 4][j] for i in range(len(f))]
        for i, q in enumerate(fk.itertuples()):
            m = np.zeros((q.h, q.w), np.uint8)
            m[q.h // 2:, :q.w // 2] = 255
            m[:, -3:] = 128
            f.loc[i, "mask_path"] = f"e0/m_{sp}_{i}.png"
            cv2.imencode(".png", m)[1].tofile(str(ff / f"e0/m_{sp}_{i}.png"))
        f.loc[0, "status"] = "misaligned"
        f.to_parquet(ff / f"e0/labels_fake_{sp}.parquet", index=False)
    return r


@pytest.fixture
def spec(tiny, tmp_path):
    from ffd.config import TrainConfig
    from ffd.model import Detector
    from mllm.specialist import FrozenSpecialist

    torch.manual_seed(0)
    det = Detector(TrainConfig(data_root=tmp_path, lora_r=4, lora_alpha=8), vision_config=tiny["vision_config"])
    return FrozenSpecialist(detector=det, tap_layers=(12, 24))


def test_train_then_eval_test_split(spec, root, tmp_path):
    before = {k: v.clone() for k, v in spec.state_dict().items()}
    kw = dict(epochs=2, per_epoch=8, batch_size=4, n_boot=5)
    res = H.run_train(spec, root, tmp_path / "o", specialist_raw_sha="x", **kw)
    assert res["verdict"].startswith("too_small") and res["same_data"] is False and len(res["train_log"]) == 2
    assert all(torch.equal(v, before[k]) for k, v in spec.state_dict().items())  # specialist không đổi
    assert "manifest_raw khác" in (tmp_path / "o/result_val.md").read_text(encoding="utf-8")
    assert len(pd.read_parquet(tmp_path / "o/scores_rep_val.parquet")) == 8
    assert len(pd.read_parquet(tmp_path / "o/scores_fake_val.parquet")) == 39  # bỏ dòng misaligned
    with pytest.raises(FileExistsError):
        H.run_train(spec, root, tmp_path / "o", **kw)
    heads, ck = H.load_heads(tmp_path / "o/head.pt")
    assert ck["thresholds"] == list(res["metrics"]["thresholds"].values()) and ck["tap_layers"] == [12, 24]
    again = H.predict_rep(spec, heads, H.load_rep(root, "val"), batch_size=4, device="cpu")
    pd.testing.assert_frame_equal(again, pd.read_parquet(tmp_path / "o/scores_rep_val.parquet"), check_exact=False, atol=1e-4)
    t = H.run_eval(spec, heads, ck, root, tmp_path / "o", "test", batch_size=4, n_boot=5)
    assert list(t["metrics"]["thresholds"].values()) == ck["thresholds"] and "gates" not in t
    assert json.loads((tmp_path / "o/result_test.json").read_text(encoding="utf-8"))["split"] == "test"


def test_load_rep_guards(root):
    with pytest.raises(LeakageError):
        H.load_rep(root, "celebdf")
    d = H.load_rep(root, "val")
    p = root / "ffpp/e0/labels_rep_val.parquet"
    lab = pd.read_parquet(p)
    got = d.merge(lab, on=H.KEY)
    assert all((got[f"{c}_x"] == got[f"{c}_y"]).all() for c in H.LAB)  # ghép theo khóa, không theo thứ tự
    lab.iloc[1:].to_parquet(p, index=False)
    with pytest.raises(ValueError, match="thiếu"):
        H.load_rep(root, "val")
    s = root / "ffpp/e0/_state/val"
    s.mkdir(parents=True)
    (s / "complete.json").write_text('{"limit": 3}', encoding="utf-8")
    with pytest.raises(ValueError, match="limit"):
        H.load_rep(root, "val")


def test_flip_moves_mask_with_image(root):
    df = H.load_rep(root, "train").iloc[:1]
    a, b = (H.RepData(df, 16, np.array([f]))[0] for f in (False, True))
    assert torch.equal(a["rep"].flip(-1), b["rep"]) and torch.equal(a["real"].flip(-1), b["real"])
    ma, mb = a["mask"].view(16, 16), b["mask"].view(16, 16)
    assert torch.equal(ma.flip(-1), mb) and not torch.equal(ma, mb) and ma.max() == 1


def test_fake_mask_unknown_patches_are_ignored(root):
    d = H.load_fake(root, "val")
    m = H.FakeData(d, 16)[0]["mask"].view(16, 16)
    assert m[12, 2] == 1 and m[2, 2] == 0 and (m[:, -1] == 0.25).all()


def test_paste_mask_fills_drops_noise_and_shrinks():
    m = np.zeros((120, 120), bool)
    m[30:80, 30:90] = True
    m[50:54, 55:59] = False  # lỗ
    m[5:8, 5:8] = True       # mảng nhiễu
    p = H.paste_mask(m, 1.0, 5, 5, 5.0)
    assert p[52, 57] and not p[:12, :12].any() and 0.7 < p.sum() / m.sum() < 1.0
    assert not H.paste_mask(np.zeros((50, 50), bool), 1.0, 5, 5, 5.0).any()


def test_paste_mask_matches_preprocessing():
    """Trùng `soft_mask` của preprocessing khi hợp vùng không cắt mask."""
    import sys
    from pathlib import Path
    pre = Path(__file__).resolve().parents[2] / "preprocessing"
    if not (pre / "rep_core.py").exists():
        pytest.skip("không có repo preprocessing cạnh detector")
    pytest.importorskip("yaml")
    sys.path.insert(0, str(pre))
    try:
        import common as C
        import rep_core as R
    except ImportError as e:
        pytest.skip(str(e))
    finally:
        sys.path.remove(str(pre))
    cfg = C.Config(data_root=Path("."), out_root=Path("."), splits_dir=Path("."))
    for seed in range(8):
        rng = np.random.default_rng(seed)
        m0 = np.zeros((150, 130), bool)
        m0[30:60, 20:110] = m0[90:110, 45:85] = True
        m0 &= rng.random(m0.shape) < 0.8
        s = float(rng.uniform(0.6, 2.0))
        M, p = R.soft_mask(m0, np.ones_like(m0), rng, cfg, s)
        got = H.paste_mask(m0, s, p["blur1_k"], p["blur2_k"], p["blur2_sigma"])
        assert (got != (M > 0.5 * p["r"])).mean() < 1e-3 and got.any()


def test_losses_ignore_unknown_and_follow_mask():
    y = torch.tensor([[1, 0, -1, 0]])
    w = torch.ones(1, 4)
    z = torch.tensor([[5.0, -5.0, 99.0, -5.0]])
    assert H.region_loss(z, y, w) < 0.01 and torch.equal(H.region_loss(z, y, w), H.region_loss(z * torch.tensor([1, 1, -1, 1]), y, w))
    mask = torch.tensor([[1.0, 1.0, 0.3, 0.0]])
    good, wrong_region, wrong_place = (torch.full((1, 4, 4), -8.0) for _ in range(3))
    good[0, 0, :2] = 8
    wrong_region[0, 1, :2] = 8    # vùng nhãn 0 sáng lên
    wrong_place[0, 0, 3] = 8
    amb = good.clone()
    amb[0, 0, 2] = 8              # patch ở giữa: không phạt
    L = [float(H.map_loss(m, mask, y)) for m in (good, wrong_region, wrong_place, amb)]
    assert L[0] < 0.01 and L[1] > 1 and L[2] > 1 and L[3] == pytest.approx(L[0], abs=1e-6)
    assert H.map_loss(good, None, torch.zeros_like(y)) > 0.5  # ảnh real: mọi bản đồ phải tắt
    hot = torch.full((1, 4, 4), 60.0, requires_grad=True)
    cold = torch.full((1, 4, 4), -60.0, requires_grad=True)
    for m in (hot, cold):
        H.map_loss(m, mask, y).backward()
        assert torch.isfinite(m.grad).all()


def test_cell_weights_remove_method_prior():
    d = pd.DataFrame({"method": ["NT"] * 100 + ["DF"] * 100})
    for g in H.REGIONS:
        d[f"lab_{g}"] = [1] * 10 + [0] * 90 + [1] * 80 + [0] * 20
    w = H.cell_weights(d)
    nt, df = H.METHODS.index("NT"), H.METHODS.index("DF")
    assert 10 * w[nt, 0, 1] == pytest.approx(90 * float(w[nt, 0, 0])) and 80 * w[df, 0, 1] == pytest.approx(20 * float(w[df, 0, 0]))
    assert w[H.METHODS.index("FS")].sum() == 0


@pytest.mark.parametrize("signal", [True, False])
def test_head_learns_planted_region(signal):
    """Vùng j chiếm 4 patch riêng; bị thay -> thêm hướng 'giả' tại đó. Không tín hiệu -> quanh 0.5."""
    torch.manual_seed(0)
    n, d = 1400, 24
    y = (torch.rand(n, 4) < 0.5).long()
    x = torch.randn(n, 16, d)
    mask = torch.zeros(n, 16)
    for j in range(4):
        x[:, j * 4:j * 4 + 4, j] += 3
        mask[:, j * 4:j * 4 + 4] = y[:, j:j + 1].float()
        if signal:
            x[:, j * 4:j * 4 + 4, 10] += 2.5 * y[:, j:j + 1]
    h = H.SpatialRegionEvidenceHead(d, 1, grid=4, width=32, dropout=0.0)
    opt = torch.optim.AdamW(h.parameters(), lr=3e-3)
    w = torch.ones(5, 4, 2)
    for _ in range(200):
        i = torch.randint(0, 1000, (128,))
        loss, _ = H.total_loss(h, [x[i]], y[i], mask[i], w, torch.zeros(128, dtype=torch.long))
        opt.zero_grad()
        loss.backward()
        opt.step()
    h.eval()
    z, maps = h([x[1000:]])
    a = np.mean(H.pooled_auc(y[1000:].numpy(), z.detach().numpy()))
    if not signal:
        assert 0.4 < a < 0.6
        return
    assert a > 0.9
    on = y[1000:, 0] == 1  # bản đồ của eyes sáng đúng 4 patch của eyes
    assert (maps[on, 0].argmax(-1) < 4).float().mean() > 0.95


def _scores(n=600, seed=0, good=True):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, (n, 4))
    y[rng.random((n, 4)) < 0.1] = -1
    d = pd.DataFrame({"tid": [f"{i // 10:03d}" for i in range(n)], "frame_idx": range(n),
                      "method": [H.METHODS[i % 5] for i in range(n)], "r": 1.0,
                      "regions": ["+".join(g for g, v in zip(H.REGIONS, r) if v == 1) for r in y]})
    for j, g in enumerate(H.REGIONS):
        d[f"lab_{g}"] = d[f"vis_{g}"] = y[:, j]
        d[f"z_{g}"] = rng.normal(size=n) + (3 * (y[:, j] == 1) if good else 0)
        d[f"real_{g}"], d[f"ctrl_{g}"] = rng.normal(size=n) - 3, rng.normal(size=n)
    d["patch_auc"], d["patch_auc_ctrl"] = 0.9 + rng.normal(0, .01, n), 0.8
    return d


def test_evaluate_and_gate():
    d = _scores()
    m = H.evaluate(d, d, n_boot=30)
    assert all(H.gate(m).values()) and m["part_auc"] > 0.95 and 0.4 < m["control_part_auc"] < 0.6
    assert m["f1"] > m["f1_all4"] and m["real_flagged"] < 0.05
    bad = _scores(good=False)
    bad["patch_auc"] = bad.patch_auc_ctrl  # chỉ biết vị trí: không được qua dù patch-AUC 0.8
    g = list(H.gate(H.evaluate(bad, bad, n_boot=30)).values())
    assert not g[0] and not g[1] and not g[4]
    fixed = H.evaluate(d, d, thresholds=np.full(4, 99.0), n_boot=5)
    assert fixed["f1"] == 0 and fixed["thresholds"]["eyes"] == 99.0
    assert not any(list(H.gate({**m, "part_auc": float("nan"), "patch_fake_diff_ci": [float("nan")] * 2}).values())[i] for i in (0, 4))


def test_small_cells_are_excluded_and_method_prior_does_not_count():
    d = _scores()
    nt = d.method == "NT"
    d.loc[nt, "lab_eyes"] = 0
    d.loc[d.index[nt][:H.MIN_CELL - 1], "lab_eyes"] = 1
    y, meth = d[H.LAB].to_numpy(), d.method.to_numpy()
    use = H.cells(y, meth)
    assert 0 not in use["NT"] and use["DF"] == [0, 1, 2, 3]
    y2 = np.where(np.isin(meth, ["DF", "FS"])[:, None], 1, 0) ^ (np.random.default_rng(0).random(y.shape) < 0.3)
    s = np.repeat(np.isin(meth, ["DF", "FS"])[:, None], 4, 1) + np.random.default_rng(1).normal(0, 1e-3, y.shape)
    assert np.mean(H.pooled_auc(y2, s)) > 0.65 and H.within_auc(y2, s, meth, H.cells(y2, meth))[0] == pytest.approx(0.5, abs=0.08)
