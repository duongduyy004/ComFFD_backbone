"""Test hợp đồng dữ liệu (preprocessing v2: JPEG kích thước gốc), TrainList cố định, transform resize về 224.
Dữ liệu MINH HỌA (synth_ffpp)."""
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))

from ffd import io_utils  # noqa: E402
from ffd.data.ffpp import aug_frames, data_hashes, dropped_videos, frames  # noqa: E402
from ffd.data.trainset import TrainList  # noqa: E402
from ffd.data.transforms import eval_transform, to_size, train_transform  # noqa: E402
from ffd.guards import LeakageError, allow_read  # noqa: E402


def _copy(data_root, dst):
    shutil.copytree(data_root, dst)
    return dst


def test_frames_ffpp_and_celebdf(data_root):
    tr = frames(data_root, "ffpp", "train")
    assert set(tr.columns) >= {"path", "label", "method", "video_id", "frame_idx"} and tr.path.map(Path.exists).all()
    assert set(frames(data_root, "celebdf", None).method) == {"real", "fake"}


def test_frames_video_id_unique_per_method(data_root):
    tr = frames(data_root, "ffpp", "train")
    assert (tr.video_id.str.split("/").str[0] == tr.method).all()
    assert (tr.src_video_id == tr.video_id.str.split("/").str[1]).all()
    assert (tr.groupby("video_id").method.nunique() == 1).all()


def test_frames_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="manifest_raw"):
        frames(tmp_path, "ffpp", "train")


def test_dropped_videos(data_root):
    assert dropped_videos(data_root, "ffpp", "test") == 1
    assert dropped_videos(data_root, "ffpp", "val") == 0
    assert dropped_videos(data_root, "celebdf", None) == 1


def test_data_hashes(data_root, tmp_path):
    h = data_hashes(data_root)
    assert len(h["params_json_sha256"]) == 64 and all(len(v) == 64 for v in h["manifest_sha256"].values())
    root = _copy(data_root, tmp_path / "r")
    (root / "celebdf" / "manifest.parquet").unlink()
    assert data_hashes(root)["manifest_sha256"]["celebdf"] is None


def _want_rep_paths(data_root):
    """Rep phải giữ theo quy tắc lọc, tính độc lập với augfilter: r >= 0.75 và mask_frac_final >= median rep.
    synth_ffpp: 4 tid train x 4 frame, r = R_CYCLE[f], mask = 0.02 (f + 1) -> median 0.05 -> giữ f = 2, 3 (8 ảnh)."""
    a = aug_frames(data_root)
    return list(a.path[(a.r >= 0.75) & (a.mask_frac_final >= a.mask_frac_final.median())])


def test_trainlist_sizes(data_root):
    ds = TrainList(data_root, "raw_rep_filt", 0, 0.5, 95)
    raw = frames(data_root, "ffpp", "train")
    # rep (đã lọc) cộng thêm sau raw, không thay ảnh raw nào
    assert list(ds.items.path[:len(raw)]) == list(raw.path) and (ds.items.source[:len(raw)] == "raw").all()
    rep = ds.items[ds.items.source == "rep"]
    assert list(rep.path) == _want_rep_paths(data_root) and len(rep) == 8 and len(ds) == len(raw) + 8 == 104
    assert set(ds.items.source) == {"raw", "rep"} and (rep.label == 1).all()
    x = ds[0]
    assert x["image"].shape == (3, 224, 224) and x["source"] == "raw" and isinstance(x["jpeg"], bool)


def test_trainlist_deterministic_per_epoch(data_root):
    a = TrainList(data_root, "raw_rep_filt", 0, 0.5, 95)
    b = TrainList(data_root, "raw_rep_filt", 0, 0.5, 95)
    a.set_epoch(2)
    b.set_epoch(2)
    for i in (3, len(a) - 1):  # một ảnh raw, một ảnh rep
        assert (a[i]["image"] == b[i]["image"]).all() and a[i]["jpeg"] == b[i]["jpeg"]


def test_trainlist_rejects_non_train_aug(data_root, tmp_path):
    root = _copy(data_root, tmp_path / "r")
    p = root / "ffpp" / "manifest_aug.parquet"
    m = pd.read_parquet(p)
    m.loc[0, "tid"] = "004"  # tid của val; dòng 0 (r = 0.5) vốn bị lọc bỏ: guard phải chạy trước bước lọc
    m.to_parquet(p, index=False)
    with pytest.raises(LeakageError):
        TrainList(root, "raw_rep_filt", 0, 0.5, 95)


def test_synth_matches_v2_contract(data_root):
    """Dữ liệu tổng hợp đúng hợp đồng v2: ảnh .jpg không vuông, w/h trong manifest khớp file, mask cùng kích thước."""
    tr = frames(data_root, "ffpp", "train")
    assert (tr.path.map(lambda p: p.suffix) == ".jpg").all() and (tr.w != tr.h).any()
    for p, w, h in tr[["path", "w", "h"]].head(8).itertuples(index=False):
        assert io_utils.read_image(p).shape[:2] == (h, w)
    aug = aug_frames(data_root)
    for p, mp in aug[["path", "mask_path"]].head(8).itertuples(index=False):
        assert io_utils.read_image(p).shape[:2] == io_utils.read_image(mp).shape[:2]


def test_to_size_interp():
    rng = np.random.default_rng(0)
    same = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    assert to_size(same) is same  # dữ liệu v1 (224) đi qua nguyên vẹn
    big = rng.integers(0, 255, (300, 240, 3), dtype=np.uint8)
    assert np.array_equal(to_size(big), cv2.resize(big, (224, 224), interpolation=cv2.INTER_AREA))
    for hw in ((238, 178), (180, 136)):  # có chiều < 224 -> CUBIC
        im = rng.integers(0, 255, (*hw, 3), dtype=np.uint8)
        assert np.array_equal(to_size(im), cv2.resize(im, (224, 224), interpolation=cv2.INTER_CUBIC))


def test_transforms_resize_any_size():
    img = np.random.default_rng(2).integers(0, 255, (238, 178, 3), dtype=np.uint8)
    assert torch.equal(eval_transform(img), eval_transform(to_size(img)))
    x, _, _ = train_transform(img, np.random.default_rng(0), 0.5, 95)
    assert x.shape == (3, 224, 224)
    with pytest.raises(ValueError):
        eval_transform(np.zeros((224, 224), np.uint8))  # thiếu kênh màu


def test_train_transform_p_jpeg(monkeypatch):
    n = []
    real = io_utils.jpeg
    monkeypatch.setattr(io_utils, "jpeg", lambda im, q: (n.append(q), real(im, q))[1])
    img = np.zeros((224, 224, 3), np.uint8)
    for p, want in ((0.0, False), (1.0, True)):
        n.clear()
        x, j, _ = train_transform(img, np.random.default_rng(0), p, 95)
        assert j is want and x.shape == (3, 224, 224) and len(n) == int(want)
    assert n == [95]


def test_aug_label_kind_mismatch(data_root, tmp_path):
    root = _copy(data_root, tmp_path / "r")
    p = root / "ffpp" / "manifest_aug.parquet"
    m = pd.read_parquet(p)
    m.loc[m.kind == "rep", "label"] = 0
    m.to_parquet(p, index=False)
    with pytest.raises(ValueError):
        aug_frames(root)


def test_guard_train_allows_aug_not_test():
    for w in ("ffpp_train", "ffpp_val", "ffpp_aug"):
        allow_read("train", w)
    for w in ("ffpp_test", "celebdf"):
        with pytest.raises(LeakageError):
            allow_read("train", w)


# ---- arm raw_rep_filt (arm duy nhất từ 09/12/2026) ----
def test_arm_items_and_stats(data_root):
    t = TrainList(data_root, "raw_rep_filt", 0, 0.5, 95)
    assert list(t.items.columns) == ["path", "label", "source", "video_id"]
    # 16 rep trong manifest_aug (seam cũ bị bỏ), median mask 0.05, giữ 8 (xem _want_rep_paths)
    assert t.aug_stats == {"n_rep": 8, "tau_m": pytest.approx(0.05), "n_rep_before": 16, "n_rep_kept": 8}
    assert t.aug_stats["n_rep"] == int((t.items.source == "rep").sum())
    assert set(t[0]) == set(t[len(t) - 1]) == {"image", "label", "source", "jpeg", "target", "weight"}


def test_raw_and_raw_rep_items(data_root):
    """Đối chứng: raw = chỉ ảnh raw train (không aug_stats); raw_rep = raw + MỌI rep (không lọc: 16 > 8 của filt)."""
    raw = TrainList(data_root, "raw", 0, 0.5, 95)
    assert set(raw.items.source) == {"raw"} and len(raw) == len(frames(data_root, "ffpp", "train")) == 96
    assert raw.aug_stats == {}
    rep = TrainList(data_root, "raw_rep", 0, 0.5, 95)
    assert rep.aug_stats == {"n_rep": 16} and int((rep.items.source == "rep").sum()) == 16 and len(rep) == 112
    filt = TrainList(data_root, "raw_rep_filt", 0, 0.5, 95)
    assert set(filt.items.path[filt.items.source == "rep"]) < set(rep.items.path[rep.items.source == "rep"])
    with pytest.raises(ValueError, match="manifest_aug_blend"):
        TrainList(data_root, "raw_rep", 0, 0.5, 95, aug_manifest="manifest_aug_blend")


def test_legacy_seam_rows_never_used(data_root, tmp_path):
    """Manifest v2 cũ còn dòng seam (nhãn 0): aug_frames bỏ chúng; tập rep giống hệt manifest mới chỉ có rep."""
    from synth_ffpp import make_data_root

    man = pd.read_parquet(data_root / "ffpp" / "manifest_aug.parquet")
    assert (man.kind == "seam").any()  # dữ liệu tổng hợp mô phỏng manifest cũ
    a = aug_frames(data_root)
    assert set(a.kind) == {"rep"} and (a.label == 1).all() and len(a) == int((man.kind == "rep").sum())
    new = make_data_root(tmp_path / "new", legacy_seam=False)
    b = aug_frames(new)
    assert [p.relative_to(new) for p in b.path] == [p.relative_to(data_root) for p in a.path]


def test_aug_frames_rejects_bad_rows(data_root, tmp_path):
    root = _copy(data_root, tmp_path / "r")
    p = root / "ffpp" / "manifest_aug.parquet"
    m = pd.read_parquet(p)
    i = m.index[m.kind == "rep"][0]
    m.loc[i, "label"] = 0
    m.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="label"):
        aug_frames(root)
    m.loc[i, ["kind", "label"]] = ["other", 1]
    m.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="kind"):
        aug_frames(root)


def test_trainlist_rejects_old_arms(data_root):
    for old in ("raw_aug", "raw_aug_filt", "raw_aug_filt_loc"):
        with pytest.raises(ValueError, match="raw_rep_filt"):
            TrainList(data_root, old, 0, 0.5, 95)


def test_train_transform_rng_unchanged():
    img = np.random.default_rng(1).integers(0, 255, (224, 224, 3), dtype=np.uint8)
    for seed in range(6):
        ref = np.random.default_rng(seed)
        did = bool(ref.random() < 0.5)
        want = io_utils.jpeg(img, 95) if did else img
        flip = ref.random() < 0.5
        want = eval_transform(want[:, ::-1] if flip else want)
        x, j, f = train_transform(img, np.random.default_rng(seed), 0.5, 95)
        assert j is did and f is bool(flip) and torch.equal(x, want)


def test_filter_aug_rule():
    from ffd.data.augfilter import FILTER_MIN_R, arm_constants, filter_aug
    aug = pd.DataFrame({"r": [0.5, 0.75, 1.0, 1.0, 0.9], "mask_frac_final": [0.5, 0.1, 0.2, 0.3, 0.4]})
    kept, st = filter_aug(aug)  # median mask = 0.3 -> giữ r >= 0.75 và mask >= 0.3: dòng 3 và 4
    assert st["tau_m"] == pytest.approx(0.3) and list(kept.mask_frac_final) == [0.3, 0.4]
    assert (st["n_rep_before"], st["n_rep_kept"]) == (5, 2) and FILTER_MIN_R == 0.75
    assert arm_constants("raw_rep_filt") == {"filter_min_r": 0.75, "filter_mask": "median_rep"}
    assert arm_constants("raw") == arm_constants("raw_rep") == {}  # arm không lọc
    with pytest.raises(ValueError):
        arm_constants("raw_aug")  # arm đã gỡ
    with pytest.raises(ValueError):
        filter_aug(aug.iloc[0:0])
    with pytest.raises(ValueError):
        filter_aug(aug.assign(r=0.1))


def test_trainlist_raw_rep_filt(data_root):
    """Lọc chỉ bớt rep: raw giữ nguyên, n_rep_before = mọi rep của manifest_aug (so với dữ liệu, không qua arm khác)."""
    filt = TrainList(data_root, "raw_rep_filt", 0, 0.5, 95)
    n_raw = len(frames(data_root, "ffpp", "train"))
    assert int((filt.items.source == "raw").sum()) == n_raw  # raw giữ nguyên
    n_all = len(aug_frames(data_root))
    assert 0 < filt.aug_stats["n_rep"] < n_all and set(filt.items.source) == {"raw", "rep"}
    assert filt.aug_stats["n_rep_before"] == n_all


# ---- Arm 1: StrongAug, nhãn mềm rep (06/12/2026) ----
def _noisy(seed=0, hw=(224, 224)):
    return np.random.default_rng(seed).integers(0, 256, size=(*hw, 3), dtype=np.uint8)


def test_strong_aug_deterministic_and_shape():
    from ffd.data.transforms import strong_aug

    img = _noisy()
    a = strong_aug(img, np.random.default_rng(3), p=1.0)
    b = strong_aug(img, np.random.default_rng(3), p=1.0)
    assert a.shape == img.shape and a.dtype == np.uint8 and np.array_equal(a, b)
    assert not np.array_equal(a, img)
    assert np.array_equal(strong_aug(img, np.random.default_rng(3), p=0.0), img)
    outs = {strong_aug(img, np.random.default_rng(s), p=0.5).tobytes() for s in range(8)}
    assert len(outs) > 1  # tham số đổi theo rng


def test_strong_aug_off_keeps_old_images_bitexact(data_root):
    """strong_aug=False (mặc định): ảnh y như trước thay đổi (to_size, JPEG p_jpeg, lật) với đúng chuỗi rng cũ."""
    ds = TrainList(data_root, "raw_rep_filt", 0, 0.5, 95)
    assert ds.items.source[len(ds) - 1] == "rep"
    for i in (0, 5, 40, len(ds) - 1):
        rng = np.random.default_rng(io_utils.item_seed("0", "0", str(i)))
        img = to_size(io_utils.read_image(ds._paths[i]))
        if rng.random() < 0.5:
            img = io_utils.jpeg(img, 95)
        if rng.random() < 0.5:
            img = img[:, ::-1]
        want = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).permute(2, 0, 1).float() / 255.0
        assert torch.equal(ds[i]["image"], want), i


def test_strong_aug_skips_legacy_jpeg_and_changes_images(data_root):
    a = TrainList(data_root, "raw_rep_filt", 0, 1.0, 95)
    b = TrainList(data_root, "raw_rep_filt", 0, 1.0, 95, strong_aug=True)
    assert a[0]["jpeg"] is True and b[0]["jpeg"] is False  # p_jpeg cũ bỏ qua khi StrongAug đã gồm JPEG
    assert any(not torch.equal(a[i]["image"], b[i]["image"]) for i in range(8))


def test_trainlist_targets(data_root):
    ds = TrainList(data_root, "raw_rep_filt", 0, 0.5, 95, rep_label=0.9)
    it = ds.items
    for i in (int(it.index[it.source == "rep"][0]), int(it.index[(it.source == "raw") & (it.label == 1)][0]),
              int(it.index[it.label == 0][0])):
        r = ds[i]
        want = 0.9 if it.source[i] == "rep" else float(it.label[i])
        assert r["target"] == want and r["weight"] == 1.0 and r["label"] == float(it.label[i])


# ---- Arm 2: manifest rep_blend (06/12/2026) ----
BLEND = "manifest_aug_blend"


@pytest.fixture(scope="module")
def blend_root(tmp_path_factory):
    from synth_ffpp import make_data_root

    return make_data_root(tmp_path_factory.mktemp("blend_root"), blend=True)


def test_trainlist_blend_targets_and_weights(blend_root):
    ds = TrainList(blend_root, "raw_rep_filt", 0, 0.5, 95, rep_label=0.7, aug_manifest=BLEND)
    man = pd.read_parquet(blend_root / "ffpp" / f"{BLEND}.parquet")
    rep = ds.items[ds.items.source == "rep"]
    assert len(rep) == len(man) == 7 and ds.weighted
    got = {(round(ds[int(i)]["target"], 2), ds[int(i)]["weight"]) for i in rep.index}
    assert got == {(0.85, 0.5), (0.9, 1.0)}  # lấy từ manifest, rep_label=0.7 bị ghi đè
    raw = ds.items[ds.items.source == "raw"].index[0]
    assert ds[int(raw)]["weight"] == 1.0 and ds[int(raw)]["target"] == float(ds.items.label[raw])
    assert ds.aug_stats == {"n_rep": 7, "n_rep_before_filter": 16, "tau_m": pytest.approx(0.05),
                            "n_rep_before_blend_drop": 8}
    assert ds.n_arm0 == len(ds) + 1  # N của Arm 0 = raw + rep đã lọc, TRƯỚC khi blend bỏ dòng diện tích nhỏ
    assert TrainList(blend_root, "raw_rep_filt", 0, 0.5, 95).n_arm0 == len(TrainList(blend_root, "raw_rep_filt",
                                                                                     0, 0.5, 95))


def test_blend_manifest_missing_raises_clear_error(data_root):
    with pytest.raises(FileNotFoundError, match="build_rep_blend"):
        TrainList(data_root, "raw_rep_filt", 0, 0.5, 95, aug_manifest=BLEND)
    with pytest.raises(FileNotFoundError, match="build_rep_blend"):
        aug_frames(data_root, BLEND)


def test_aug_frames_rejects_unknown_manifest(blend_root):
    with pytest.raises(ValueError):
        aug_frames(blend_root, "manifest_x")


def test_blend_manifest_tid_leak_rejected(blend_root, tmp_path):
    root = _copy(blend_root, tmp_path / "r")
    p = root / "ffpp" / f"{BLEND}.parquet"
    m = pd.read_parquet(p)
    m.loc[0, "tid"] = "999"
    m.to_parquet(p, index=False)
    with pytest.raises(LeakageError):
        TrainList(root, "raw_rep_filt", 0, 0.5, 95, aug_manifest=BLEND)


# ---- Arm 3: mask patch cho TrainList (06/12/2026) ----
def _bright_side(img):
    """-1 nếu vùng sáng (hộp 'fake' của synth_ffpp, lệch trái) nằm nửa trái ảnh, +1 nếu nửa phải."""
    col = img.mean(dim=(0, 1))  # 224 cột
    d = (col - col.median()).abs()
    return -1 if d[:112].sum() > d[112:].sum() else 1


def test_dataset_mask_flip_consistent(data_root):
    ds = TrainList(data_root, "raw_rep_filt", 0, 0.0, 95, with_mask=True)
    rep = [int(i) for i in ds.items.index[ds.items.source == "rep"]]
    sides = set()
    for e in range(1, 7):
        for i in rep[:4]:
            r = ds[(e, i)]
            m = r["mask"]
            assert m.shape == (16, 16) and m.dtype == torch.float32 and m.max() > 0
            cols = m.sum(dim=0)
            mask_side = -1 if cols[:8].sum() > cols[8:].sum() else 1
            assert mask_side == _bright_side(r["image"])  # ảnh lật thì mask lật theo
            sides.add(mask_side)
    assert sides == {-1, 1}  # cả hai hướng lật đều được thử


def test_dataset_mask_weights(data_root):
    ds = TrainList(data_root, "raw_rep_filt", 0, 0.5, 95, with_mask=True)
    it = ds.items
    real = ds[int(it.index[it.label == 0][0])]
    fake = ds[int(it.index[(it.source == "raw") & (it.label == 1)][0])]
    rep = ds[int(it.index[it.source == "rep"][0])]
    assert real["mask_w"] == 1.0 and real["mask"].abs().sum() == 0
    assert fake["mask_w"] == 0.0 and fake["mask"].abs().sum() == 0  # FF++ fake không có mask: không tính loss mask
    assert rep["mask_w"] == 1.0 and rep["mask"].sum() > 0 and 0 <= float(rep["mask"].min()) <= float(rep["mask"].max()) <= 1
    assert "mask" not in TrainList(data_root, "raw_rep_filt", 0, 0.5, 95)[0]  # mặc định không đọc mask


# ---- sau review cuối: ràng buộc manifest blend với nguồn ----
def _blend_copy(blend_root, tmp_path):
    return _copy(blend_root, tmp_path / "bc")


def test_blend_manifest_must_match_current_manifest_aug(blend_root, tmp_path):
    root = _blend_copy(blend_root, tmp_path)
    p = root / "ffpp" / "manifest_aug.parquet"
    m = pd.read_parquet(p)
    m.loc[m.index[0], "r"] = 0.123  # manifest_aug dựng lại sau khi build blend
    m.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="manifest_aug.*build_rep_blend"):
        TrainList(root, "raw_rep_filt", 0, 0.5, 95, aug_manifest=BLEND)


def test_blend_manifest_row_count_must_match_report(blend_root, tmp_path):
    root = _blend_copy(blend_root, tmp_path)
    p = root / "ffpp" / "manifest_aug_blend.parquet"
    pd.read_parquet(p).iloc[:-1].to_parquet(p, index=False)  # builder chết giữa chừng / file bị sửa
    with pytest.raises(ValueError, match="n_rep_after_blend_drop"):
        TrainList(root, "raw_rep_filt", 0, 0.5, 95, aug_manifest=BLEND)


def test_blend_report_missing_gives_clear_error(blend_root, tmp_path):
    root = _blend_copy(blend_root, tmp_path)
    (root / "ffpp" / "rep_blend_report.json").unlink()
    with pytest.raises(FileNotFoundError, match="build_rep_blend"):
        TrainList(root, "raw_rep_filt", 0, 0.5, 95, aug_manifest=BLEND)
