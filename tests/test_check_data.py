"""Test ffd.check_data trên data_root TỔNG HỢP (MINH HỌA): giá trị chuẩn được thay bằng giá trị của data_root đó."""
import shutil

import pandas as pd
import pytest

from ffd import check_data as C
from ffd.data import ffpp
from ffd.data.augfilter import filter_aug


@pytest.fixture
def root(data_root, tmp_path, monkeypatch):
    r = tmp_path / "d"
    for sub in ("ffpp", "celebdf"):
        (r / sub).mkdir(parents=True)
        for p in (data_root / sub).glob("*.*"):
            if p.is_file():
                shutil.copy2(p, r / sub / p.name)
    h = ffpp.data_hashes(r)
    monkeypatch.setattr(C, "HASHES", {"params.json": h["params_json_sha256"], **{
        f: h["manifest_sha256"][k] for f, k in (("manifest_raw.parquet", "raw"), ("manifest_aug.parquet", "aug"),
                                                ("celebdf", "celebdf"))}})
    monkeypatch.setattr(C, "FRAMES", {n: C.frame_digest(ffpp.frames(r, d, s)) for n, d, s in C.SETS})
    aug = ffpp.aug_frames(r)
    st = filter_aug(aug)[1]
    monkeypatch.setattr(C, "REP", (st["n_rep_before"], st["n_rep_kept"], st["tau_m"]))
    return r


def test_match_is_empty(root):
    assert C.check_data(root) == []
    assert C.check_data(root, content=True) == []


@pytest.mark.parametrize("rel,name", [("ffpp/params.json", "params.json"), ("ffpp/manifest_raw.parquet", "manifest_raw"),
                                      ("ffpp/manifest_aug.parquet", "manifest_aug"), ("celebdf/manifest.parquet", "celebdf")])
def test_one_changed_or_missing_file_gives_one_error(root, rel, name):
    p = root / rel
    p.write_bytes(p.read_bytes() + b"x")
    errs = C.check_data(root)
    assert len(errs) == 1 and name in errs[0]
    p.unlink()
    errs = C.check_data(root)
    assert len(errs) == 1 and name in errs[0] and "thiếu" in errs[0]


def test_content_ignores_bytes_but_catches_changes(root):
    p = root / "ffpp/manifest_raw.parquet"
    d = pd.read_parquet(p)
    d.sample(frac=1, random_state=0).to_parquet(p, compression="gzip")  # cùng nội dung, khác byte
    assert len(C.check_data(root)) == 1 and C.check_data(root, content=True) == []
    d[d.index != d.index[d.split == "val"][0]].to_parquet(p)
    errs = C.check_data(root, content=True)
    assert len(errs) == 1 and "val" in errs[0]
    a = root / "ffpp/manifest_aug.parquet"
    m = pd.read_parquet(a)
    m[m.index != m.index[m.kind == "rep"][0]].to_parquet(a)
    assert any("rep" in e for e in C.check_data(root, content=True))


def test_content_missing_file_is_error_not_crash(root):
    (root / "ffpp/manifest_aug.parquet").unlink()
    (root / "celebdf/manifest.parquet").unlink()
    assert len(C.check_data(root, content=True)) == 2


def test_celebdf_name_and_exit_code(root, capsys):
    (root / "celebdf").rename(root / "celebdf_full")
    assert C.main(["--data-root", str(root)]) == 1
    assert C.main(["--data-root", str(root), "--celebdf-name", "celebdf_full"]) == 0
    assert "ĐẠT" in capsys.readouterr().out
