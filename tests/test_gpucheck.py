"""Test logic của ffd.gpucheck trên CPU (CLIP tí hon ngẫu nhiên, MINH HỌA). Phần B (e2e, vài phút) không chạy ở đây."""
import pytest

torch = pytest.importorskip("torch")

import ffd.gpucheck as G  # noqa: E402
from ffd.config import TrainConfig  # noqa: E402


@pytest.fixture
def tiny_gc(monkeypatch, tmp_path):
    from transformers import CLIPVisionConfig

    monkeypatch.setattr(G, "VISION_CONFIG", CLIPVisionConfig(hidden_size=32, intermediate_size=37, num_hidden_layers=6,
                                                              num_attention_heads=4, image_size=224, patch_size=14))
    return TrainConfig(data_root=tmp_path / "x", ckpt_root=tmp_path, model_name="local-tiny", lora_r=4, lora_alpha=8,
                       lora_dropout=0.0, lora_targets=("q_proj", "v_proj"), grad_checkpointing=False, batch_size=8,
                       peft="lora+ln", mask_loss=True, p_stress=0.5, tap_layers=(3, 6))


def test_gpucheck_real_part_passes_on_cpu(tiny_gc):
    p, failed = G.gpucheck(tiny_gc, steps=3, device="cpu", e2e=False)
    assert not failed and p.exists()
    assert (p.parent / "gpucheck.txt").exists()


def test_gpucheck_detects_regression(tiny_gc, monkeypatch):
    orig = G.mask_loss
    monkeypatch.setattr(G, "mask_loss", lambda l, g, w, lam: orig(l, g, w, lam) * 1.01)
    _, failed = G.gpucheck(tiny_gc, steps=3, device="cpu", e2e=False)
    assert failed


def test_run_tree_passes_absolute_paths(monkeypatch, tmp_path):
    """ckpt_root tương đối (như config thật): runner chạy với cwd=out, nên mọi đường dẫn truyền cho nó phải tuyệt đối,
    nếu không `import ffd` trong runner rơi về bản đã cài của cây hiện tại (lỗi gặp trên máy GPU 09/12/2026)."""
    import subprocess
    from pathlib import Path

    seen = {}

    def fake_run(args, cwd, **kw):
        seen["args"], seen["cwd"], seen["env"] = args, cwd, kw["env"]
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(G.subprocess, "run", fake_run)
    G._run_tree(Path("rel/tree"), Path("rel/out"), Path("rel/data"), "e2e")
    tree, out, data = (Path(a) for a in seen["args"][3:6])
    assert tree.is_absolute() and out.is_absolute() and data.is_absolute()
    assert tree == tmp_path / "rel" / "tree" and Path(seen["cwd"]) == out
    # pipe của runner phải UTF-8 (Windows, Python 3.14: cp1252 -> UnicodeEncodeError khi in tiếng Việt)
    assert seen["env"]["PYTHONIOENCODING"] == "utf-8" and seen["env"]["PYTHONUTF8"] == "1"


def test_info_rows_never_fail():
    """Dòng INFO (metric rời rạc của phần B) chỉ ghi số, không làm gpucheck FAIL."""
    r = G.Report()
    r.check("x", 0.0, 0.0, 1e-6)
    r.info("B metric", 0.003125, 0.0, "1 cặp đảo")
    assert not r.failed and "INFO" in r.table() and r.rows[-1]["pass"] is None
    r.check("y", 1.0, 0.0, 1e-6)
    assert r.failed
