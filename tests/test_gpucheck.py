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
