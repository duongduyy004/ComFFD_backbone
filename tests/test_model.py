"""Test trunk CLIP+LoRA, head registry, Detector (model tí hon, không cần mạng).

Trạng thái: chưa chạy thử.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from ffd.backbone import LoraTrunk  # noqa: E402
from ffd.config import TrainConfig  # noqa: E402
from ffd.heads import HEADS, build_head, register_head  # noqa: E402
from ffd.model import Detector  # noqa: E402


def cfg(**kw):
    base = dict(data_root="x", lora_r=4, lora_alpha=8, head="binary", grad_checkpointing=False)
    base.update(kw)
    return TrainConfig(**base)


def snapshot_base(d):
    return {n: p.detach().clone() for n, p in d.named_parameters() if "lora_" not in n and not n.startswith("head.")}


def test_tap_layer_indices(tiny):
    m = LoraTrunk(**tiny, tap_layers=(8, 16, 24))
    x = torch.randn(2, 3, 224, 224)
    out = m(x)
    hs = m.base(pixel_values=m.norm(x), output_hidden_states=True).hidden_states
    assert torch.allclose(out["patch"][16], hs[16][:, 1:]) and out["patch"][8].shape[1] == 256
    assert out["cls"].shape == (2, 32) and set(out["patch"]) == {8, 16, 24}


def test_trunk_normalizes_input(tiny):
    """Transform trả RGB [0, 1]; trunk chuẩn hóa bằng image_mean/std của config trước khi vào backbone."""
    m = LoraTrunk(**tiny, tap_layers=(), image_mean=(0.5, 0.25, 0.1), image_std=(0.5, 0.5, 0.25)).eval()
    x = torch.rand(2, 3, 224, 224)
    want = m.base(pixel_values=(x - torch.tensor([0.5, 0.25, 0.1]).view(1, 3, 1, 1))
                  / torch.tensor([0.5, 0.5, 0.25]).view(1, 3, 1, 1)).pooler_output
    assert torch.allclose(m(x)["cls"], want, atol=1e-5)
    assert not any(k.startswith("norm.") for k in m.state_dict())  # mean/std không vào checkpoint


def test_backbone_switch_by_config_only(tiny):
    """Backbone khác họ (DINOv2 tí hon, MINH HỌA) chỉ bằng khóa config: model_class, lora_targets, image_mean/std."""
    from transformers import Dinov2Config

    vc = Dinov2Config(hidden_size=32, intermediate_size=37, num_hidden_layers=6, num_attention_heads=4,
                      image_size=224, patch_size=14)
    c = cfg(model_class="Dinov2Model", model_name="local-dino", lora_targets=("q_proj", "v_proj"),
            image_mean=(0.485, 0.456, 0.406), image_std=(0.229, 0.224, 0.225), tap_layers=(3, 6))
    d = Detector(c, vision_config=vc)
    out = d.trunk(torch.rand(2, 3, 224, 224))
    assert d.trunk.dim == 32 and d.trunk.num_layers == 6 and out["patch"][6].shape == (2, 256, 32)
    assert d(torch.rand(2, 3, 224, 224))["logit"].shape[0] == 2
    assert any("lora_" in n for n, p in d.named_parameters() if p.requires_grad)


def test_unknown_model_class(tiny):
    with pytest.raises(ValueError, match="model_class"):
        LoraTrunk(**tiny, tap_layers=(), model_class="NoSuchModel")


def test_no_tap_layers(tiny):
    out = LoraTrunk(**tiny, tap_layers=())(torch.randn(1, 3, 224, 224))
    assert out["patch"] == {} and out["cls"].shape == (1, 32)


def test_only_lora_and_head_trainable(tiny):
    d = Detector(cfg(head="binary"), vision_config=tiny["vision_config"])
    names = [n for n, p in d.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n or n.startswith("head.") for n in names)
    assert any("lora_" in n for n in names) and any(n.startswith("head.") for n in names)


def test_base_frozen_after_step(tiny):
    d = Detector(cfg(), vision_config=tiny["vision_config"])
    before = snapshot_base(d)
    opt = torch.optim.SGD([p for p in d.parameters() if p.requires_grad], lr=0.1)
    out = d(torch.randn(2, 3, 224, 224))
    loss, _ = d.head.loss(out, {"L0": torch.tensor([0.0, 1.0])})
    loss.backward()
    opt.step()
    after = snapshot_base(d)
    assert before.keys() == after.keys()
    assert all(torch.equal(before[k], after[k]) for k in before)
    # LoRA/head thật sự đã đổi
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in d.named_parameters() if p.requires_grad)


def test_trainable_state_roundtrip(tiny):
    torch.manual_seed(0)  # cùng trọng số base ngẫu nhiên (thật thì cùng pretrained)
    d1 = Detector(cfg(), vision_config=tiny["vision_config"])
    torch.manual_seed(0)
    d2 = Detector(cfg(), vision_config=tiny["vision_config"])
    with torch.no_grad():  # lora_B khởi tạo 0 -> làm cho d1 khác d2 rõ ràng
        for p in d1.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.1)
    sd = d1.trainable_state_dict()
    assert all("lora_" in k or k.startswith("head.") for k in sd)
    x = torch.randn(1, 3, 224, 224)
    assert not torch.allclose(d1(x)["logit"], d2(x)["logit"])
    d2.load_trainable(sd)
    assert torch.allclose(d1(x)["logit"], d2(x)["logit"])


def test_grad_checkpointing_runs(tiny):
    kw = dict(tiny, grad_checkpointing=True)
    m = LoraTrunk(**kw, tap_layers=(24,))
    m.train()
    out = m(torch.randn(1, 3, 224, 224))
    out["cls"].sum().backward()
    assert any(p.grad is not None for n, p in m.named_parameters() if "lora_" in n)


def test_head_registry_and_binary_loss():
    assert "binary" in HEADS
    h = build_head("binary", 32)
    out = h({"cls": torch.randn(3, 32), "patch": {}})
    assert out["logit"].shape == (3,)
    loss, logs = h.loss(out, {"L0": torch.tensor([0.0, 1.0, 1.0])})
    assert loss.ndim == 0 and isinstance(logs, dict)

    @register_head("dummy_t")
    class D(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()

    assert HEADS["dummy_t"] is D
    del HEADS["dummy_t"]
    with pytest.raises(KeyError):
        build_head("khong_co", 4)


@pytest.mark.gpu
def test_real_vit_l_loads():
    m = LoraTrunk("openai/clip-vit-base-patch16", 16, 16, 0.0, ("q_proj", "v_proj"), (4, 8, 12), False)
    out = m(torch.randn(1, 3, 224, 224))
    assert out["cls"].shape == (1, 768) and out["patch"][4].shape == (1, 196, 768)


def test_detector_checkpointing_follows_cfg(tiny):
    assert TrainConfig(data_root="x").grad_checkpointing is False  # mặc định tắt từ 16/11
    d = Detector(cfg(grad_checkpointing=True), vision_config=tiny["vision_config"])
    assert d.trunk.base.base_model.model.encoder.gradient_checkpointing is True
    d.train()
    d(torch.randn(1, 3, 224, 224))["logit"].sum().backward()
    grads = [p.grad for n, p in d.named_parameters() if "lora_" in n and p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)
    d2 = Detector(cfg(), vision_config=tiny["vision_config"])
    assert d2.trunk.base.base_model.model.encoder.gradient_checkpointing is False


def test_binary_head_fp32_under_autocast(tiny):
    """I7: dưới autocast bf16, head vẫn tính fp32 và logit trả về float32 (không lượng tử hóa bf16)."""
    head = build_head("binary", 32)
    cls = torch.randn(3, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.nn.Linear(32, 1)(cls).dtype == torch.bfloat16  # đối chứng: autocast CPU có hạ Linear xuống bf16
        out = head({"cls": cls.bfloat16()})
    assert out["logit"].dtype == torch.float32
    d = Detector(cfg(), vision_config=tiny["vision_config"])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert d(torch.randn(2, 3, 224, 224))["logit"].dtype == torch.float32


def test_from_pretrained_gets_revision_and_records_commit(tiny, monkeypatch):
    """I2 (không mạng): revision truyền vào from_pretrained và resolve_commit; commit lấy từ resolve_commit
    (transformers 5 không còn config._commit_hash)."""
    import ffd.backbone
    from transformers import CLIPVisionModel

    seen = {}

    def fake(name, **kw):
        seen.update(kw, name=name)
        return CLIPVisionModel(tiny["vision_config"])

    monkeypatch.setattr(CLIPVisionModel, "from_pretrained", staticmethod(fake))
    monkeypatch.setattr(ffd.backbone, "resolve_commit", lambda n, r: f"sha-of-{n}@{r}")
    d = Detector(cfg(model_revision="c0ffee"))
    assert seen == {"name": "openai/clip-vit-base-patch16", "revision": "c0ffee"}
    assert d.trunk.commit == "sha-of-openai/clip-vit-base-patch16@c0ffee"
    assert Detector(cfg(), vision_config=tiny["vision_config"]).trunk.commit == "local"


def test_resolve_commit_from_cache_path(tmp_path, monkeypatch):
    """transformers 5 bỏ config._commit_hash -> commit lấy từ đường dẫn snapshots/<commit>/; đường dẫn lạ -> lỗi."""
    import huggingface_hub
    from ffd.backbone import resolve_commit

    snap = tmp_path / "models--org--m" / "snapshots" / "c0ffee123"
    snap.mkdir(parents=True)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(snap / "config.json"))
    assert resolve_commit("org/m", "main") == "c0ffee123"
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(tmp_path / "x" / "config.json"))
    with pytest.raises(ValueError, match="commit"):
        resolve_commit("org/m")
    assert resolve_commit(str(tmp_path)).startswith("local:")


def test_detector_params_all_arms(tiny):
    """Mọi arm: tham số train = LoRA + head; đầu ra chỉ có logit."""
    for arm in ("raw", "raw_rep"):
        d = Detector(cfg(arm=arm), vision_config=tiny["vision_config"])
        names = [n for n, p in d.named_parameters() if p.requires_grad]
        assert names and all("lora_" in n or n.startswith("head.") for n in names)
        assert set(d(torch.randn(1, 3, 224, 224))) == {"logit"}


def test_ln_tuning_freezes_all_but_layernorm(tiny):
    d = Detector(cfg(peft="ln"), vision_config=tiny["vision_config"])
    names = [n for n, p in d.named_parameters() if p.requires_grad]
    assert names and all("norm" in n or n.startswith("head.") for n in names)  # pre_layrnorm, layer_norm1/2, post_layernorm
    n_ln = sum(1 for m in d.trunk.modules() if isinstance(m, torch.nn.LayerNorm))
    assert len([n for n in names if not n.startswith("head.")]) == 2 * n_ln
    before = {n: p.detach().clone() for n, p in d.named_parameters() if not p.requires_grad}
    opt = torch.optim.SGD([p for p in d.parameters() if p.requires_grad], lr=0.1)
    loss, _ = d.head.loss(d(torch.randn(2, 3, 224, 224)), {"L0": torch.tensor([0.0, 1.0])})
    loss.backward()
    opt.step()
    assert all(torch.equal(before[n], p) for n, p in d.named_parameters() if n in before)
    assert d.no_decay_names() == {n for n in names if not n.startswith("head.")}


def test_feat_norm_unit_cls(tiny):
    d = Detector(cfg(feat_norm=True), vision_config=tiny["vision_config"]).eval()
    seen = {}
    d.head.register_forward_pre_hook(lambda m, a: seen.update(cls=a[0]["cls"]))  # trả None: không sửa đầu vào
    out = d(torch.randn(3, 3, 224, 224))
    assert torch.allclose(seen["cls"].norm(dim=-1), torch.ones(3), atol=1e-5) and torch.isfinite(out["logit"]).all()


def test_trainable_roundtrip_ln(tiny):
    torch.manual_seed(0)
    d1 = Detector(cfg(peft="ln"), vision_config=tiny["vision_config"])
    torch.manual_seed(0)
    d2 = Detector(cfg(peft="ln"), vision_config=tiny["vision_config"])
    with torch.no_grad():
        for p in d1.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.1)
    x = torch.randn(1, 3, 224, 224)
    assert not torch.allclose(d1(x)["logit"], d2(x)["logit"])
    d2.load_trainable(d1.trainable_state_dict())
    assert torch.allclose(d1(x)["logit"], d2(x)["logit"])


def test_head_loss_weighted_matches_manual():
    import torch.nn.functional as F

    h = build_head("binary", 8)
    logit = torch.tensor([0.3, -1.2, 2.0, 0.1])
    y = torch.tensor([0.0, 0.9, 1.0, 0.85])  # nhãn mềm
    w = torch.tensor([1.0, 0.5, 0.0, 2.0])
    loss, logs = h.loss({"logit": logit}, {"L0": y, "W": w})
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    assert torch.allclose(loss, (w * bce).sum() / w.sum()) and isinstance(logs["bce"], float)


def test_head_loss_without_w_unchanged():
    import torch.nn.functional as F

    h = build_head("binary", 8)
    logit, y = torch.tensor([0.3, -1.2, 2.0]), torch.tensor([0.0, 1.0, 1.0])
    loss, _ = h.loss({"logit": logit}, {"L0": y})
    assert torch.equal(loss, F.binary_cross_entropy_with_logits(logit, y))
