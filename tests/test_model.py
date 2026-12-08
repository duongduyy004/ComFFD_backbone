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


# ---- Arm 3: đầu mask patch (06/12/2026) ----
def test_trunk_returns_patch_last_shape(tiny):
    out = LoraTrunk(**tiny, tap_layers=())(torch.randn(2, 3, 224, 224))
    assert out["patch_last"].shape == (2, 256, 32) and out["cls"].shape == (2, 32)  # 16x16 patch, không có CLS


def test_mask_head_shape():
    from ffd.heads.mask import MaskHead

    h = MaskHead(32, hidden=8)
    assert h(torch.randn(3, 256, 32)).shape == (3, 16, 16)
    with pytest.raises(ValueError):
        h(torch.randn(3, 255, 32))  # không vuông


def _ml(logit, gt, w, lam=0.3):
    from ffd.heads.mask import mask_loss

    return mask_loss(logit, gt, torch.as_tensor(w, dtype=torch.float32), lam)


def test_mask_loss_ignores_zero_weight_and_handles_all_zero():
    logit = torch.randn(3, 4, 4, requires_grad=True)
    gt = torch.rand(3, 4, 4)
    a = _ml(logit, gt, [1.0, 0.0, 1.0])
    gt2 = gt.clone()
    gt2[1] = 1 - gt2[1]
    logit2 = logit.detach().clone()
    logit2[1] = 50.0  # mẫu w=0: đổi logit/gt không đổi loss
    assert torch.allclose(a, _ml(logit2, gt2, [1.0, 0.0, 1.0]))
    z = _ml(logit, gt, [0.0, 0.0, 0.0])
    assert float(z.detach()) == 0.0
    z.backward()  # vẫn có đồ thị (không lỗi), grad = 0
    assert torch.count_nonzero(logit.grad) == 0


def test_dice_is_batch_level_real_images_contribute_bce_only():
    import torch.nn.functional as F

    logit = torch.randn(3, 4, 4)
    gt = torch.zeros(3, 4, 4)
    gt[2, 1:3, 1:3] = 1.0  # ảnh 0, 1 real (gt = 0), ảnh 2 có mask
    w = [1.0, 1.0, 1.0]
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * gt).sum() + 1.0) / (p.sum() + gt.sum() + 1.0)
    want = 0.3 * (F.binary_cross_entropy_with_logits(logit, gt) + dice)
    assert torch.allclose(_ml(logit, gt, w), want, atol=1e-6)
    only_real = _ml(logit[:2], gt[:2], [1.0, 1.0])  # batch toàn real: Dice suy biến nhưng hữu hạn, không NaN
    assert torch.isfinite(only_real)
    # đạo hàm Dice theo p của ảnh real không chứa số hạng p*g (g = 0): chỉ qua mẫu số
    assert float(_ml(torch.full((2, 4, 4), -20.0), torch.zeros(2, 4, 4), [1, 1])) < 0.01


def test_mask_head_not_in_eval_forward(tiny):
    d = Detector(cfg(mask_loss=True), vision_config=tiny["vision_config"])
    x = torch.randn(2, 3, 224, 224)
    d.train()
    assert d(x)["mask_logit"].shape == (2, 16, 16)
    d.eval()
    assert "mask_logit" not in d(x)
    off = Detector(cfg(), vision_config=tiny["vision_config"]).train()
    assert "mask_logit" not in off(x) and not hasattr(off, "mask_head")
    names = [n for n, p in d.named_parameters() if p.requires_grad]
    assert any(n.startswith("mask_head.") for n in names)
    assert all("lora_" in n or n.startswith(("head.", "mask_head.")) for n in names)


# ---- Arm 4a: LoRA + LayerNorm (06/12/2026) ----
def test_lora_ln_trainables_are_lora_plus_ln_plus_head(tiny):
    d = Detector(cfg(peft="lora+ln"), vision_config=tiny["vision_config"])
    ln = {f"trunk.{n}" for n in d.trunk.ln_param_names()}
    names = {n for n, p in d.named_parameters() if p.requires_grad}
    all_ln = {f"trunk.{mn}.{pn}" for mn, m in d.trunk.named_modules() if isinstance(m, torch.nn.LayerNorm)
              for pn, _ in m.named_parameters()}
    assert ln == all_ln and len(ln) > 0  # mọi LayerNorm (tên còn đúng sau khi peft bọc)
    assert names == {n for n in names if "lora_" in n or n in ln or n.startswith("head.")}
    assert any("lora_" in n for n in names) and ln <= names and any(n.startswith("head.") for n in names)
    assert not Detector(cfg(peft="lora"), vision_config=tiny["vision_config"]).trunk.ln_param_names()


# ---- Arm 4b: Selective Patch Stress (06/12/2026) ----
def _trunk(tiny, peft="lora"):
    t = LoraTrunk(**tiny, tap_layers=(), peft=peft)
    return t.eval()


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_stress_off_equals_normal_forward(tiny):
    for peft in ("lora", "lora+ln"):
        t = _trunk(tiny, peft)
        x = torch.randn(3, 3, 224, 224)
        with torch.no_grad():
            a, b = t(x), t.forward_stress(x, torch.zeros(3, dtype=torch.bool), 0.35, _gen())
        assert set(b) == {"cls", "patch", "patch_last"} == set(a)
        for k in ("cls", "patch_last"):
            assert torch.allclose(a[k], b[k], atol=1e-5), (peft, k)


def test_stress_changes_only_selected_rows(tiny):
    t = _trunk(tiny)
    x = torch.randn(4, 3, 224, 224)
    sm = torch.tensor([True, False, True, False])
    with torch.no_grad():
        a, b = t(x), t.forward_stress(x, sm, 0.35, _gen())
    for i in range(4):
        same = torch.allclose(a["cls"][i], b["cls"][i], atol=1e-5) and torch.allclose(a["patch_last"][i], b["patch_last"][i], atol=1e-5)
        assert same == (not sm[i]), i


def test_stress_replaces_exactly_ceil_kN_top_patches(tiny):
    import math

    import torch.nn.functional as F

    t = _trunk(tiny)
    layer, _ = t._last_layer_and_post()
    seen = []
    layer.register_forward_pre_hook(lambda m, args: seen.append(args[0].detach().clone()))
    x = torch.randn(3, 3, 224, 224)
    sm = torch.tensor([True, False, True])
    with torch.no_grad():
        t(x)
        t.forward_stress(x, sm, 0.35, _gen())
    assert len(seen) == 2  # forward (1 lượt) + forward_stress (chỉ 1 lượt, không chạy trùng lớp cuối)
    h0, hs = seen[0], seen[1]
    n = h0.shape[1] - 1
    m = math.ceil(0.35 * n)
    assert (hs[:, 0] == h0[:, 0]).all() and torch.equal(hs[1], h0[1])  # CLS và hàng không stress giữ nguyên
    for i in (0, 2):
        cos = F.cosine_similarity(h0[i, 1:], h0[i, :1], dim=-1)
        want = set(cos.topk(m).indices.tolist())
        changed = set((hs[i, 1:] != h0[i, 1:]).any(dim=-1).nonzero().flatten().tolist())
        assert changed == want and len(changed) == m


def test_stress_never_applied_in_eval(tiny, monkeypatch):
    d = Detector(cfg(), vision_config=tiny["vision_config"]).eval()
    monkeypatch.setattr(d.trunk, "forward_stress", lambda *a, **k: (_ for _ in ()).throw(AssertionError("stress ở eval")))
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        a, b = d(x), d(x, torch.ones(2, dtype=torch.bool))
    assert torch.equal(a["logit"], b["logit"])


def test_stress_returns_patch_last_and_mask_loss_runs(tiny):
    from ffd.heads.mask import mask_loss

    d = Detector(cfg(peft="lora+ln", mask_loss=True, p_stress=0.5), vision_config=tiny["vision_config"]).train()
    x = torch.randn(4, 3, 224, 224)
    sm = torch.tensor([True, False, True, False])
    out = d(x, sm)
    assert out["logit"].shape == (4,) and out["mask_logit"].shape == (4, 16, 16)
    loss, _ = d.head.loss(out, {"L0": torch.tensor([1.0, 0.0, 1.0, 1.0])})
    loss = loss + mask_loss(out["mask_logit"], torch.rand(4, 16, 16), (~sm).float(), 0.3)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in d.named_parameters() if "lora_" in n)
    assert all(p.grad is not None for n, p in d.named_parameters() if n.startswith("mask_head."))


def test_stress_generator_device_matches_input(tiny):
    d = Detector(cfg(), vision_config=tiny["vision_config"])
    x = torch.randn(1, 3, 224, 224)
    g = d._stress_generator(x.device)
    assert g.device == x.device and d._stress_generator(x.device) is g  # build từ x.device, dùng lại


def test_cast_frozen_bf16_preserves_trainables_and_matches_autocast(tiny):
    from ffd.backbone import cast_frozen_bf16

    torch.manual_seed(0)
    d_ref = Detector(cfg(peft="lora+ln", mask_loss=True), vision_config=tiny["vision_config"]).train()
    torch.manual_seed(0)
    d_fast = Detector(cfg(peft="lora+ln", mask_loss=True), vision_config=tiny["vision_config"]).train()
    n_cast = cast_frozen_bf16(d_fast)
    assert n_cast > 0
    for n, p in d_fast.named_parameters():
        if p.requires_grad:
            assert p.dtype == torch.float32, n  # mọi tham số train (LoRA, LN, head, mask_head) giữ nguyên fp32
    for m in d_fast.modules():
        if isinstance(m, torch.nn.LayerNorm):
            assert all(p.dtype == torch.float32 for p in m.parameters())
    x = torch.rand(2, 3, 224, 224)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_ref = d_ref(x)
        out_fast = d_fast(x)
    assert torch.allclose(out_ref["logit"], out_fast["logit"], atol=1e-4)
    assert torch.allclose(out_ref["mask_logit"], out_fast["mask_logit"], atol=1e-4)
    out_ref["logit"].sum().backward()
    out_fast["logit"].sum().backward()
    for (n, pr), (_, pf) in zip(d_ref.named_parameters(), d_fast.named_parameters()):
        if pr.requires_grad and pr.grad is not None:
            assert torch.allclose(pr.grad, pf.grad, atol=1e-3), n


def test_stress_with_grad_checkpointing_runs_last_layer_once(tiny):
    d = Detector(cfg(peft="lora+ln", grad_checkpointing=True, p_stress=0.5), vision_config=tiny["vision_config"]).train()
    layer, _ = d.trunk._last_layer_and_post()
    calls = []
    layer.register_forward_pre_hook(lambda m, a: calls.append(1))
    x = torch.randn(3, 3, 224, 224)
    sm = torch.tensor([True, False, True])
    d.seed_stress(5)
    out = d(x, sm)
    assert len(calls) == 1  # forward chỉ chạy lớp cuối đúng 1 lần
    out["logit"].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in d.named_parameters() if "lora_" in n)


def test_binary_compute_loss_matches_loss():
    h = build_head("binary", 8)
    pred = {"logit": torch.tensor([0.3, -1.2, 2.0])}
    for tg in ({"L0": torch.tensor([0.0, 1.0, 1.0])},
               {"L0": torch.tensor([0.0, 0.9, 1.0]), "W": torch.tensor([1.0, 0.5, 2.0])}):
        assert torch.equal(h.compute_loss(pred, tg), h.loss(pred, tg)[0])
