"""Unit test toàn diện cho gói `detector/mllm` trên CPU (dùng CLIP tí hon + Qwen3-VL/Qwen3.5 tí hon, không cần mạng/GPU)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")


class _MiniTokenizer:
    """Tokenizer tối giản cấp từ cho test CPU (không cần tải Qwen tokenizer từ HF)."""

    def __init__(self):
        base_vocab = [
            "<|pad|>", "<|eos|>", "<|unk|>", "<|im_start|>", "<|im_end|>",
            "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
            "user", "assistant", "\n", "Yes", "No",
            "<think>", "</think>", "<regions>", "</regions>", "<answer>", "</answer>",
            "[", "]", ",", "eyes", "nose", "mouth", "skin",
            "fake", "real", "blending", "artifacts", "consistent", "visible",
        ]
        self._tok2id = {t: i for i, t in enumerate(base_vocab)}
        self._id2tok = {i: t for i, t in enumerate(base_vocab)}
        self.pad_token = "<|pad|>"
        self.eos_token = "<|eos|>"
        self.unk_token = "<|unk|>"
        self.pad_token_id = self._tok2id[self.pad_token]
        self.eos_token_id = self._tok2id[self.eos_token]
        self.unk_token_id = self._tok2id[self.unk_token]

    def get_vocab(self):
        return dict(self._tok2id)

    def __len__(self):
        return len(self._tok2id)

    def add_special_tokens(self, d: dict):
        added = 0
        for tok in d.get("additional_special_tokens", []):
            if tok not in self._tok2id:
                idx = len(self._tok2id)
                self._tok2id[tok] = idx
                self._id2tok[idx] = tok
                added += 1
        return added

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._tok2id:
            return [self._tok2id[text]]
        out = []
        for w in text.replace("<", " <").replace(">", "> ").replace("[", " [ ").replace("]", " ] ").replace(",", " , ").split():
            out.append(self._tok2id.get(w, self.unk_token_id))
        return out or [self.unk_token_id]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return self.batch_decode([torch.tensor(ids, dtype=torch.long)], skip_special_tokens)[0]

    def batch_decode(self, ids_batch, skip_special_tokens: bool = True) -> list[str]:
        special = {self.pad_token_id, self.eos_token_id}
        res = []
        for row in ids_batch:
            toks = []
            for tid in row.tolist():
                if skip_special_tokens and tid in special:
                    continue
                toks.append(self._id2tok.get(int(tid), ""))
            res.append(" ".join(toks))
        return res


QWEN_TYPES = ("qwen3_vl", "qwen3_5")


def qwen_tiny_config(model_type: str, tok: _MiniTokenizer):
    """Config Qwen3 tí hon cho test CPU: `"qwen3_vl"` (deepstack) hoặc `"qwen3_5"` (lai linear/full attention)."""
    ids = dict(
        image_token_id=tok.convert_tokens_to_ids("<|image_pad|>"),
        vision_start_token_id=tok.convert_tokens_to_ids("<|vision_start|>"),
        vision_end_token_id=tok.convert_tokens_to_ids("<|vision_end|>"),
    )
    text = {
        "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "vocab_size": 128, "bos_token_id": tok.pad_token_id, "eos_token_id": tok.eos_token_id,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3],
                            "mrope_interleaved": True},
    }
    vision = {
        "depth": 2, "hidden_size": 64, "out_hidden_size": 64, "intermediate_size": 128, "num_heads": 4,
        "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2, "num_position_embeddings": 256,
    }
    if model_type == "qwen3_vl":
        from transformers import Qwen3VLConfig

        return Qwen3VLConfig(text_config={**text, "num_hidden_layers": 2},
                             vision_config={**vision, "deepstack_visual_indexes": [0]}, **ids)
    if model_type == "qwen3_5":
        from transformers import Qwen3_5Config

        text = {**text, "num_hidden_layers": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
                "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_num_key_heads": 2,
                "linear_num_value_heads": 4}
        text["rope_parameters"] = {**text["rope_parameters"], "partial_rotary_factor": 1.0}
        return Qwen3_5Config(text_config=text, vision_config=vision, **ids)
    raise ValueError(model_type)


def _make_tiny_mllm(tiny, tmp_path, *, use_specialist: bool = True, grad_checkpointing: bool = False,
                    use_mask_channel: bool = False, model_type: str = "qwen3_vl",
                    fusion_mode: str = "interleave", vision_lora_targets: tuple = (),
                    vision_lora_last_k: int = 1, specialist_tap_layers: tuple = (),
                    dual_adapter: bool = True, vlm_native_resize: bool = False,
                    vlm_image_size: int | None = None, projector_downsample: bool | None = None):
    from ffd.config import TrainConfig
    from ffd.model import Detector
    from mllm.config import MLLMConfig
    from mllm.model import CompFFDMLLM
    from mllm.specialist import FrozenSpecialist

    tok = _MiniTokenizer()
    vcfg = qwen_tiny_config(model_type, tok)
    spec = None
    if use_specialist:
        dcfg = TrainConfig(data_root=tmp_path, lora_r=4, lora_alpha=8, mask_loss=use_mask_channel)
        det = Detector(dcfg, vision_config=tiny["vision_config"])
        spec = FrozenSpecialist(detector=det, use_mask_channel=use_mask_channel, tap_layers=specialist_tap_layers)

    if projector_downsample is None:
        # tiny qwen_tiny_config có patch_size=16, merge=2 -> 512px = 16x16 = 256 tokens (khớp lưới 16x16 của tiny CLIP)
        projector_downsample = False
    if vlm_image_size is None:
        vlm_image_size = 256 if projector_downsample else 512

    mcfg = MLLMConfig(
        data_root=tmp_path,
        specialist_run=tmp_path,
        ckpt_root=tmp_path / "mllm_ckpts",
        run_name="tiny_test",
        vlm_name="local-tiny-qwen",
        vlm_image_size=vlm_image_size,
        vlm_native_resize=vlm_native_resize,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        vision_lora_targets=vision_lora_targets,
        vision_lora_last_k=vision_lora_last_k,
        freeze_vlm_vision=True,
        grad_checkpointing=grad_checkpointing,
        use_specialist=use_specialist,
        use_mask_channel=use_mask_channel,
        specialist_tap_layers=specialist_tap_layers,
        fusion_mode=fusion_mode,
        projector_downsample=projector_downsample,
        dual_adapter=dual_adapter,
        batch_size=2,
        grad_accum=1,
        num_workers=0,
        eval_batch_size=4,
        rationale_batch_size=2,
    )
    model = CompFFDMLLM(mcfg, tokenizer=tok, specialist=spec, vlm_config=vcfg)
    return model, mcfg, tok


# ------------------------------------------------------------------ 1. Patchify
def test_qwen_patchify_matches_exact_layout():
    from ffd.backbone import CLIP_MEAN, CLIP_STD
    from mllm.model import qwen_patchify

    torch.manual_seed(0)
    x = torch.rand(2, 3, 224, 224)
    pv, grid = qwen_patchify(x)
    assert pv.shape == (2 * 256, 3 * 2 * 14 * 14)
    assert torch.equal(grid, torch.tensor([[1, 16, 16], [1, 16, 16]]))

    # Kiểm chứng từng phần tử khớp đúng chuẩn hóa CLIP + ghép ô 2x2 merge + nhân đôi temporal_patch_size=2
    m = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
    s = torch.tensor(CLIP_STD).view(1, 3, 1, 1)
    norm = (x - m) / s
    # Ô đầu tiên (batch=0, gh_block=0, gw_block=0, merge_h=0, merge_w=0) = crop [:14, :14] nhân đôi trục temporal
    first_patch = norm[0, :, :14, :14].unsqueeze(1).expand(3, 2, 14, 14).reshape(-1)
    assert torch.allclose(pv[0], first_patch, atol=1e-6)
    # Ô thứ 2 (merge_h=0, merge_w=1) = crop [:14, 14:28]
    second_patch = norm[0, :, :14, 14:28].unsqueeze(1).expand(3, 2, 14, 14).reshape(-1)
    assert torch.allclose(pv[1], second_patch, atol=1e-6)

    # Nếu có torchvision, đối chiếu trực tiếp thêm với Qwen2VLImageProcessor của HF
    if __import__("importlib").util.find_spec("torchvision") is not None:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

        ref_flat, gh, gw = Qwen2VLImageProcessor().patchify(norm, patch_size=14, merge_size=2, temporal_patch_size=2)
        assert (gh, gw) == (16, 16)
        assert torch.allclose(pv, ref_flat.reshape(-1, ref_flat.shape[-1]), atol=1e-6)


# ------------------------------------------------------------------ 2. Specialist & Projector
def test_frozen_specialist_and_projector_shapes(tiny, tmp_path):
    from ffd.config import TrainConfig
    from ffd.model import Detector
    from mllm.projector import ForensicProjector
    from mllm.specialist import FrozenSpecialist

    for with_mask in (False, True):
        det = Detector(TrainConfig(data_root=tmp_path, lora_r=4, lora_alpha=8, mask_loss=with_mask),
                       vision_config=tiny["vision_config"])
        spec = FrozenSpecialist(detector=det, use_mask_channel=with_mask)
        spec.train(True)
        assert not spec.training and not spec.detector.training
        assert all(not p.requires_grad for p in spec.parameters())

        proj = ForensicProjector(in_dim=spec.dim, llm_dim=64, grid=spec.grid, with_mask=with_mask)
        assert proj.n_tokens == 259  # start + cls + 16x16 + end (v2 không nén)
        x = torch.rand(2, 3, 224, 224)
        sp = spec(x)
        h = proj(sp["cls"], sp["patch_last"], sp["mask_prob"])
        assert h.shape == (2, 259, 64) and h.dtype == torch.float32

        proj_ds = ForensicProjector(in_dim=spec.dim, llm_dim=64, grid=spec.grid, with_mask=with_mask, downsample=True)
        assert proj_ds.n_tokens == 67
        h_ds = proj_ds(sp["cls"], sp["patch_last"], sp["mask_prob"])
        assert h_ds.shape == (2, 67, 64) and h_ds.dtype == torch.float32


# ------------------------------------------------------------------ 3. CompFFDMLLM core
@pytest.mark.parametrize("model_type", QWEN_TYPES)
@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_compffd_mllm_forward_grad_and_freeze(tiny, tmp_path, grad_ckpt, model_type):
    model, _, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True, grad_checkpointing=grad_ckpt,
                                  model_type=model_type)
    model.train()

    # Specialist và visual của Qwen phải đóng băng hoàn toàn & luôn eval
    assert not model.specialist.training
    assert all(not p.requires_grad for p in model.specialist.parameters())
    assert all(not p.requires_grad for p in model.vlm.get_base_model().model.visual.parameters())

    x = torch.rand(2, 3, 224, 224)
    out = model.forward_direct_logit(x)
    assert out["logit"].shape == (2,) and out["logit"].dtype == torch.float32
    out["logit"].sum().backward()

    # Gradient chảy vào cả ForensicProjector lẫn LoRA của LLM
    proj_grads = [p.grad for p in model.projector.parameters() if p.requires_grad and p.grad is not None]
    lora_grads = [p.grad for n, p in model.vlm.named_parameters() if p.requires_grad and "lora_" in n and p.grad is not None]
    assert proj_grads and any(g.abs().sum() > 0 for g in proj_grads)
    assert lora_grads and any(g.abs().sum() > 0 for g in lora_grads)


@pytest.mark.parametrize("model_type", QWEN_TYPES)
def test_forensic_tokens_actually_influence_llm_logits(tiny, tmp_path, model_type):
    """Đảm bảo hook `_forensic_context` thật sự tác động lên đầu ra của LLM (không bị bỏ qua âm thầm)."""
    model, _, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True, model_type=model_type)
    model.eval()
    x = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        z1 = model.forward_direct_logit(x)["logit"].clone()
        model.projector.out_scale.fill_(5.0)
        z2 = model.forward_direct_logit(x)["logit"].clone()
    # Qwen3.5 tí hon (khởi tạo ngẫu nhiên): GatedDeltaNet làm suy giảm mạnh tín hiệu qua các layer linear-attention,
    # chỉ layer full-attention cuối chuyển được -> chênh lệch nhỏ nhưng phải khác 0 (hook không bị bỏ qua).
    assert (z1 - z2).abs().max() > 0


@pytest.mark.parametrize("model_type", QWEN_TYPES)
def test_generate_rationale_and_sequence_logprobs(tiny, tmp_path, model_type):
    from mllm.model import RATIONALE_PROMPTS

    model, _, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True, model_type=model_type)
    x = torch.rand(2, 3, 224, 224)
    roll = model.generate_rationale(
        x, [RATIONALE_PROMPTS[0]] * 2, num_return_sequences=3, do_sample=True,
        temperature=1.0, max_new_tokens=6,
    )
    assert len(roll["texts"]) == 6
    assert roll["gen_ids"].shape[0] == 6 and roll["gen_ids"].shape[1] <= 6
    assert roll["full_ids"].shape[0] == 6

    model.train()
    model.snapshot_reference()
    lp = model.sequence_logprobs(x, roll["full_ids"], roll["full_mask"], roll["prompt_len"], group_size=3)
    lp_ref = model.sequence_logprobs(x, roll["full_ids"], roll["full_mask"], roll["prompt_len"],
                                     group_size=3, reference=True)
    assert lp.shape == roll["gen_ids"].shape == lp_ref.shape
    assert lp.requires_grad and not lp_ref.requires_grad


def test_save_and_load_trainable_roundtrip(tiny, tmp_path):
    torch.manual_seed(42)
    m1, _, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True)
    torch.manual_seed(42)
    m2, _, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True)
    with torch.no_grad():
        for p in m1.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.2)
    x = torch.rand(1, 3, 224, 224)
    m1.eval()
    m2.eval()
    with torch.no_grad():
        assert not torch.allclose(m1.forward_direct_logit(x)["logit"], m2.forward_direct_logit(x)["logit"])
    save_dir = tmp_path / "ckpt_test"
    m1.save_trainable(save_dir)
    assert (save_dir / "projector.pt").exists() and (save_dir / "lora_adapter").is_dir()
    m2.load_trainable(save_dir)
    with torch.no_grad():
        assert torch.allclose(m1.forward_direct_logit(x)["logit"], m2.forward_direct_logit(x)["logit"], atol=1e-5)


def test_ablation_without_specialist_runs(tiny, tmp_path):
    model, _, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=False)
    assert model.specialist is None and model.projector is None and model.n_forensic_tokens == 0
    out = model.forward_direct_logit(torch.rand(2, 3, 224, 224))
    assert out["logit"].shape == (2,)


# ------------------------------------------------------------------ 4. Rewards & Anti-Hallucination
def test_rewards_negation_and_anti_hacking():
    from mllm.rewards import counterfactual_pair_bonus, group_advantages, parse_response, score_single_rollout

    # 1) Mệnh đề phủ định ở vùng sạch KHÔNG bị phạt nhầm
    good_rep = (
        "<think>The eyes and nose look natural and consistent, while the mouth shows blurred teeth "
        "and blending artifacts.</think><regions>[mouth]</regions><answer>Yes</answer>"
    )
    pr = parse_response(good_rep)
    assert pr.format_ok and pr.pred_regions == frozenset({"mouth"})

    # 2) Chặn reward-hacking: thẻ <regions> chỉ ghi [mouth] nhưng <think> bịa lỗi ở eyes
    hack_rep = (
        "<think>Unnatural distortion around the eyes and blurred teeth in the mouth.</think>"
        "<regions>[mouth]</regions><answer>Yes</answer>"
    )
    ph = parse_response(hack_rep)
    assert ph.format_ok and ph.pred_regions == frozenset({"mouth", "eyes"})

    sc_good = score_single_rollout(good_rep, label=1, source="rep", gt_regions=frozenset({"mouth"}), answer_prob=0.9)
    sc_hack = score_single_rollout(hack_rep, label=1, source="rep", gt_regions=frozenset({"mouth"}), answer_prob=0.9)
    assert sc_good["r_part"] > sc_hack["r_part"] and sc_good["reward"] > sc_hack["reward"]

    # 3) Ảnh real sạch vs bịa vùng & lỗi nhất quán logic (No mà vẫn ghi vùng trong tag)
    good_real = "<think>The eyes, nose, mouth, and skin appear consistent with no visible artifacts.</think><regions>[]</regions><answer>No</answer>"
    bad_real = "<think>Clean face.</think><regions>[eyes]</regions><answer>No</answer>"
    assert parse_response(good_real).format_ok and parse_response(good_real).pred_regions == frozenset()
    assert not parse_response(bad_real).format_ok
    assert score_single_rollout(bad_real, label=0, source="raw", gt_regions=frozenset())["reward"] == 0.0

    # 4) Counterfactual pair bonus
    b_r, b_p = counterfactual_pair_bonus(parse_response(good_real), pr, frozenset({"mouth"}))
    assert (b_r, b_p) == (1.0, 1.0)
    b_r2, b_p2 = counterfactual_pair_bonus(parse_response(good_real), ph, frozenset({"mouth"}))
    assert (b_r2, b_p2) == (0.0, 0.0)  # bịa lỗi ở eyes (thuộc ¬R) -> mất bonus

    # 5) Outcome-only mode bỏ qua r_part và r_cf
    sc_out = score_single_rollout(hack_rep, label=1, source="rep", gt_regions=frozenset({"mouth"}),
                                  answer_prob=0.9, mode="outcome_only")
    assert sc_out["r_part"] == 0.0 and sc_out["r_cf"] == 0.0

    # 6) Group advantages
    adv = group_advantages(torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.05, 1.1]]))
    assert torch.allclose(adv[0], torch.zeros(4))
    assert adv[1, 0] < 0 and adv[1, 3] > 0


# ------------------------------------------------------------------ 5. Data & Leakage Guards
def test_stage1_and_pair_datasets_and_leakage_guard(data_root):
    from ffd.guards import LeakageError
    from mllm.data import BalancedVideoBatchSampler, CounterfactualPairDataset, Stage1Dataset

    ds = Stage1Dataset(data_root, seed=0, rep_label=0.9, strong_aug=True, use_rep=True)
    samp = BalancedVideoBatchSampler(ds.items, batch_size=4, frames_per_video=2, seed=0)
    assert len(samp) >= 1
    first_batch = [ds[k] for k in samp.batches[0]]
    assert len(first_batch) == 4
    # Tỉ lệ 2 real / 1 fake / 1 rep trong mỗi khối 4
    n_real = sum(1 for it in first_batch if it["label"] == 0)
    n_rep = sum(1 for it in first_batch if it["source"] == "rep")
    assert n_real == 2 and n_rep == 1

    pds = CounterfactualPairDataset(data_root, seed=0, stage="train", raw_split="train")
    assert len(pds) >= 1
    it = pds[0]
    assert it["real_image"].shape == (3, 224, 224) and it["rep_image"].shape == (3, 224, 224)
    assert "fake_image" in it and it["regions"]

    # Chống leakage: stage="train" đọc test phải báo LeakageError
    with pytest.raises(LeakageError):
        CounterfactualPairDataset(data_root, seed=0, stage="train", raw_split="test")
    # Đo rep TRONG lúc train (stage="eval" để tắt augment, guard_stage="train") cũng không được chạm test
    with pytest.raises(LeakageError):
        CounterfactualPairDataset(data_root, seed=0, stage="eval", guard_stage="train", raw_split="test")


# ------------------------------------------------------------------ 6. End-to-End Stage 1 -> Stage 2 -> Eval
def test_e2e_stage1_stage2_eval_and_metrics(data_root, tiny, tmp_path, monkeypatch):
    from ffd import calib, progress

    bars = []
    _orig_bar = progress.bar

    def _rec_bar(iterable=None, **kw):
        bars.append(kw)
        return _orig_bar(iterable, **kw)

    monkeypatch.setattr(progress, "bar", _rec_bar)
    from mllm.eval_mllm import causal_deletion_faithfulness, ece_score, evaluate_mllm_run, fpr_at_tpr
    from mllm.train_stage1 import train_stage1
    from mllm.train_stage2_grpo import train_stage2_grpo

    # Kiểm chứng độc lập các metric bổ sung
    assert ece_score([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0]) == pytest.approx(0.0)
    assert fpr_at_tpr([0, 0, 0, 1, 1], [-2.0, -1.0, 0.5, 1.0, 2.0], 0.95) == pytest.approx(0.0)

    model, base_cfg, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True, vlm_native_resize=True)
    s1_cfg = base_cfg.__class__(
        **{
            **base_cfg.__dict__,
            "data_root": data_root,
            "run_name": "e2e_s1",
            "frames_per_video": 2,
            "batch_size": 2,
            "grad_accum": 1,
            "projector_warmup_steps": 1,
            "s1_epochs": 1,
            "s1_format_warmup_steps": 0,
            "val_max_frames": 16,
            "eval_batch_size": 8,
        }
    )
    s1_dir = train_stage1(s1_cfg, force=True, allow_cpu=True, device="cpu", model=model, max_opt_steps=2)
    assert (s1_dir / "done.flag").exists() and (s1_dir / "best" / "projector.pt").exists()
    assert (s1_dir / "best" / "lora_adapter" / "det").is_dir()
    assert not (s1_dir / "best" / "lora_adapter" / "explain").exists()
    import json as _json
    assert _json.loads((s1_dir / "best" / "meta.json").read_text(encoding="utf-8"))["adapters"] == ["det"]
    done = _json.loads((s1_dir / "done.flag").read_text(encoding="utf-8"))
    assert done["projector_warmup_steps"] == 1 and done["phase_1b"] is None
    assert (s1_dir / "train_log.csv").exists()
    with pytest.raises(FileExistsError):
        train_stage1(s1_cfg, force=False, allow_cpu=True, device="cpu", model=model, max_opt_steps=2)

    # Kiểm tra bảo toàn "det" qua Stage 2 (Dual-LoRA)
    model.set_active_adapter("det")
    model.eval()
    probe_x = torch.rand(2, 3, 224, 224)
    probe_xv = torch.rand(2, 3, 512, 512)
    with torch.no_grad():
        det_before = model.forward_direct_parts(probe_x, x_vlm=probe_xv)["part_logits"].clone()

    # Stage 2 (2a diverse warm-up + 2b PA-R2 GRPO) trên "explain"
    s2_cfg = s1_cfg.__class__(
        **{
            **s1_cfg.__dict__,
            "run_name": "e2e_s2",
            "init_from": s1_dir,
            "s2_warmup_steps": 1,
            "part_conditioned_rationale": True,
            "grpo_mode": "counterfactual",
            "grpo_steps": 1,
            "grpo_grad_accum": 1,
            "grpo_group_size": 2,
            "grpo_max_new_tokens": 5,
            "grpo_eval_every": 1,
        }
    )
    s2_dir = train_stage2_grpo(s2_cfg, force=True, allow_cpu=True, device="cpu", model=model)
    assert (s2_dir / "done.flag").exists() and (s2_dir / "best" / "projector.pt").exists()
    assert (s2_dir / "after_2a").is_dir()
    assert (s2_dir / "best" / "lora_adapter" / "det").is_dir()
    assert (s2_dir / "best" / "lora_adapter" / "explain").is_dir()
    assert any(b.get("unit") == "step" and b.get("total") == 1 and "s2" in b.get("desc", "") for b in bars)

    model.set_active_adapter("det")
    model.eval()
    with torch.no_grad():
        det_after = model.forward_direct_parts(probe_x, x_vlm=probe_xv)["part_logits"].clone()
    assert torch.equal(det_before, det_after)

    # Eval Direct Mode -> xuất scores_*.parquet tương thích ffd.calib + đủ 3 nhóm metric
    res_p = evaluate_mllm_run(
        s2_dir, data_root=data_root, datasets=("val", "ffpp_test", "celebdf"),
        eval_rep_test=False, device="cpu", batch_size=8, bootstrap_n=20, model=model,
    )
    res = json.loads(res_p.read_text(encoding="utf-8"))
    for ds in ("val", "ffpp_test", "celebdf"):
        assert (s2_dir / f"scores_{ds}.parquet").exists()
        blk = res["datasets"][ds]
        for key in ("auc", "auc_video", "ap", "ece", "fpr_at_tpr95", "bacc", "macro_f1", "spec",
                    "auc_max_part", "auc_blend", "calib"):
            assert key in blk, (ds, key)
    # Chấm lại riêng 1 tập (không kèm val): calib lấy từ scores_val.parquet có sẵn, kết quả tập cũ được giữ
    res_p2 = evaluate_mllm_run(
        s2_dir, data_root=data_root, datasets=("celebdf",),
        eval_rep_test=False, device="cpu", batch_size=8, bootstrap_n=20, model=model,
    )
    res2 = json.loads(res_p2.read_text(encoding="utf-8"))
    assert set(res2["datasets"]) >= {"val", "ffpp_test", "celebdf"}
    assert res2["calibration"] is not None and "scores_val.parquet" in res2["calibration_fit_on"]
    assert res2["datasets"]["celebdf"]["calib"]
    # ckpt khác best: file kết quả có hậu tố, không ghi đè result_mllm.json của best
    best_bytes = res_p.read_bytes()
    res_p3 = evaluate_mllm_run(
        s2_dir, data_root=data_root, datasets=("val", "celebdf"),
        eval_rep_test=False, device="cpu", batch_size=8, bootstrap_n=20, model=model, ckpt="last",
    )
    assert res_p3.name == "result_mllm_last.json" and (s2_dir / "scores_celebdf_last.parquet").exists()
    assert json.loads(res_p3.read_text(encoding="utf-8"))["ckpt"] == "last"
    assert res_p.read_bytes() == best_bytes

    # Kiểm chứng scores_*.parquet đọc được trực tiếp bởi ffd.calib.calibrate_run
    cal_p = calib.calibrate_run(s2_dir)
    assert cal_p.exists()

    # Causal deletion faithfulness chạy trơn tru
    imgs = torch.rand(2, 3, 224, 224)
    masks = [{"mouth": np.ones((224, 224), dtype=bool)}, {"eyes": np.ones((224, 224), dtype=bool)}]
    cdf = causal_deletion_faithfulness(model, imgs, masks, max_new_tokens=4)
    assert set(cdf) == {"n_evaluated", "delta_p_cited", "delta_p_random", "causal_gap"}


# ------------------------------------------------------------------ 7. Multi-Backbone Switching (YAML-only)
def test_switch_backbone_llava_by_config_only(tiny, tmp_path):
    """Đổi sang họ LLaVA chỉ bằng khóa config (vlm_family='auto', vlm_class='LlavaForConditionalGeneration')."""
    from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig

    from ffd.config import TrainConfig
    from ffd.model import Detector
    from mllm.config import MLLMConfig
    from mllm.model import CompFFDMLLM, RATIONALE_PROMPTS
    from mllm.specialist import FrozenSpecialist

    tok = _MiniTokenizer()
    lcfg = LlavaConfig(
        vision_config=CLIPVisionConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, image_size=56, patch_size=14,
        ),
        text_config=LlamaConfig(
            hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
            bos_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        ),
        image_token_index=tok.convert_tokens_to_ids("<|image_pad|>"),
        vision_feature_select_strategy="default",
    )
    det = Detector(TrainConfig(data_root=tmp_path, lora_r=4, lora_alpha=8), vision_config=tiny["vision_config"])
    spec = FrozenSpecialist(detector=det)
    mcfg = MLLMConfig(
        data_root=tmp_path, specialist_run=tmp_path, vlm_family="auto",
        vlm_class="LlavaForConditionalGeneration", vlm_name="local-llava",
        vlm_image_size=56, vlm_chat_template="vicuna",
        fusion_mode="concat", projector_downsample=True, vlm_native_resize=False,
        lora_r=4, lora_alpha=8, lora_dropout=0.0, grad_checkpointing=False,
    )
    model = CompFFDMLLM(mcfg, tokenizer=tok, specialist=spec, vlm_config=lcfg)
    assert model.adapter.family == "llava" and model.adapter.n_image_tokens == 16  # (56/14)^2
    assert all(not p.requires_grad for m in model.adapter.vision_modules(model.vlm) for p in m.parameters())

    model.train()
    x = torch.rand(2, 3, 224, 224)
    out = model.forward_direct_logit(x)
    assert out["logit"].shape == (2,)
    out["logit"].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.projector.parameters())

    roll = model.generate_rationale(x[:1], [RATIONALE_PROMPTS[0]], num_return_sequences=2, do_sample=True, max_new_tokens=4)
    assert len(roll["texts"]) == 2
    lp = model.sequence_logprobs(x[:1], roll["full_ids"], roll["full_mask"], roll["prompt_len"], group_size=2)
    assert lp.shape == roll["gen_ids"].shape and lp.requires_grad


def test_switch_backbone_pure_causal_lm_by_config_only(tiny, tmp_path):
    """Đổi sang Pure Text LLM (`AutoModelForCausalLM`, không có vision encoder riêng, chỉ nhận 67 forensic tokens)."""
    from transformers import Qwen2Config

    from ffd.config import TrainConfig
    from ffd.model import Detector
    from mllm.config import MLLMConfig
    from mllm.model import CompFFDMLLM, RATIONALE_PROMPTS
    from mllm.specialist import FrozenSpecialist

    tok = _MiniTokenizer()
    qcfg = Qwen2Config(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
        bos_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    det = Detector(TrainConfig(data_root=tmp_path, lora_r=4, lora_alpha=8), vision_config=tiny["vision_config"])
    spec = FrozenSpecialist(detector=det)
    mcfg = MLLMConfig(
        data_root=tmp_path, specialist_run=tmp_path, vlm_family="auto",
        vlm_class="AutoModelForCausalLM", vlm_name="local-qwen2-text",
        vlm_chat_template="auto", lora_r=4, lora_alpha=8, lora_dropout=0.0,
        grad_checkpointing=False, use_specialist=True,
    )
    model = CompFFDMLLM(mcfg, tokenizer=tok, specialist=spec, vlm_config=qcfg)
    assert model.adapter.family == "causal_lm" and not model.adapter.has_vision and model.adapter.n_image_tokens == 0

    model.train()
    x = torch.rand(2, 3, 224, 224)
    out = model.forward_direct_logit(x)
    assert out["logit"].shape == (2,)
    out["logit"].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.projector.parameters())

    roll = model.generate_rationale(x[:1], [RATIONALE_PROMPTS[0]], num_return_sequences=2, do_sample=True, max_new_tokens=4)
    assert len(roll["texts"]) == 2
    lp = model.sequence_logprobs(x[:1], roll["full_ids"], roll["full_mask"], roll["prompt_len"], group_size=2)
    assert lp.shape == roll["gen_ids"].shape

    # Pure text LLM không có specialist phải báo lỗi rõ ràng
    bad_cfg = MLLMConfig(
        data_root=tmp_path, specialist_run=tmp_path, vlm_family="auto",
        vlm_class="AutoModelForCausalLM", vlm_name="local-qwen2-text", use_specialist=False,
    )
    with pytest.raises(ValueError, match="use_specialist"):
        CompFFDMLLM(bad_cfg, tokenizer=tok, vlm_config=qcfg)


def test_all_mllm_yaml_configs_load_validly():
    from mllm.config import load_mllm_config, mllm_config_hash

    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "mllm"
    yamls = sorted(cfg_dir.glob("*.yaml"))
    assert len(yamls) >= 6
    for p in yamls:
        cfg = load_mllm_config(p)
        assert len(mllm_config_hash(cfg)) == 12



# ------------------------------------------------------------------ Hồi quy cho review 10/12/2026
import pytest as _pytest


@_pytest.mark.parametrize("text,expected", [
    ("There are no signs of manipulation around the mouth.", set()),
    ("The mouth is not blurred.", set()),
    ("The skin is free of artifacts.", set()),
    ("The eyes, nose, mouth, and skin appear consistent with no visible manipulation or blending artifacts.", set()),
    ("Seams around the jaw are not visible.", set()),
    ("The skin texture looks seamless.", set()),
    ("Alternatively, the eyes could simply be closed.", set()),
    ("Eyes look natural, mouth shows blending artifacts.", {"mouth"}),
    ("The eyes look natural and the mouth has seams.", {"mouth"}),
    ("There is no blur on the nose and the mouth shows blending.", {"mouth"}),
    ("The eyes, mouth show blending artifacts.", {"eyes", "mouth"}),
    ("The eyes and the mouth show blending.", {"eyes", "mouth"}),
    ("No doubt the mouth shows blending.", {"mouth"}),
])
def test_think_negation_cases(text, expected):
    from mllm.rewards import extract_think_anomaly_regions

    assert set(extract_think_anomaly_regions(text)) == expected


def test_warmup_targets_parse_consistently():
    from mllm.data import build_warmup_target
    from mllm.rewards import parse_response, score_single_rollout

    real_t = build_warmup_target(0, "raw", "")
    pr = parse_response(real_t)
    assert pr.format_ok and pr.answer == "No" and pr.pred_regions == frozenset()
    sc = score_single_rollout(real_t, label=0, source="raw", gt_regions=frozenset(), answer_prob=0.1)
    assert sc["r_part"] == 1.0

    for regs, gt in (("mouth", {"mouth"}), ("eyes+mouth", {"eyes", "mouth"}), ("eyes+nose+mouth+skin",
                                                                                 {"eyes", "nose", "mouth", "skin"})):
        for m in ("DF", "FS", "FSh", "F2F", "NT"):
            pr = parse_response(build_warmup_target(1, "rep", regs, m))
            assert pr.format_ok and pr.answer == "Yes" and pr.pred_regions == frozenset(gt), (regs, m)

    # FF++ fake gốc: không bịa tên vùng
    pr = parse_response(build_warmup_target(1, "raw", "", "DF"))
    assert pr.format_ok and pr.answer == "Yes" and pr.tag_regions == frozenset() and pr.pred_regions == frozenset()


def test_diverse_warmup_targets_parse_and_vary():
    """Template Pha 1b 'diverse': mọi tập vùng con đều parse đúng GT, ảnh real không nêu vùng, không lộ tên method,
    và đủ đa dạng (template 'legacy' chỉ có 1 câu/method)."""
    import itertools
    from mllm.data import build_warmup_target
    from mllm.rewards import VALID_REGIONS, parse_response

    texts = set()
    for k in range(1, 5):
        for regs in itertools.combinations(VALID_REGIONS, k):
            for v in range(60):
                t = build_warmup_target(1, "rep", "+".join(regs), "F2F", template="diverse", variant=v)
                pr = parse_response(t)
                assert pr.format_ok and pr.answer == "Yes" and pr.pred_regions == frozenset(regs), t
                assert "reenactment" not in t and "swap" not in t
                texts.add(t)
    assert len(texts) > 600
    for v in range(60):
        pr = parse_response(build_warmup_target(0, "raw", "", template="diverse", variant=v))
        assert pr.format_ok and pr.answer == "No" and pr.pred_regions == frozenset()
    # Tất định theo variant
    assert (build_warmup_target(1, "rep", "eyes+skin", template="diverse", variant=3)
            == build_warmup_target(1, "rep", "eyes+skin", template="diverse", variant=3))
    with pytest.raises(ValueError):
        build_warmup_target(1, "rep", "eyes", template="bogus")


@pytest.mark.parametrize("model_type", QWEN_TYPES)
def test_reference_policy_is_stage1_snapshot(tiny, tmp_path, model_type):
    """π_ref = snapshot (LoRA + projector) tại lúc gọi snapshot_reference, KHÔNG phải base LLM; trọng số policy
    được khôi phục nguyên vẹn sau khi tính π_ref."""
    from mllm.model import RATIONALE_PROMPTS

    torch.manual_seed(0)
    model, _, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True, model_type=model_type)
    # Làm LoRA khác 0 (giống checkpoint Stage 1) để phân biệt với base LLM
    with torch.no_grad():
        for n, p in model.vlm.named_parameters():
            if p.requires_grad:
                p.add_(0.05 * torch.randn_like(p))
    x = torch.rand(1, 3, 224, 224)
    roll = model.generate_rationale(x, [RATIONALE_PROMPTS[0]], num_return_sequences=2, do_sample=True,
                                    max_new_tokens=5)
    args = (x, roll["full_ids"], roll["full_mask"], roll["prompt_len"])

    model.eval()
    model.snapshot_reference()
    with torch.no_grad():
        lp_pol0 = model.sequence_logprobs(*args, group_size=2)
        lp_ref0 = model.sequence_logprobs(*args, group_size=2, reference=True)
        ctx = model.vlm.disable_adapter()
        with ctx:
            lp_base = model.sequence_logprobs(*args, group_size=2)
    assert torch.allclose(lp_pol0, lp_ref0, atol=1e-5)          # bước 0: KL = 0
    assert not torch.allclose(lp_ref0, lp_base, atol=1e-4)      # π_ref không phải LLM gốc

    # Policy đổi -> π_ref giữ nguyên, policy được khôi phục sau khi tính π_ref
    with torch.no_grad():
        for n, p in model.vlm.named_parameters():
            if p.requires_grad:
                p.add_(0.05)
        model.projector.out_scale.add_(1.0)
        before = {n: p.detach().clone() for n, p in model.vlm.named_parameters() if p.requires_grad}
        lp_pol1 = model.sequence_logprobs(*args, group_size=2)
        lp_ref1 = model.sequence_logprobs(*args, group_size=2, reference=True)
        after = {n: p.detach().clone() for n, p in model.vlm.named_parameters() if p.requires_grad}
    assert torch.allclose(lp_ref1, lp_ref0, atol=1e-5)
    assert not torch.allclose(lp_pol1, lp_ref1, atol=1e-4)
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert all(p.requires_grad for n, p in model.vlm.named_parameters() if n in before)


def test_answer_position_skips_no_inside_think(tiny, tmp_path):
    model, _, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True)
    tok = model.tokenizer
    ids = (tok.encode("<think>") + [tok.convert_tokens_to_ids("No")] + tok.encode("artifacts") + tok.encode("</think>")
           + tok.encode("<regions>") + tok.encode("[") + tok.encode("]") + tok.encode("</regions>")
           + tok.encode("<answer>") + [tok.convert_tokens_to_ids("Yes")] + tok.encode("</answer>"))
    ans = set(model.yes_ids) | set(model.no_ids)
    pos = model._answer_position(ids, ans)
    assert pos is not None and ids[pos] == tok.convert_tokens_to_ids("Yes")
    # Không có tag <answer> ngay trước -> không lấy chữ "No" trong <think>
    ids2 = tok.encode("<think>") + [tok.convert_tokens_to_ids("No")] + tok.encode("</think>")
    assert model._answer_position(ids2, ans) is None


def test_generation_mask_multiple_stop_ids(tiny, tmp_path):
    model, _, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True)
    tok = model.tokenizer
    eos, im_end, pad = tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id
    assert eos in model.stop_ids and im_end in model.stop_ids
    y = tok.convert_tokens_to_ids("Yes")
    g = torch.tensor([[y, y, im_end, eos, eos], [y, eos, pad, pad, pad], [y, y, y, y, y]])
    m = model._generation_mask(g)
    assert m.tolist() == [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1]]


def test_prepare_mllm_run_dir_force_and_partial(tmp_path):
    from mllm.train_stage1 import prepare_mllm_run_dir

    rd = tmp_path / "run"
    (rd / "best").mkdir(parents=True)
    (rd / "best" / "projector.pt").write_bytes(b"x")
    (rd / "train_log.csv").write_text("epoch\n1\n", encoding="utf-8")
    (rd / "keep_me.txt").write_text("user file", encoding="utf-8")
    with pytest.raises(FileExistsError, match="dở"):
        prepare_mllm_run_dir(rd, force=False, stage_name="Stage 1")
    (rd / "done.flag").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="hoàn tất"):
        prepare_mllm_run_dir(rd, force=False, stage_name="Stage 1")
    prepare_mllm_run_dir(rd, force=True, stage_name="Stage 1")
    assert not (rd / "best").exists() and not (rd / "train_log.csv").exists() and not (rd / "done.flag").exists()
    assert (rd / "keep_me.txt").exists()
    prepare_mllm_run_dir(tmp_path / "fresh", force=False, stage_name="Stage 1")


def test_chat_template_missing_special_token_raises():
    from mllm.backbones import build_prompt_sequence

    tok = _MiniTokenizer()  # không có <|start_header_id|>, <|eot_id|>
    with pytest.raises(ValueError, match="start_header_id"):
        build_prompt_sequence(
            tok, chat_style="llama3", image_token_id=None, n_image_tokens=0, vision_start_id=None,
            vision_end_id=None, forensic_pad_id=None, n_forensic_tokens=0, prompt_text="Yes",
        )


# ------------------------------------------------------------------ Họ Qwen3
def test_forensic_pad_not_marked_as_image(tiny, tmp_path):
    model, _, _ = _make_tiny_mllm(tiny, tmp_path)
    b = model.build_direct_batch(2, torch.device("cpu"))
    pad = b["input_ids"] == model.forensic_pad_id
    assert int(pad.sum()) == 2 * model.n_forensic_tokens
    assert (b["mm_token_type_ids"][pad] == 0).all()
    assert int((b["mm_token_type_ids"] != 0).sum()) == 2 * model.adapter.n_image_tokens


@pytest.mark.parametrize("model_type", ["qwen3_vl", "qwen3_5"])
def test_qwen_adapter_norm_and_size(model_type):
    from types import SimpleNamespace

    from transformers import AutoModelForImageTextToText

    from mllm.backbones import HALF_MEAN, QwenVLAdapter

    tok = _MiniTokenizer()
    vlm = AutoModelForImageTextToText.from_config(qwen_tiny_config(model_type, tok))
    cfg = SimpleNamespace(vlm_image_size=None, vlm_image_mean=None, vlm_image_std=None)
    ad = QwenVLAdapter(vlm, cfg)
    assert ad.mean == (0.5,) * 3 and ad.std == (0.5,) * 3
    assert ad.img_size == 256 and ad.n_image_tokens == 64

    ad2 = QwenVLAdapter(vlm, SimpleNamespace(vlm_image_size=None, vlm_image_mean=(0.1, 0.2, 0.3), vlm_image_std=None))
    assert ad2.mean == (0.1, 0.2, 0.3) and ad2.std == HALF_MEAN

    vlm.config.model_type = "foo"
    with pytest.raises(ValueError, match="vlm_image_mean"):
        QwenVLAdapter(vlm, cfg)


def test_infer_family_qwen3_variants():
    from transformers import (Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration,
                              Qwen3VLForConditionalGeneration)

    from mllm.backbones import infer_vlm_family

    tok = _MiniTokenizer()
    assert infer_vlm_family(Qwen3VLForConditionalGeneration(qwen_tiny_config("qwen3_vl", tok))) == "qwen_vl"
    c35 = qwen_tiny_config("qwen3_5", tok)
    assert infer_vlm_family(Qwen3_5ForConditionalGeneration(c35)) == "qwen_vl"
    assert infer_vlm_family(Qwen3_5ForCausalLM(c35.text_config)) == "causal_lm"


@pytest.mark.parametrize("model_type", QWEN_TYPES)
def test_grpo_triplet_step_runs(tiny, tmp_path, model_type):
    import math

    from mllm.model import RATIONALE_PROMPTS
    from mllm.train_stage2_grpo import _grpo_triplet_step

    torch.manual_seed(0)
    import dataclasses

    model, cfg, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True, model_type=model_type)
    cfg = dataclasses.replace(cfg, grpo_group_size=2, grpo_max_new_tokens=5, part_conditioned_rationale=False)
    model.set_active_adapter("explain")
    model.snapshot_reference(adapter_name="explain")
    # Làm lệch nhẹ trọng số policy so với π_ref để kiểm tra gradient KL chảy vào "explain" kể cả khi rollout chưa đạt fmt
    with torch.no_grad():
        for n, p in model.vlm.named_parameters():
            if p.requires_grad:
                p.add_(0.05 * torch.randn_like(p))
    model.train()
    orig_gen = model.generate_rationale
    gen_bs: list[int] = []

    def _spy_gen(x_in, prompts_in, **kw):
        gen_bs.append(int(x_in.shape[0]))
        return orig_gen(x_in, prompts_in, **kw)

    model.generate_rationale = _spy_gen
    item = {"real_image": torch.rand(3, 224, 224), "rep_image": torch.rand(3, 224, 224),
            "fake_image": torch.rand(3, 224, 224), "regions": "mouth"}
    out = _grpo_triplet_step(model, item, cfg, torch.device("cpu"), RATIONALE_PROMPTS[0])
    assert gen_bs == [1, 1, 1]
    assert math.isfinite(out["loss"])
    assert 0.0 <= out["frac_zero_adv"] <= 1.0 and out["frac_zero_adv_rep"] in (0.0, 1.0)
    assert 1.0 / cfg.grpo_group_size <= out["uniq_text_frac"] <= 1.0
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for n, p in model.vlm.named_parameters() if p.requires_grad and "lora_" in n)


def test_grpo_triplet_step_rejects_fake_without_vlm_image(tiny, tmp_path):
    """Có fake_image nhưng thiếu fake_vlm_image phải báo lỗi rõ ràng thay vì làm lệch hàng x / x_vlm."""
    import dataclasses

    from mllm.model import RATIONALE_PROMPTS
    from mllm.train_stage2_grpo import _grpo_triplet_step

    model, cfg, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True, model_type="qwen3_vl")
    cfg = dataclasses.replace(cfg, grpo_group_size=2, grpo_max_new_tokens=3, part_conditioned_rationale=False)
    model.set_active_adapter("explain")
    model.snapshot_reference(adapter_name="explain")
    model.train()
    item = {
        "real_image": torch.rand(3, 224, 224), "rep_image": torch.rand(3, 224, 224),
        "fake_image": torch.rand(3, 224, 224), "regions": "mouth",
        "real_vlm_image": torch.rand(3, 512, 512), "rep_vlm_image": torch.rand(3, 512, 512),
    }
    with pytest.raises(ValueError, match="fake_vlm_image"):
        _grpo_triplet_step(model, item, cfg, torch.device("cpu"), RATIONALE_PROMPTS[0])


@pytest.mark.parametrize("model_type", QWEN_TYPES)
def test_generate_batch_equals_single(tiny, tmp_path, model_type):
    from mllm.model import RATIONALE_PROMPTS

    torch.manual_seed(0)
    model, _, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True, model_type=model_type)
    model.eval()
    x = torch.rand(2, 3, 224, 224)
    kw = dict(num_return_sequences=1, do_sample=False, max_new_tokens=6)
    both = model.generate_rationale(x, [RATIONALE_PROMPTS[0]] * 2, **kw)["texts"]
    one = [model.generate_rationale(x[i:i + 1], [RATIONALE_PROMPTS[0]], **kw)["texts"][0] for i in range(2)]
    assert both == one


def test_forensic_token_resize_full_vocab(tiny, tmp_path):
    """Vocab đã đầy (vocab_size == len(tokenizer)) -> thêm `<|forensic_pad|>` phải resize cả embedding lẫn lm_head."""
    from transformers import Qwen3_5ForConditionalGeneration

    from mllm.model import ensure_forensic_token

    tok = _MiniTokenizer()
    cfg = qwen_tiny_config("qwen3_5", tok)
    cfg.text_config.vocab_size = len(tok)
    vlm = Qwen3_5ForConditionalGeneration(cfg)
    ensure_forensic_token(tok, vlm)
    assert vlm.get_input_embeddings().num_embeddings == len(tok)
    assert vlm.get_output_embeddings().out_features == len(tok)


def test_lora_coverage_qwen35(tiny, tmp_path):
    import dataclasses
    import warnings

    from mllm.model import CompFFDMLLM, lora_coverage

    with pytest.warns(UserWarning, match="LoRA"):
        m35, cfg, tok = _make_tiny_mllm(tiny, tmp_path, model_type="qwen3_5")
    assert lora_coverage(m35.vlm) == 0.25

    cfg2 = dataclasses.replace(cfg, lora_targets=("q_proj", "k_proj", "v_proj", "o_proj",
                                                  "in_proj_qkv", "in_proj_z", "out_proj"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m2 = CompFFDMLLM(cfg2, tokenizer=_MiniTokenizer(), specialist=m35.specialist,
                         vlm_config=qwen_tiny_config("qwen3_5", _MiniTokenizer()))
    assert lora_coverage(m2.vlm) == 1.0

    mvl, _, _ = _make_tiny_mllm(tiny, tmp_path / "vl", model_type="qwen3_vl")
    assert lora_coverage(mvl.vlm) == 1.0


MLLM_SPECIALIST = "raw_rep_s321"
QWEN3_YAMLS = {
    "qwen3vl_4b_s1": ("qwen_vl", "Qwen/Qwen3-VL-4B-Instruct"),
    "qwen3vl_2b_s1": ("qwen_vl", "Qwen/Qwen3-VL-2B-Instruct"),
    "qwen3vl_4b_s1_residual": ("qwen_vl", "Qwen/Qwen3-VL-4B-Instruct"),
    "qwen3vl_4b_s2_cf": ("qwen_vl", "Qwen/Qwen3-VL-4B-Instruct"),
    "qwen3vl_4b_s2_outcome": ("qwen_vl", "Qwen/Qwen3-VL-4B-Instruct"),
    "qwen3vl_2b_s2_cf": ("qwen_vl", "Qwen/Qwen3-VL-2B-Instruct"),
    "qwen3vl_2b_s2_outcome": ("qwen_vl", "Qwen/Qwen3-VL-2B-Instruct"),
    "qwen35_4b_s1": ("qwen_vl", "Qwen/Qwen3.5-4B"),
    "qwen35_4b_s2_cf": ("qwen_vl", "Qwen/Qwen3.5-4B"),
}


def test_qwen3_yamls_load():
    from mllm.config import load_mllm_config

    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "mllm"
    for name, (fam, repo) in QWEN3_YAMLS.items():
        cfg = load_mllm_config(cfg_dir / f"{name}.yaml")
        assert cfg.vlm_family == fam and cfg.vlm_name == repo
        # specialist_run ngoài config_hash: run_name phải mang tên nền để không resume nhầm run trên nền khác
        assert cfg.specialist_run.name == MLLM_SPECIALIST and cfg.run_name == f"{name}_{MLLM_SPECIALIST}"
        if fam == "qwen_vl":
            assert cfg.vlm_image_size == 512
            assert cfg.vlm_native_resize is True and cfg.projector_downsample is False
            assert cfg.dual_adapter is True and cfg.use_part_probing is True
            want_mode = "residual" if "residual" in name else "interleave"
            assert cfg.fusion_mode == want_mode
        if "qwen35" in name:
            assert {"in_proj_qkv", "in_proj_z", "out_proj"} <= set(cfg.lora_targets)
        if "_s2_" in name:
            assert str(cfg.init_from).replace("\\", "/").endswith(
                name.split("_s2_")[0] + f"_s1_{MLLM_SPECIALIST}")
    assert not list(cfg_dir.glob("qwen25*"))


def test_direct_prefix_appended_only_in_direct_mode(tiny, tmp_path):
    """Qwen3.5 mặc định ở thinking mode: Direct mode phải đóng khối think rỗng trước khi đọc logit Yes/No."""
    import dataclasses

    from mllm.model import RATIONALE_PROMPTS

    model, cfg, tok = _make_tiny_mllm(tiny, tmp_path)
    base_direct = model.build_direct_batch(1, torch.device("cpu"))["input_ids"][0].tolist()
    base_rat = model.build_prompt_batch([RATIONALE_PROMPTS[0]], torch.device("cpu"))["input_ids"][0].tolist()

    prefix = "<think>\n\n</think>\n\n"
    model.cfg = dataclasses.replace(cfg, vlm_direct_prefix=prefix)
    pre_ids = tok.encode(prefix, add_special_tokens=False)
    direct = model.build_direct_batch(1, torch.device("cpu"))["input_ids"][0].tolist()
    assert direct == base_direct + pre_ids
    assert model.build_prompt_batch([RATIONALE_PROMPTS[0]], torch.device("cpu"))["input_ids"][0].tolist() == base_rat


def test_qwen35_yaml_closes_think_for_direct_mode():
    from mllm.config import load_mllm_config

    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "mllm"
    for name in ("qwen35_4b_s1", "qwen35_4b_s2_cf"):
        assert load_mllm_config(cfg_dir / f"{name}.yaml").vlm_direct_prefix == "<think>\n\n</think>\n\n"
    assert load_mllm_config(cfg_dir / "qwen3vl_4b_s1.yaml").vlm_direct_prefix == ""


# ------------------------------------------------------------------ Hồi quy cho 5 lỗi minor (review 11/12/2026)
def test_qwen_vision_inputs_clamped_after_resize():
    from types import SimpleNamespace

    from transformers import AutoModelForImageTextToText

    from mllm.backbones import QwenVLAdapter

    tok = _MiniTokenizer()
    ad = QwenVLAdapter(AutoModelForImageTextToText.from_config(qwen_tiny_config("qwen3_vl", tok)),
                       SimpleNamespace(vlm_image_size=None, vlm_image_mean=(0.0,) * 3, vlm_image_std=(1.0,) * 3))
    x = torch.zeros(1, 3, 224, 224)
    x[..., ::2, :] = 1.0  # sọc 0/1 -> bicubic overshoot ra ngoài [0, 1] nếu không clamp
    pv = ad.prepare_vision_inputs(x)["pixel_values"]
    assert pv.min() >= 0.0 and pv.max() <= 1.0


def test_lora_coverage_requires_token_mixer(tiny, tmp_path):
    """LoRA chỉ trên MLP không được tính là phủ layer: mixer (self_attn / linear_attn) mới quyết định."""
    import dataclasses

    from mllm.model import CompFFDMLLM, lora_coverage

    _, cfg, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=False)
    cfg_mlp = dataclasses.replace(cfg, lora_targets=("gate_proj", "up_proj", "down_proj"))
    with pytest.warns(UserWarning, match="LoRA"):
        m = CompFFDMLLM(cfg_mlp, tokenizer=_MiniTokenizer(), vlm_config=qwen_tiny_config("qwen3_5", _MiniTokenizer()))
    assert lora_coverage(m.vlm) == 0.0


def test_lora_coverage_ignores_audio_tower():
    from mllm.model import lora_coverage

    class Layer(torch.nn.Module):
        def __init__(self, lora: bool):
            super().__init__()
            self.self_attn = torch.nn.Module()
            if lora:
                self.self_attn.lora_A = torch.nn.Linear(2, 2)

    root = torch.nn.Module()
    root.language_model = torch.nn.Module()
    root.language_model.layers = torch.nn.ModuleList([Layer(True), Layer(True)])
    root.audio_tower = torch.nn.Module()
    root.audio_tower.layers = torch.nn.ModuleList([Layer(False)])
    assert lora_coverage(root) == 1.0


def test_infer_family_rejects_unknown_vlm_named_forcausallm():
    from types import SimpleNamespace

    from mllm.backbones import infer_vlm_family

    class Phi3VForCausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="phi3_v", vision_config=SimpleNamespace())

    with pytest.raises(ValueError, match="vlm_family"):
        infer_vlm_family(Phi3VForCausalLM())


def test_load_trainable_rejects_mismatched_checkpoint(tiny, tmp_path):
    import json as _json

    model, _, _ = _make_tiny_mllm(tiny, tmp_path, model_type="qwen3_vl")
    ck = tmp_path / "ck"
    model.save_trainable(ck)
    model.load_trainable(ck)  # khớp -> không lỗi

    meta = _json.loads((ck / "meta.json").read_text(encoding="utf-8"))
    meta["vlm_name"] = "Qwen/Qwen2.5-VL-3B-Instruct"
    (ck / "meta.json").write_text(_json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="vlm_name"):
        model.load_trainable(ck)

    other, _, _ = _make_tiny_mllm(tiny, tmp_path / "o", model_type="qwen3_5")
    ck2 = tmp_path / "ck2"
    other.save_trainable(ck2)
    meta2 = _json.loads((ck2 / "meta.json").read_text(encoding="utf-8"))
    meta2["vlm_name"] = model.cfg.vlm_name
    (ck2 / "meta.json").write_text(_json.dumps(meta2), encoding="utf-8")
    with pytest.raises(RuntimeError, match="unexpected"):
        model.load_trainable(ck2)


def test_rationale_eval_has_progress_bar(tiny, tmp_path, monkeypatch):
    from ffd import progress
    from mllm.eval_mllm import evaluate_counterfactual_rationales

    bars = []
    _orig_bar = progress.bar

    def _rec_bar(iterable=None, **kw):
        bars.append(kw)
        return _orig_bar(iterable, **kw)

    monkeypatch.setattr(progress, "bar", _rec_bar)
    model, _, _ = _make_tiny_mllm(tiny, tmp_path)
    ds = [{"real_image": torch.rand(3, 224, 224), "rep_image": torch.rand(3, 224, 224), "regions": "mouth",
           "tid": f"t{i}", "frame_idx": 0, "method": "Deepfakes", "de_vis": 0.1} for i in range(3)]
    summ, _ = evaluate_counterfactual_rationales(model, ds, batch_size=2, max_new_tokens=3, desc="rep_test")
    assert any(b.get("desc") == "rep_test" and b.get("total") == 2 for b in bars)
    for k in ("part_bacc_rep", "part_bacc_pair", "part_bacc_rep_macro", "region_f1_const_best",
              "n_distinct_rep_text", "n_distinct_rep_regions"):
        assert k in summ, k


def test_part_region_diagnostics_constant_predictor_is_chance():
    """Bộ đoán tập vùng hằng số: Region-F1 có thể cao nhưng bACC theo vùng = 0.5 (hoặc NaN khi thiếu lớp)."""
    import math as _m
    from mllm.eval_mllm import part_region_diagnostics

    gts = [frozenset(x) for x in (("mouth", "nose", "skin"), ("eyes", "skin"), ("skin",), ("eyes", "mouth", "skin"))]
    const = frozenset({"mouth", "nose", "skin"})
    d = part_region_diagnostics([const] * 4, gts, [frozenset()] * 4, ["t"] * 4)
    for r, v in d["part_bacc_rep"].items():
        assert _m.isnan(v) or abs(v - 0.5) < 1e-9, (r, v)
    assert d["n_distinct_rep_text"] == 1 and d["n_distinct_rep_regions"] == 1
    assert d["region_f1_const_best"] >= 0.7
    # Dự đoán đúng GT -> bACC = 1 ở mọi vùng có đủ 2 lớp
    d2 = part_region_diagnostics(gts, gts, [frozenset()] * 4, ["a", "b", "c", "d"])
    assert all(_m.isnan(v) or v == 1.0 for v in d2["part_bacc_rep"].values())
    assert d2["part_bacc_rep_macro"] == 1.0


def test_cli_no_progress_flag(monkeypatch):
    from ffd import progress
    from mllm import cli

    seen = {}
    monkeypatch.setattr(cli, "_cmd_eval", lambda a: seen.setdefault("enabled", progress.ENABLED))
    monkeypatch.setattr(progress, "ENABLED", True)
    cli.main(["eval", "--run", "x", "--no-progress"])
    assert seen["enabled"] is False


# ---------------------------------------------------------------- HF cache trong working directory
def _hf_env_after_import(env_overrides):
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in ("HF_HOME", "HF_HUB_CACHE")}
    env.update(env_overrides)
    code = (
        "import mllm, os, huggingface_hub.constants as c;"
        "print(os.environ.get('HF_HOME'));print(c.HF_HUB_CACHE)"
    )
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=True)
    return out.stdout.strip().splitlines(), root


def test_import_mllm_defaults_hf_home_to_detector_hf_cache():
    (hf_home, hub_cache), root = _hf_env_after_import({})
    assert Path(hf_home) == root / "hf_cache"
    assert Path(hub_cache) == root / "hf_cache" / "hub"


def test_import_mllm_respects_user_hf_home(tmp_path):
    (hf_home, _), _ = _hf_env_after_import({"HF_HOME": str(tmp_path)})
    assert Path(hf_home) == tmp_path


@pytest.mark.parametrize("entry", ["mllm.cli", "ffd.cli", "ffd"])
def test_entrypoints_put_hf_cache_in_detector(entry):
    """`python -m mllm.cli` / `python -m ffd.cli` (specialist CLIP): trọng số HF mặc định nằm trong
    <detector>/hf_cache; cache torch.compile giữ mặc định của PyTorch (không bị đặt lại)."""
    import os
    import subprocess
    import sys

    keys = ("HF_HOME", "HF_HUB_CACHE", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
    env = {k: v for k, v in os.environ.items() if k not in keys}
    code = (
        f"import {entry}, os, huggingface_hub.constants as c, transformers;"
        "print(c.HF_HUB_CACHE);print(os.environ.get('TORCHINDUCTOR_CACHE_DIR'));"
        "print(os.environ.get('TRITON_CACHE_DIR'))"
    )
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=True)
    hub, ind, tri = out.stdout.strip().splitlines()
    assert Path(hub) == root / "hf_cache" / "hub"
    assert ind == "None" and tri == "None"



# ------------------------------------------------------------------ v2 Architecture Tests (15/12/2026)
def test_dual_resolution_transform_sync():
    from mllm.data import dual_eval_transform, dual_train_transform

    img = np.random.randint(0, 256, (600, 540, 3), dtype=np.uint8)
    x_s1, x_v1 = dual_train_transform(img, np.random.default_rng(7), 0.5, 95, strong=True, vlm_size=512)
    x_s2, x_v2 = dual_train_transform(img, np.random.default_rng(7), 0.5, 95, strong=True, vlm_size=512)
    assert x_s1.shape == (3, 224, 224) and x_v1.shape == (3, 512, 512)
    assert torch.equal(x_s1, x_s2) and torch.equal(x_v1, x_v2)
    assert x_v1.min() >= 0.0 and x_v1.max() <= 1.0

    es, ev = dual_eval_transform(img, vlm_size=512)
    assert es.shape == (3, 224, 224) and ev.shape == (3, 512, 512)


def test_dual_train_transform_spec_matches_ffd():
    """Nhánh specialist trùng từng bit với `train_transform` của ffd và rng tiêu thụ y hệt (cả strong lẫn JPEG)."""
    from ffd.data.transforms import train_transform
    from mllm.data import dual_train_transform

    img = np.random.default_rng(0).integers(0, 256, (600, 540, 3), dtype=np.uint8)
    for strong in (True, False):
        for seed in range(40):
            r1, r2 = np.random.default_rng(seed), np.random.default_rng(seed)
            x_ffd, _, _ = train_transform(img, r1, 0.5, 75, strong=strong)
            x_spec, x_vlm = dual_train_transform(img, r2, 0.5, 75, strong=strong, vlm_size=512)
            assert torch.equal(x_ffd, x_spec), (strong, seed)
            assert r1.random() == r2.random(), (strong, seed)
            assert x_vlm.shape == (3, 512, 512)


def test_dual_train_transform_vlm_is_direct_resize_and_same_flip():
    """Không augment: x_vlm = resize thẳng từ crop gốc (không qua 224); flip đồng bộ giữa hai nhánh."""
    from ffd.data.transforms import SIZE, to_size
    from mllm.data import _to_rgb_tensor_any, dual_train_transform

    img = np.random.default_rng(1).integers(0, 256, (600, 540, 3), dtype=np.uint8)
    seen = set()
    for seed in range(20):
        x_spec, x_vlm = dual_train_transform(img, np.random.default_rng(seed), 0.0, 75, strong=False, vlm_size=512)
        direct_v = _to_rgb_tensor_any(to_size(img, 512))
        direct_s = _to_rgb_tensor_any(to_size(img, SIZE))
        flip_v = torch.equal(x_vlm, direct_v.flip(-1))
        flip_s = torch.equal(x_spec, direct_s.flip(-1))
        assert flip_v or torch.equal(x_vlm, direct_v)
        assert flip_s or torch.equal(x_spec, direct_s)
        assert flip_v == flip_s
        seen.add(flip_v)
    assert seen == {True, False}


def test_specialist_tap_layers_and_projector_v2(tiny, tmp_path):
    from ffd.config import TrainConfig
    from ffd.model import Detector
    from mllm.projector import ForensicProjector
    from mllm.specialist import FrozenSpecialist

    det = Detector(TrainConfig(data_root=tmp_path, lora_r=4, lora_alpha=8), vision_config=tiny["vision_config"])
    spec = FrozenSpecialist(detector=det, tap_layers=(12, 18, 24))
    assert spec.tap_layers == (12, 18, 24)
    assert all(not p.requires_grad for p in spec.parameters())

    x = torch.rand(2, 3, 224, 224)
    sp = spec(x)
    assert sp["patch_layers"] is not None and len(sp["patch_layers"]) == 3
    assert all(p.shape == (2, 256, spec.dim) for p in sp["patch_layers"])

    proj = ForensicProjector(
        in_dim=spec.dim, llm_dim=64, grid=spec.grid, downsample=False,
        n_layers=3, layer_scale=True, init_scale=0.1,
    )
    assert proj.n_tokens == 259 and proj.n_spatial == 256
    assert torch.allclose(proj.layer_logits, torch.tensor([0.0, 0.0, 2.0]))
    assert torch.allclose(proj.spatial_scale, torch.full((1, 1, 64), 0.1))

    h = proj(sp["cls"], sp["patch_last"], patch_layers=sp["patch_layers"])
    assert h.shape == (2, 259, 64)
    g3, sn = ForensicProjector.split_tokens(h)
    assert g3.shape == (2, 3, 64) and sn.shape == (2, 256, 64)


@pytest.mark.parametrize("model_type", QWEN_TYPES)
def test_interleave_mrope_positions_and_deepstack(tiny, tmp_path, model_type):
    from mllm.backbones import unwrap_base
    from mllm.model import RATIONALE_PROMPTS

    model, _, _ = _make_tiny_mllm(tiny, tmp_path, model_type=model_type, fusion_mode="interleave")
    b = model.build_direct_batch(2, torch.device("cpu"))
    ids = b["input_ids"][0].tolist()
    img_id = model.adapter.image_token_id
    fp_id = model.forensic_pad_id

    # Khối ảnh xen kẽ gồm 256 cặp [img_id, fp_id] liên tiếp + 2 fp ở đầu + 1 fp ở cuối
    assert ids.count(img_id) == 256 and ids.count(fp_id) == 259
    first_img = ids.index(img_id)
    for k in range(256):
        assert ids[first_img + 2 * k] == img_id and ids[first_img + 2 * k + 1] == fp_id
    # mm_token_type_ids chỉ đánh dấu image_token_id
    assert int((b["mm_token_type_ids"] != 0).sum()) == 2 * 256
    assert (b["mm_token_type_ids"][b["input_ids"] == fp_id] == 0).all()

    # Kiểm chứng tọa độ 3D M-RoPE qua interleaved_rope_context
    grid = torch.tensor([[1, 32, 32], [1, 32, 32]], dtype=torch.long)
    with model.adapter.interleaved_rope_context(model.vlm, fp_id):
        pos_ids, deltas = unwrap_base(model.vlm).model.get_rope_index(
            b["input_ids"], mm_token_type_ids=b["mm_token_type_ids"],
            image_grid_thw=grid, attention_mask=b["attention_mask"],
        )
    assert pos_ids.shape == (3, 2, b["input_ids"].shape[1]) and deltas.shape == (2, 1)
    # Tọa độ (h, w) của img(0,0) và fp(0,0) phải giống hệt nhau, còn trục t chênh nhau đúng 1
    p_im0 = pos_ids[:, 0, first_img]
    p_fp0 = pos_ids[:, 0, first_img + 1]
    assert int(p_fp0[0] - p_im0[0]) == 1
    assert torch.equal(p_im0[1:], p_fp0[1:])

    model.eval()
    x = torch.rand(2, 3, 224, 224)
    kw = dict(num_return_sequences=1, do_sample=False, max_new_tokens=4)
    both = model.generate_rationale(x, [RATIONALE_PROMPTS[0]] * 2, **kw)["texts"]
    one = [model.generate_rationale(x[i:i + 1], [RATIONALE_PROMPTS[0]], **kw)["texts"][0] for i in range(2)]
    assert both == one


def test_residual_fusion_mode(tiny, tmp_path):
    from mllm.model import RATIONALE_PROMPTS

    model, _, _ = _make_tiny_mllm(tiny, tmp_path, model_type="qwen3_vl", fusion_mode="residual")
    assert model.n_forensic_tokens == 3
    b = model.build_direct_batch(2, torch.device("cpu"))
    assert int((b["input_ids"][0] == model.forensic_pad_id).sum()) == 3
    assert int((b["input_ids"][0] == model.adapter.image_token_id).sum()) == 256

    model.eval()
    x = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        z1 = model.forward_direct_logit(x)["logit"].clone()
        model.projector.spatial_scale.fill_(3.0)
        z2 = model.forward_direct_logit(x)["logit"].clone()
    assert (z1 - z2).abs().max() > 0

    model.train()
    out = model.forward_direct_logit(x)
    out["logit"].sum().backward()
    assert model.projector.spatial_scale.grad is not None and model.projector.spatial_scale.grad.abs().sum() > 0

    roll = model.generate_rationale(x, [RATIONALE_PROMPTS[0]], num_return_sequences=1, do_sample=False, max_new_tokens=4)
    assert len(roll["texts"]) == 1


def test_vision_lora_last_k_and_frozen_merger(tiny, tmp_path):
    from mllm.backbones import unwrap_base

    # tiny qwen3_vl có 2 vision blocks (0, 1) -> last_k=1 chỉ mở LoRA ở blocks.1, giữ blocks.0 và merger đóng băng
    model, _, _ = _make_tiny_mllm(
        tiny, tmp_path, model_type="qwen3_vl", fusion_mode="interleave",
        vision_lora_targets=("qkv", "proj"), vision_lora_last_k=1, dual_adapter=True,
    )
    assert model.has_vision_lora
    model.set_active_adapter("det")
    model.train()
    vis_trainable = [n for n, p in model.vlm.named_parameters() if p.requires_grad and "visual" in n]
    assert vis_trainable
    assert all("blocks.1." in n for n in vis_trainable)
    assert not any("blocks.0." in n or "merger" in n for n in vis_trainable)

    vis = unwrap_base(model.vlm).model.visual
    assert not vis.blocks[0].training and vis.blocks[1].training
    assert not vis.merger.training

    # Khi chuyển sang "explain", mọi vision LoRA và projector phải đóng băng hoàn toàn
    model.set_active_adapter("explain")
    assert not any(p.requires_grad for n, p in model.vlm.named_parameters() if "visual" in n)
    assert not any(p.requires_grad for p in model.projector.parameters())


def test_direct_part_probing_prefix_cache_and_detached_grad_exact(tiny, tmp_path):
    from mllm.data import compute_intra_rep_part_weights
    from mllm.model import DIRECT_PROMPT, PART_PROMPTS
    from mllm.rewards import VALID_REGIONS
    import pandas as pd

    torch.manual_seed(11)
    model, _, _ = _make_tiny_mllm(
        tiny, tmp_path, model_type="qwen3_vl", fusion_mode="interleave",
        vision_lora_targets=("qkv", "proj"), vision_lora_last_k=1, grad_checkpointing=False,
    )
    x = torch.rand(3, 3, 224, 224)
    xv = torch.rand(3, 3, 512, 512)

    # 1) Prefix KV-cache khớp exact với full-sequence forward
    model.eval()
    with torch.no_grad():
        fast = model.forward_direct_parts(x, x_vlm=xv, use_prefix_cache=True)
        slow = model.forward_direct_parts(x, x_vlm=xv, use_prefix_cache=False)
    assert torch.allclose(fast["logit"], slow["logit"], atol=1e-4)
    assert torch.allclose(fast["part_logits"], slow["part_logits"], atol=1e-4)

    # 2) Detached-leaf backward khớp exact với naive joint backward (gồm cả MIL max-part trên raw fake)
    y_soft = torch.tensor([0.0, 0.9, 1.0])
    y_hard = torch.tensor([0, 1, 1], dtype=torch.long)
    part_t = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],  # real
        [0.9, 0.0, 0.9, 0.0],  # rep (eyes+mouth)
        [0.0, 0.0, 0.0, 0.0],  # raw fake (has_part_gt=False -> MIL)
    ])
    has_pgt = torch.tensor([True, True, False])
    is_rep = torch.tensor([False, True, False])
    w_pos, w_neg, w_real = compute_intra_rep_part_weights(pd.DataFrame({"source": ["rep"], "regions": ["mouth+skin"]}))

    model.set_active_adapter("det")
    model.train()
    model.zero_grad(set_to_none=True)
    model.backward_direct_parts_detached(
        x, y_soft, y_hard, part_t, has_pgt, w_pos, w_neg,
        is_rep=is_rep, w_real=w_real, x_vlm=xv, loss_scale=1.0,
    )
    grads_det = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}

    # Naive joint backward
    model.zero_grad(set_to_none=True)
    og = model.forward_direct_logit(x, x_vlm=xv, prompt=DIRECT_PROMPT)
    loss_naive = (
        torch.nn.functional.binary_cross_entropy_with_logits(og["logit"], y_soft)
        + model.cfg.s1_vocab_ce_weight * torch.nn.functional.cross_entropy(
            og["last_logits"], torch.where(y_hard == 1, model.yes_id, model.no_id)
        )
    )
    z_parts = torch.stack([model.forward_direct_logit(x, x_vlm=xv, prompt=PART_PROMPTS[r])["logit"] for r in VALID_REGIONS], dim=1)
    denom_gt = 0.75 * float(x.shape[0])
    is_rep_gt = is_rep[has_pgt]
    for j in range(4):
        w_rep_j = torch.where(part_t[has_pgt, j] > 0.5, w_pos[j], w_neg[j])
        w_j = torch.where(is_rep_gt, w_rep_j, torch.full_like(part_t[has_pgt, j], w_real))
        loss_naive = loss_naive + (model.cfg.s1_part_loss_weight / 4.0) * (
            torch.nn.functional.binary_cross_entropy_with_logits(
                z_parts[has_pgt, j], part_t[has_pgt, j], weight=w_j, reduction="sum"
            ) / denom_gt
        )
    rf_mask = (~has_pgt) & (y_hard == 1)
    denom_rf = 0.25 * float(x.shape[0])
    loss_naive = loss_naive + model.cfg.s1_mil_loss_weight * (
        torch.nn.functional.binary_cross_entropy_with_logits(
            z_parts[rf_mask].max(dim=1).values, torch.ones(int(rf_mask.sum())), reduction="sum"
        ) / denom_rf
    )
    loss_naive.backward()
    grads_ref = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}

    assert set(grads_det) == set(grads_ref)
    for k in grads_ref:
        assert torch.allclose(grads_det[k], grads_ref[k], atol=1e-4), (k, (grads_det[k] - grads_ref[k]).abs().max().item())


def test_intra_rep_part_weights_balance_skewed_regions():
    import pandas as pd
    from mllm.data import compute_intra_rep_part_weights

    # skin 95% pos, eyes 5% pos -> với w_real=0.375, cân bằng (pos=0.50, rep_neg=0.25, real_neg=0.25)
    rows = [{"source": "rep", "regions": "skin" if i < 95 else "eyes"} for i in range(100)]
    w_pos, w_neg, w_real = compute_intra_rep_part_weights(pd.DataFrame(rows), clip=(0.25, 4.0))
    assert w_real == pytest.approx(0.375)
    # skin (idx 3): p=0.95 -> w_pos = 1.5/0.95, w_neg = 0.75/0.05 -> 4.0
    assert w_pos[3] == pytest.approx(1.5 / 0.95, rel=1e-4) and w_neg[3] == pytest.approx(4.0)
    # eyes (idx 0): p=0.05 -> w_pos = 1.5/0.05 -> 4.0, w_neg = 0.75/0.95
    assert w_pos[0] == pytest.approx(4.0) and w_neg[0] == pytest.approx(0.75 / 0.95, rel=1e-4)


def test_part_bce_weighting_separates_real_and_rep_and_batch_invariant(tiny, tmp_path):
    """Kiểm `real` nhận w_real=0.375 và tổng gradient Part-BCE + MIL bất biến giữa bs=1, bs=2 và bs=4."""
    import pandas as pd
    from mllm.data import compute_intra_rep_part_weights

    torch.manual_seed(17)
    model, _, _ = _make_tiny_mllm(tiny, tmp_path, grad_checkpointing=False)
    model.set_active_adapter("det")
    model.train()

    rows = [{"source": "rep", "regions": "skin" if i < 95 else "eyes"} for i in range(100)]
    w_pos, w_neg, w_real = compute_intra_rep_part_weights(pd.DataFrame(rows), clip=(0.25, 4.0))

    # Kiểm riêng 1 mẫu real có y_soft=0 và target skin=0: gradient Part-BCE dùng w_real=0.375 thay vì w_neg[3]=4.0
    x1 = torch.rand(1, 3, 224, 224)
    xv1 = torch.rand(1, 3, 512, 512)
    model.zero_grad(set_to_none=True)
    r_real = model.backward_direct_parts_detached(
        x1, torch.tensor([0.0]), torch.tensor([0], dtype=torch.long),
        torch.zeros((1, 4)), torch.tensor([True]), w_pos, w_neg,
        is_rep=torch.tensor([False]), w_real=w_real, x_vlm=xv1, loss_scale=1.0,
    )
    model.zero_grad(set_to_none=True)
    r_wrong = model.backward_direct_parts_detached(
        x1, torch.tensor([0.0]), torch.tensor([0], dtype=torch.long),
        torch.zeros((1, 4)), torch.tensor([True]), w_pos, w_neg,
        is_rep=torch.tensor([False]), w_real=float(w_neg[3]), x_vlm=xv1, loss_scale=1.0,
    )
    assert r_real["part_bce"] == pytest.approx(r_wrong["part_bce"] * (0.375 / 4.0), rel=1e-4)

    x4 = torch.rand(4, 3, 224, 224)
    xv4 = torch.rand(4, 3, 512, 512)
    y_soft4 = torch.tensor([0.0, 1.0, 0.0, 0.9])
    y_hard4 = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    part_t4 = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],  # real
        [0.0, 0.0, 0.0, 0.0],  # fake (has_part_gt=False -> MIL)
        [0.0, 0.0, 0.0, 0.0],  # real
        [0.0, 0.0, 0.0, 0.9],  # rep (skin)
    ])
    has_pgt4 = torch.tensor([True, False, True, True])
    is_rep4 = torch.tensor([False, False, False, True])

    model.zero_grad(set_to_none=True)
    res4 = model.backward_direct_parts_detached(
        x4, y_soft4, y_hard4, part_t4, has_pgt4, w_pos, w_neg,
        is_rep=is_rep4, w_real=w_real, x_vlm=xv4, loss_scale=1.0,
    )
    grads4 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Chạy 2 micro-batch bs=2 với loss_scale=0.5 -> phải khớp exact bs=4
    model.zero_grad(set_to_none=True)
    r2_a = model.backward_direct_parts_detached(
        x4[:2], y_soft4[:2], y_hard4[:2], part_t4[:2], has_pgt4[:2], w_pos, w_neg,
        is_rep=is_rep4[:2], w_real=w_real, x_vlm=xv4[:2], loss_scale=0.5,
    )
    r2_b = model.backward_direct_parts_detached(
        x4[2:], y_soft4[2:], y_hard4[2:], part_t4[2:], has_pgt4[2:], w_pos, w_neg,
        is_rep=is_rep4[2:], w_real=w_real, x_vlm=xv4[2:], loss_scale=0.5,
    )
    grads2 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Chạy 4 micro-batch bs=1 với loss_scale=0.25 -> phải khớp exact bs=4 (gồm cả MIL ở lượt [fake])
    model.zero_grad(set_to_none=True)
    r1_list = [
        model.backward_direct_parts_detached(
            x4[i:i + 1], y_soft4[i:i + 1], y_hard4[i:i + 1], part_t4[i:i + 1], has_pgt4[i:i + 1],
            w_pos, w_neg, is_rep=is_rep4[i:i + 1], w_real=w_real, x_vlm=xv4[i:i + 1], loss_scale=0.25,
        )
        for i in range(4)
    ]
    grads1 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    assert 0.5 * (r2_a["part_bce_norm"] + r2_b["part_bce_norm"]) == pytest.approx(res4["part_bce_norm"], rel=1e-4)
    assert 0.5 * (r2_a["mil_bce_norm"] + r2_b["mil_bce_norm"]) == pytest.approx(res4["mil_bce_norm"], rel=1e-4)
    assert 0.25 * sum(r["part_bce_norm"] for r in r1_list) == pytest.approx(res4["part_bce_norm"], rel=1e-4)
    assert 0.25 * sum(r["mil_bce_norm"] for r in r1_list) == pytest.approx(res4["mil_bce_norm"], rel=1e-4)
    # Log là BCE trung bình thật: ở bs=1, bước raw fake log = norm * (0.25 * b / n_mil) = norm * 0.25 (không bị ×4),
    # các bước không có raw fake log 0 và n_mil = 0.
    assert r1_list[1]["n_mil"] == 1 and r1_list[1]["mil_bce"] == pytest.approx(r1_list[1]["mil_bce_norm"] * 0.25, rel=1e-4)
    assert all(r1_list[i]["n_mil"] == 0 and r1_list[i]["mil_bce"] == 0.0 for i in (0, 2, 3))
    assert res4["n_mil"] == 1 and res4["n_part"] == 3
    for k in grads4:
        assert torch.allclose(grads4[k], grads2[k], atol=1e-4)
        assert torch.allclose(grads4[k], grads1[k], atol=1e-4)


def test_vision_lora_shared_and_frozen_under_explain_adapter(tiny, tmp_path):
    """Khi chuyển sang `"explain"`, nhánh Vision vẫn dùng Vision LoRA `"det"` đã học (không rơi về base) nhưng đóng băng 100%."""
    torch.manual_seed(23)
    model, _, _ = _make_tiny_mllm(
        tiny, tmp_path, model_type="qwen3_vl", fusion_mode="interleave",
        vision_lora_targets=("qkv", "proj"), vision_lora_last_k=1, dual_adapter=True,
    )
    with torch.no_grad():
        for n, p in model.vlm.named_parameters():
            if model.adapter.is_vision_param_name(n) and "lora_B" in n:
                p.fill_(0.25)

    xv = torch.rand(1, 3, 512, 512)
    model.eval()
    with torch.no_grad():
        model.set_active_adapter("det")
        f_det = model.adapter.encode_vision_features(model.vlm, model.adapter.prepare_vision_inputs(xv))["image"].pooler_output[0].clone()
        model.set_active_adapter("explain")
        f_exp = model.adapter.encode_vision_features(model.vlm, model.adapter.prepare_vision_inputs(xv))["image"].pooler_output[0].clone()

    assert torch.allclose(f_det, f_exp, atol=1e-6)
    assert not any(p.requires_grad for n, p in model.vlm.named_parameters() if model.adapter.is_vision_param_name(n))
    model.train()
    assert not any(p.requires_grad for n, p in model.vlm.named_parameters() if model.adapter.is_vision_param_name(n))
    assert any(p.requires_grad for n, p in model.vlm.named_parameters() if ".explain." in n and "lora_" in n)

    # Roundtrip save/load khi đang đứng ở "explain" (per-module active adapter hỗn hợp; chung seed tạo base VLM giống nhau)
    ck = tmp_path / "ckpt_exp"
    model.save_trainable(ck)
    torch.manual_seed(23)
    model2, _, _ = _make_tiny_mllm(
        tiny, tmp_path / "m2", model_type="qwen3_vl", fusion_mode="interleave",
        vision_lora_targets=("qkv", "proj"), vision_lora_last_k=1, dual_adapter=True,
    )
    model2.load_trainable(ck)
    model2.eval()
    with torch.no_grad():
        model2.set_active_adapter("det")
        f2_det = model2.adapter.encode_vision_features(model2.vlm, model2.adapter.prepare_vision_inputs(xv))["image"].pooler_output[0]
    assert torch.allclose(f_det, f2_det, atol=1e-6)


def test_grad_checkpointing_detached_parts_and_phase1w_flows_grads(tiny, tmp_path):
    """Kiểm tra `grad_checkpointing=True` chảy gradient chuẩn về `projector`, `vision_lora`, `llm_lora` và Pha 1w."""
    import pandas as pd
    from mllm.data import compute_intra_rep_part_weights

    torch.manual_seed(29)
    model, _, _ = _make_tiny_mllm(
        tiny, tmp_path, model_type="qwen3_vl", fusion_mode="interleave",
        vision_lora_targets=("qkv", "proj"), vision_lora_last_k=1, grad_checkpointing=True,
    )
    x = torch.rand(2, 3, 224, 224)
    xv = torch.rand(2, 3, 512, 512)
    y_soft = torch.tensor([0.0, 0.9])
    y_hard = torch.tensor([0, 1], dtype=torch.long)
    part_t = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.9, 0.0, 0.9, 0.0]])
    has_pgt = torch.tensor([True, True])
    is_rep = torch.tensor([False, True])
    w_pos, w_neg, w_real = compute_intra_rep_part_weights(pd.DataFrame({"source": ["rep"], "regions": ["eyes+mouth"]}))

    # Pha 1 joint
    model.set_active_adapter("det")
    model.train()
    model.zero_grad(set_to_none=True)
    model.backward_direct_parts_detached(
        x, y_soft, y_hard, part_t, has_pgt, w_pos, w_neg,
        is_rep=is_rep, w_real=w_real, x_vlm=xv, loss_scale=1.0,
    )
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.projector.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for n, p in model.vlm.named_parameters() if model.adapter.is_vision_param_name(n)
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for n, p in model.vlm.named_parameters() if not model.adapter.is_vision_param_name(n) and p.requires_grad
    )

    # Pha 1w: đóng băng toàn bộ VLM, chỉ mở ForensicProjector
    for _, p in model.vlm.named_parameters():
        p.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    model.backward_direct_parts_detached(
        x, y_soft, y_hard, part_t, has_pgt, w_pos, w_neg,
        is_rep=is_rep, w_real=w_real, x_vlm=xv, loss_scale=1.0,
    )
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.projector.parameters())


def test_eval_rep_test_c1_and_c2_stage1_vs_stage2(tiny, tmp_path):
    """Stage 1 `--rep-test` chỉ chạy C1 (`rep_test_part_probing`); Stage 2 chạy cả C1 lẫn C2 (`rep_test_rationale`)."""
    import pandas as pd
    from synth_ffpp import make_data_root
    from mllm.eval_mllm import evaluate_mllm_run
    from mllm.train_stage1 import train_stage1
    from mllm.train_stage2_grpo import train_stage2_grpo

    droot = make_data_root(tmp_path / "dr", seed=3)
    raw = pd.read_parquet(droot / "ffpp" / "manifest_raw.parquet")
    real_test = raw[(raw.split == "test") & (raw.label == 0)].reset_index(drop=True)
    aug_tr = pd.read_parquet(droot / "ffpp" / "manifest_aug.parquet")
    aug_tr_rep = aug_tr[aug_tr.kind == "rep"].reset_index(drop=True)
    reg_cycle = ("eyes", "mouth+skin", "nose", "eyes+skin")
    rep_rows = []
    for idx, r in real_test.iloc[:4].iterrows():
        src_row = aug_tr_rep.iloc[idx % len(aug_tr_rep)].to_dict()
        src_row["tid"] = str(r["tid"])
        src_row["video_id"] = str(r["tid"])
        src_row["frame_idx"] = int(r["frame_idx"])
        src_row["regions"] = reg_cycle[idx % len(reg_cycle)]
        src_row["kind"] = "rep"
        src_row["label"] = 1
        rep_rows.append(src_row)
    pd.DataFrame(rep_rows).to_parquet(droot / "ffpp" / "manifest_aug_test.parquet", index=False)

    model, base_cfg, _ = _make_tiny_mllm(tiny, tmp_path / "m", use_specialist=True, vlm_native_resize=True)
    s1_cfg = base_cfg.__class__(
        **{
            **base_cfg.__dict__,
            "data_root": droot,
            "run_name": "s1_rep",
            "frames_per_video": 2,
            "batch_size": 2,
            "grad_accum": 1,
            "projector_warmup_steps": 1,
            "s1_epochs": 1,
            "val_max_frames": 8,
            "eval_batch_size": 4,
        }
    )
    s1_dir = train_stage1(s1_cfg, force=True, allow_cpu=True, device="cpu", model=model, max_opt_steps=1)
    assert not (s1_dir / "best" / "lora_adapter" / "explain").exists()

    # Eval Stage 1 (truyền tiny model để không tải HF, nhưng avail_adapters đọc từ đĩa best/lora_adapter)
    r1_path = evaluate_mllm_run(
        s1_dir, data_root=droot, datasets=("val",), eval_rep_test=True,
        max_rep_pairs=4, device="cpu", batch_size=4, bootstrap_n=10, model=model,
    )
    r1 = json.loads(r1_path.read_text(encoding="utf-8"))
    assert "rep_test_part_probing" in r1
    assert "rep_test_rationale" not in r1
    for k in ("part_auc_rep_macro", "part_bacc_rep_macro", "region_f1", "ur_hr_rep", "cff"):
        assert k in r1["rep_test_part_probing"], k

    # Stage 2 -> Eval chạy C1 + C2
    s2_cfg = s1_cfg.__class__(
        **{
            **s1_cfg.__dict__,
            "run_name": "s2_rep",
            "init_from": s1_dir,
            "s2_warmup_steps": 1,
            "grpo_steps": 1,
            "grpo_grad_accum": 1,
            "grpo_group_size": 2,
            "grpo_max_new_tokens": 4,
            "grpo_eval_every": 1,
        }
    )
    s2_dir = train_stage2_grpo(s2_cfg, force=True, allow_cpu=True, device="cpu", model=model)
    r2_path = evaluate_mllm_run(
        s2_dir, data_root=droot, datasets=("val",), eval_rep_test=True,
        max_rep_pairs=4, device="cpu", batch_size=4, bootstrap_n=10, model=model,
    )
    r2 = json.loads(r2_path.read_text(encoding="utf-8"))
    assert "rep_test_part_probing" in r2 and "rep_test_rationale" in r2


def test_causal_deletion_each_branch_at_own_resolution():
    """Xoá vùng trực tiếp trên ảnh VLM gốc (không resample 224 -> VLM): ngoài vùng xoá, x_vlm giữ nguyên từng pixel."""
    from types import SimpleNamespace

    import cv2

    from mllm.eval_mllm import causal_deletion_faithfulness

    calls = []

    class _Stub:
        cfg = SimpleNamespace(dual_adapter=False, part_conditioned_rationale=False, use_part_probing=False)
        training, active_adapter, vlm = False, "default", SimpleNamespace()

        def eval(self):
            return self

        def train(self, mode=True):
            return self

        def forward_direct_logit(self, x, x_vlm=None):
            calls.append((x.clone(), None if x_vlm is None else x_vlm.clone()))
            return {"logit": torch.zeros(len(x))}

        def generate_rationale(self, x, prompts, **kw):
            return {"texts": ["<think>t</think><regions>[mouth]</regions><answer>Yes</answer>"] * len(x)}

    imgs = torch.rand(1, 3, 224, 224)
    imgs_vlm = torch.rand(1, 3, 512, 512)
    m = np.zeros((224, 224), dtype=bool)
    m[150:200, 60:160] = True
    out = causal_deletion_faithfulness(_Stub(), imgs, [{"mouth": m}], images_vlm=imgs_vlm, max_new_tokens=4)
    assert out["n_evaluated"] == 1
    x_c, v_c = calls[1]  # calls[0] = base, calls[1] = cited, calls[2] = random
    assert v_c.shape == (1, 3, 512, 512) and x_c.shape == (1, 3, 224, 224)
    mv = cv2.resize(m.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST).astype(bool)
    keep = torch.from_numpy(~mv)
    assert torch.equal(v_c[0][:, keep], imgs_vlm[0][:, keep])
    assert torch.equal(x_c[0][:, torch.from_numpy(~m)], imgs[0][:, torch.from_numpy(~m)])
    assert not torch.equal(v_c[0], imgs_vlm[0])


def test_param_groups_named_for_lr_logging(tiny, tmp_path):
    """Mỗi param group mang tên để train_log ghi LR theo tên, không theo vị trí."""
    model, _, _ = _make_tiny_mllm(tiny, tmp_path, model_type="qwen3_vl")
    names = [g["name"] for g in model.trainable_param_groups(1e-4, 1e-5, 0.0, lr_vision_lora=2e-5)]
    assert names[0] == "proj" and "llm_lora" in names and len(names) == len(set(names))
    assert [g["name"] for g in model.trainable_param_groups(1e-4, 1e-5, 0.0, projector_only=True)] == ["proj"]


def test_grpo_single_adapter_vision_lora_uses_grpo_lr(tiny, tmp_path, monkeypatch):
    """dual_adapter=False: optimizer GRPO đặt vision LoRA ở `grpo_lr_lora`, không lấy `lr_vision_lora` của Stage 1."""
    from synth_ffpp import make_data_root
    from mllm.train_stage1 import train_stage1
    from mllm.train_stage2_grpo import train_stage2_grpo

    droot = make_data_root(tmp_path / "dr", seed=5)
    model, base_cfg, _ = _make_tiny_mllm(
        tiny, tmp_path / "m", vision_lora_targets=("qkv", "proj"), vision_lora_last_k=1,
        dual_adapter=False, vlm_native_resize=True,
    )
    s1_cfg = base_cfg.__class__(**{
        **base_cfg.__dict__, "data_root": droot, "run_name": "s1_single", "frames_per_video": 2,
        "batch_size": 2, "grad_accum": 1, "projector_warmup_steps": 1, "s1_epochs": 1,
        "s1_format_warmup_steps": 0, "val_max_frames": 8, "eval_batch_size": 4, "lr_vision_lora": 3e-5,
    })
    s1_dir = train_stage1(s1_cfg, force=True, allow_cpu=True, device="cpu", model=model, max_opt_steps=1)

    seen: list[list[tuple[str, float]]] = []
    orig_adamw = torch.optim.AdamW

    def _rec_adamw(groups, **kw):
        opt = orig_adamw(groups, **kw)
        seen.append([(g.get("name"), float(g["lr"])) for g in opt.param_groups])
        return opt

    monkeypatch.setattr(torch.optim, "AdamW", _rec_adamw)
    s2_cfg = s1_cfg.__class__(**{
        **s1_cfg.__dict__, "run_name": "s2_single", "init_from": s1_dir, "grpo_steps": 1, "grpo_grad_accum": 1,
        "grpo_group_size": 2, "grpo_max_new_tokens": 4, "grpo_eval_every": 1,
        "grpo_lr_proj": 2e-5, "grpo_lr_lora": 7e-6,
    })
    train_stage2_grpo(s2_cfg, force=True, allow_cpu=True, device="cpu", model=model)
    grpo_groups = dict(seen[-1])
    assert grpo_groups["vis_lora"] == pytest.approx(7e-6)
    assert grpo_groups["llm_lora"] == pytest.approx(7e-6)


def test_pure_mllm_yaml_defaults_to_concat(tmp_path):
    """use_specialist=false không ghi fusion_mode -> concat; ghi rõ interleave vẫn bị từ chối."""
    from mllm.config import load_mllm_config

    base = Path(__file__).resolve().parents[1] / "configs" / "mllm" / "qwen3vl_4b_s1.yaml"
    txt = "\n".join(l for l in base.read_text(encoding="utf-8").splitlines() if not l.startswith("fusion_mode:"))
    p = tmp_path / "pure.yaml"
    p.write_text(txt, encoding="utf-8")
    assert load_mllm_config(p, {"use_specialist": False}).fusion_mode == "concat"
    assert load_mllm_config(p).fusion_mode == "interleave"
    with pytest.raises(ValueError):
        load_mllm_config(p, {"use_specialist": False, "fusion_mode": "interleave"})


def test_projector_single_tap_layer_is_used():
    """Một tap layer duy nhất: projector dùng đúng tầng đó, không rơi về patch_last."""
    from mllm.projector import ForensicProjector

    torch.manual_seed(0)
    proj = ForensicProjector(in_dim=8, llm_dim=16, grid=4, n_layers=1)
    cls, last, tap = torch.randn(1, 8), torch.randn(1, 16, 8), torch.randn(1, 16, 8)
    out_tap = proj(cls, last, None, [tap])
    assert not torch.allclose(out_tap, proj(cls, last, None, None))
    assert torch.allclose(out_tap, proj(cls, tap, None, None))


def test_spread_indices_cover_whole_set():
    from mllm.eval_mllm import _spread_indices

    sel = _spread_indices(1000, 128)
    assert len(sel) == 128 and sel[0] == 0 and sel[-1] == 999
    assert list(_spread_indices(10, None)) == list(range(10)) == list(_spread_indices(10, 50))


def test_part_probing_cff_requires_global_fake_decision():
    """CFF của C1 phải khớp C2: đầu global đoán sai Real (prob < 0.5) trên rep thì CFF = 0 dù part trúng đúng vùng."""
    from types import SimpleNamespace
    from mllm.eval_mllm import evaluate_part_probing

    class _StubModel(torch.nn.Module):
        def __init__(self, rep_global_logit: float):
            super().__init__()
            self._p = torch.nn.Parameter(torch.zeros(1))
            self.cfg = SimpleNamespace(dual_adapter=False)
            self.active_adapter = "det"
            self.vlm = SimpleNamespace()
            self.rep_global_logit = rep_global_logit

        def forward_direct_parts(self, x, *, x_vlm=None, use_prefix_cache=True):
            b = x.shape[0]
            # Quy ước trong test: ảnh có mean > 0.5 là rep, <= 0.5 là real
            is_rep = (x.mean(dim=(1, 2, 3)) > 0.5)
            z_g = torch.where(is_rep, torch.full((b,), self.rep_global_logit), torch.full((b,), -3.0))
            part_l = torch.full((b, 4), -3.0)
            part_l[is_rep, 2] = 3.0  # mouth = True
            return {"logit": z_g, "part_logits": part_l}

    pair_ds = [{
        "real_image": torch.zeros(3, 224, 224),
        "rep_image": torch.ones(3, 224, 224),
        "regions": "mouth",
        "tid": "001",
        "frame_idx": 0,
        "method": "DF",
    }]
    summ_miss, _ = evaluate_part_probing(_StubModel(rep_global_logit=-1.0), pair_ds, batch_size=2, device="cpu")
    assert summ_miss["cff"] == pytest.approx(0.0) and summ_miss["region_f1"] == pytest.approx(1.0)
    summ_hit, _ = evaluate_part_probing(_StubModel(rep_global_logit=2.0), pair_ds, batch_size=2, device="cpu")
    assert summ_hit["cff"] == pytest.approx(1.0)


@pytest.mark.parametrize("fusion_mode,bs_case", [
    ("interleave", "mix3"), ("interleave", "rawfake1"), ("interleave", "rep1"), ("residual", "mix3"),
])
def test_prefix_kv_train_matches_full_sequence_grads(tiny, tmp_path, fusion_mode, bs_case):
    """`s1_prefix_kv_train=True` (prefill prefix 1 lần, K/V leaves) cho gradient trùng cách cũ chạy full-sequence
    5-6 lần, và thực sự chỉ chạy phần đuôi ở các truy vấn (không âm thầm rơi về đường cũ)."""
    import dataclasses
    import pandas as pd
    from mllm.data import compute_intra_rep_part_weights

    torch.manual_seed(31)
    model, _, _ = _make_tiny_mllm(
        tiny, tmp_path, model_type="qwen3_vl", fusion_mode=fusion_mode,
        vision_lora_targets=("qkv", "proj"), vision_lora_last_k=1, grad_checkpointing=False,
    )
    with torch.no_grad():  # LoRA B != 0 để gradient của LoRA A và của prefix không tầm thường
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.05)
    cases = {
        "mix3": ([0.0, 0.9, 1.0], [0, 1, 1], [[0, 0, 0, 0], [0.9, 0, 0.9, 0], [0, 0, 0, 0]],
                 [True, True, False], [False, True, False]),
        "rawfake1": ([1.0], [1], [[0, 0, 0, 0]], [False], [False]),
        "rep1": ([0.9], [1], [[0, 0.9, 0, 0.9]], [True], [True]),
    }
    ys, yh, pt, hg, ir = cases[bs_case]
    b = len(ys)
    x, xv = torch.rand(b, 3, 224, 224), torch.rand(b, 3, 512, 512)
    args = (x, torch.tensor(ys), torch.tensor(yh, dtype=torch.long), torch.tensor(pt, dtype=torch.float32),
            torch.tensor(hg), )
    w_pos, w_neg, w_real = compute_intra_rep_part_weights(pd.DataFrame({"source": ["rep"], "regions": ["mouth+skin"]}))

    seq_lens: list[int] = []
    orig_forward = model.vlm.forward

    def spy(*a, **kw):
        ids = kw.get("input_ids")
        if ids is not None:
            seq_lens.append(int(ids.shape[1]))
        return orig_forward(*a, **kw)

    model.vlm.forward = spy

    def run(flag: bool):
        model.cfg = dataclasses.replace(model.cfg, s1_prefix_kv_train=flag)
        model.set_active_adapter("det")
        model.train()
        model.zero_grad(set_to_none=True)
        seq_lens.clear()
        res = model.backward_direct_parts_detached(
            *args, w_pos, w_neg, is_rep=torch.tensor(ir), w_real=w_real, x_vlm=xv, loss_scale=0.5,
        )
        g = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
        return res, g, list(seq_lens)

    res_old, g_old, lens_old = run(False)
    res_new, g_new, lens_new = run(True)

    # Đường mới: 1 lần prefill dài + các truy vấn chỉ có phần đuôi ngắn; cùng số truy vấn với đường cũ
    assert len(lens_new) == len(lens_old) + 1
    assert max(lens_new[1:]) < lens_new[0] < lens_old[0]
    for k in ("loss", "direct_bce", "part_bce", "mil_bce", "n_part", "n_mil"):
        assert res_new[k] == pytest.approx(res_old[k], abs=1e-5), k
    assert set(g_new) == set(g_old)
    assert any(".lora_" in n and "visual" not in n for n in g_new)
    assert any(n.startswith("projector") for n in g_new)
    for k in g_old:
        assert torch.allclose(g_new[k], g_old[k], atol=1e-5, rtol=1e-4), (k, (g_new[k] - g_old[k]).abs().max().item())


def test_prefix_kv_train_frozen_vlm_phase_and_fallbacks(tiny, tmp_path):
    """Pha 1w (VLM đóng băng, chỉ projector học) vẫn khớp; grad_checkpointing / qwen3_5 / no_grad rơi về đường cũ."""
    import dataclasses
    import pandas as pd
    from mllm.data import compute_intra_rep_part_weights

    torch.manual_seed(37)
    model, _, _ = _make_tiny_mllm(
        tiny, tmp_path, model_type="qwen3_vl", fusion_mode="interleave",
        vision_lora_targets=("qkv", "proj"), vision_lora_last_k=1,
    )
    for _, p in model.vlm.named_parameters():
        p.requires_grad_(False)
    x, xv = torch.rand(2, 3, 224, 224), torch.rand(2, 3, 512, 512)
    w_pos, w_neg, w_real = compute_intra_rep_part_weights(pd.DataFrame({"source": ["rep"], "regions": ["eyes"]}))
    kw = dict(is_rep=torch.tensor([False, False]), w_real=w_real, x_vlm=xv)
    a = (x, torch.tensor([0.0, 1.0]), torch.tensor([0, 1]), torch.zeros(2, 4), torch.tensor([True, False]), w_pos, w_neg)

    grads = []
    for flag in (False, True):
        model.cfg = dataclasses.replace(model.cfg, s1_prefix_kv_train=flag)
        model.train()
        model.zero_grad(set_to_none=True)
        model.backward_direct_parts_detached(*a, **kw)
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert set(grads[0]) == set(grads[1]) and all(n.startswith("projector") for n in grads[1])
    for k in grads[0]:
        assert torch.allclose(grads[0][k], grads[1][k], atol=1e-5, rtol=1e-4), k

    model.cfg = dataclasses.replace(model.cfg, s1_prefix_kv_train=True, grad_checkpointing=True)
    assert not model._prefix_kv_train_enabled({"image": None})
    model.cfg = dataclasses.replace(model.cfg, grad_checkpointing=False)
    assert model._prefix_kv_train_enabled({"image": None})
    assert not model._prefix_kv_train_enabled(None)
    with torch.no_grad():
        assert not model._prefix_kv_train_enabled({"image": None})

    m35, _, _ = _make_tiny_mllm(tiny, tmp_path / "q35", model_type="qwen3_5")
    assert not m35._prefix_kv_train_enabled({"image": None})


def test_s1_section_profiler_records_sections(tiny, tmp_path):
    """`_s1_prof` (smoke --profile) ghi đủ các đoạn ở cả hai đường; mặc định None không ghi gì."""
    import dataclasses
    import pandas as pd
    from mllm.data import compute_intra_rep_part_weights

    torch.manual_seed(41)
    model, _, _ = _make_tiny_mllm(tiny, tmp_path, model_type="qwen3_vl", fusion_mode="interleave",
                                  vision_lora_targets=("qkv", "proj"), vision_lora_last_k=1)
    w_pos, w_neg, w_real = compute_intra_rep_part_weights(pd.DataFrame({"source": ["rep"], "regions": ["eyes"]}))
    a = (torch.rand(2, 3, 224, 224), torch.tensor([0.0, 1.0]), torch.tensor([0, 1]), torch.zeros(2, 4),
         torch.tensor([True, False]), w_pos, w_neg)
    model.set_active_adapter("det")
    model.train()
    assert getattr(model, "_s1_prof", None) is None
    for flag in (True, False):
        model.cfg = dataclasses.replace(model.cfg, s1_prefix_kv_train=flag)
        model._s1_prof = {}
        model.backward_direct_parts_detached(*a, is_rep=torch.tensor([False, False]), w_real=w_real,
                                             x_vlm=torch.rand(2, 3, 512, 512))
        keys = set(model._s1_prof)
        base = {"specialist_proj_fwd", "vision_fwd", "llm_query_fwd", "llm_query_bwd", "vision_proj_bwd"}
        assert base <= keys
        assert ({"llm_prefix_fwd", "llm_prefix_bwd"} <= keys) == flag
    model._s1_prof = None


@pytest.mark.parametrize("q_batch", [1, 2, 3, 5])
@pytest.mark.parametrize("bs_case", ["mix3", "rawfake1", "real2"])
def test_prefix_kv_query_batch_matches_old_grads(tiny, tmp_path, q_batch, bs_case):
    """`s1_query_batch` gộp truy vấn đuôi (left-pad, MIL gộp khi đủ 4 part) cho gradient & log trùng đường cũ,
    và số lượt gọi VLM giảm đúng: 1 prefill + ceil(5 / q) (+ MIL riêng khi 4 part không cùng lượt)."""
    import dataclasses
    import math
    import pandas as pd
    from mllm.data import compute_intra_rep_part_weights

    torch.manual_seed(43)
    model, _, _ = _make_tiny_mllm(
        tiny, tmp_path, model_type="qwen3_vl", fusion_mode="interleave",
        vision_lora_targets=("qkv", "proj"), vision_lora_last_k=1,
    )
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.05)
    cases = {
        "mix3": ([0.0, 0.9, 1.0], [0, 1, 1], [[0, 0, 0, 0], [0.9, 0, 0.9, 0], [0, 0, 0, 0]],
                 [True, True, False], [False, True, False]),
        "rawfake1": ([1.0], [1], [[0, 0, 0, 0]], [False], [False]),
        "real2": ([0.0, 0.0], [0, 0], [[0, 0, 0, 0], [0, 0, 0, 0]], [True, True], [False, False]),
    }
    ys, yh, pt, hg, ir = cases[bs_case]
    b = len(ys)
    x, xv = torch.rand(b, 3, 224, 224), torch.rand(b, 3, 512, 512)
    w_pos, w_neg, w_real = compute_intra_rep_part_weights(pd.DataFrame({"source": ["rep"], "regions": ["mouth+skin"]}))
    a = (x, torch.tensor(ys), torch.tensor(yh, dtype=torch.long), torch.tensor(pt, dtype=torch.float32),
         torch.tensor(hg), w_pos, w_neg)

    n_calls = [0]
    orig_forward = model.vlm.forward

    def spy(*aa, **kw):
        n_calls[0] += 1
        return orig_forward(*aa, **kw)

    model.vlm.forward = spy

    def run(flag: bool, qb: int):
        model.cfg = dataclasses.replace(model.cfg, s1_prefix_kv_train=flag, s1_query_batch=qb)
        model.set_active_adapter("det")
        model.train()
        model.zero_grad(set_to_none=True)
        n_calls[0] = 0
        res = model.backward_direct_parts_detached(*a, is_rep=torch.tensor(ir), w_real=w_real, x_vlm=xv, loss_scale=0.7)
        g = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
        return res, g, n_calls[0]

    res_old, g_old, _ = run(False, 1)
    res_new, g_new, calls = run(True, q_batch)

    has_mil = any(h is False and y == 1 for h, y in zip(hg, yh))
    parts_same_chunk = (q_batch == 5)
    expect = 1 + math.ceil(5 / q_batch) + (1 if has_mil and not parts_same_chunk else 0)
    assert calls == expect, (calls, expect)
    for k in ("loss", "direct_bce", "part_bce", "mil_bce", "part_bce_norm", "mil_bce_norm", "n_part", "n_mil"):
        assert res_new[k] == pytest.approx(res_old[k], abs=1e-5), k
    assert set(g_new) == set(g_old)
    for k in g_old:
        assert torch.allclose(g_new[k], g_old[k], atol=1e-5, rtol=1e-4), (k, (g_new[k] - g_old[k]).abs().max().item())


def test_s1_query_batch_config_validation(tmp_path):
    from mllm.config import load_mllm_config

    base = Path(__file__).resolve().parents[1] / "configs" / "mllm" / "qwen3vl_4b_s1.yaml"
    assert load_mllm_config(base, {"s1_query_batch": 5}).s1_query_batch == 5
    with pytest.raises(ValueError):
        load_mllm_config(base, {"s1_query_batch": 0})


def test_defer_sync_returns_tensors_and_flags_nonfinite(tiny, tmp_path):
    import pandas as pd
    from mllm.data import compute_intra_rep_part_weights

    torch.manual_seed(47)
    model, _, _ = _make_tiny_mllm(tiny, tmp_path, model_type="qwen3_vl", fusion_mode="interleave")
    w_pos, w_neg, w_real = compute_intra_rep_part_weights(pd.DataFrame({"source": ["rep"], "regions": ["eyes"]}))
    x, xv = torch.rand(2, 3, 224, 224), torch.rand(2, 3, 512, 512)
    hg, yh = torch.tensor([True, False]), torch.tensor([0, 1])
    a = (x, torch.tensor([0.0, 1.0]), yh, torch.zeros(2, 4), hg, w_pos, w_neg)
    kw = dict(is_rep=torch.tensor([False, False]), w_real=w_real, x_vlm=xv, host_has_part_gt=hg, host_y_hard=yh)
    model.set_active_adapter("det")
    model.train()

    model.zero_grad(set_to_none=True)
    r_def = model.backward_direct_parts_detached(*a, defer_sync=True, **kw)
    model.zero_grad(set_to_none=True)
    r_now = model.backward_direct_parts_detached(*a, **kw)
    assert torch.is_tensor(r_def["loss"]) and bool(r_def["finite"])
    for k in ("loss", "direct_bce", "part_bce", "mil_bce"):
        assert float(r_def[k]) == pytest.approx(r_now[k], abs=1e-6)
    assert (r_def["n_part"], r_def["n_mil"]) == (1, 1)

    bad = (x, torch.tensor([float("nan"), 1.0]), *a[2:])
    model.zero_grad(set_to_none=True)
    assert not bool(model.backward_direct_parts_detached(*bad, defer_sync=True, **kw)["finite"])
    with pytest.raises(FloatingPointError):
        model.backward_direct_parts_detached(*bad, **kw)


@pytest.mark.parametrize("q_batch", [1, 5])
def test_s1_compile_decoder_layers_matches_eager_grads(tiny, tmp_path, q_batch):
    """`s1_compile=True` (dynamo, backend `aot_eager` trên CPU) cho gradient & log trùng eager; chỉ bật trong bước
    train Stage 1 (sau đó tầng decoder trở về eager)."""
    import dataclasses
    import pandas as pd
    import torch._dynamo
    from torch._dynamo.utils import counters
    from mllm.data import compute_intra_rep_part_weights

    torch.manual_seed(53)
    model, _, _ = _make_tiny_mllm(
        tiny, tmp_path, model_type="qwen3_vl", fusion_mode="interleave",
        vision_lora_targets=("qkv", "proj"), vision_lora_last_k=1,
    )
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.05)
    w_pos, w_neg, w_real = compute_intra_rep_part_weights(pd.DataFrame({"source": ["rep"], "regions": ["mouth+skin"]}))
    batches = [  # 2 micro-batch: có GT vùng, rồi raw fake (MIL)
        (torch.tensor([0.0, 0.9]), torch.tensor([0, 1]), torch.tensor([[0, 0, 0, 0], [0.9, 0, 0.9, 0.0]]),
         torch.tensor([True, True]), torch.tensor([False, True])),
        (torch.tensor([1.0, 1.0]), torch.tensor([1, 1]), torch.zeros(2, 4),
         torch.tensor([False, False]), torch.tensor([False, False])),
    ]
    x, xv = torch.rand(2, 3, 224, 224), torch.rand(2, 3, 512, 512)

    def run(compile_on: bool):
        model.cfg = dataclasses.replace(model.cfg, s1_query_batch=q_batch, s1_compile=compile_on,
                                        s1_compile_backend="aot_eager")
        model.set_active_adapter("det")
        model.train()
        model.zero_grad(set_to_none=True)
        logs = []
        for ys, yh, pt, hg, ir in batches:
            r = model.backward_direct_parts_detached(x, ys, yh, pt.float(), hg, w_pos, w_neg, is_rep=ir,
                                                     w_real=w_real, x_vlm=xv, host_has_part_gt=hg, host_y_hard=yh)
            logs.append(r)
        g = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
        return logs, g

    torch._dynamo.reset()
    counters.clear()
    logs_e, g_e = run(False)
    logs_c, g_c = run(True)
    print(f"\n[compile q={q_batch}] graph_breaks={sum(counters['graph_break'].values())} "
          f"unique_graphs={counters['stats'].get('unique_graphs', 0)} "
          f"breaks={dict(list(counters['graph_break'].items())[:5])}")
    for le, lc in zip(logs_e, logs_c):
        for k in ("loss", "direct_bce", "part_bce", "mil_bce"):
            assert lc[k] == pytest.approx(le[k], abs=1e-5), k
    assert set(g_c) == set(g_e)
    for k in g_e:
        assert torch.allclose(g_c[k], g_e[k], atol=1e-5, rtol=1e-4), (k, (g_c[k] - g_e[k]).abs().max().item())
    # Ra khỏi bước train: các tầng decoder trở về eager
    assert all(layer._compiled_call_impl is None for layer in model._llm_decoder_layers())
    torch._dynamo.reset()


def test_qwen3vl_2b_s1_matches_4b_except_backbone():
    """Pilot 2B chỉ khác bản 4B ở backbone/run_name và các nút tốc độ/VRAM (cùng batch hiệu dụng 32);
    config HF (nếu có trong cache) giữ lưới 16x16 @ 512px và `out_hidden_size` == hidden LLM (2048)."""
    import dataclasses
    from mllm.config import load_mllm_config

    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "mllm"
    c2 = load_mllm_config(cfg_dir / "qwen3vl_2b_s1.yaml")
    c4 = load_mllm_config(cfg_dir / "qwen3vl_4b_s1.yaml")
    d2, d4 = dataclasses.asdict(c2), dataclasses.asdict(c4)
    diff = {k for k in d2 if d2[k] != d4[k]}
    assert {"vlm_name", "run_name"} <= diff <= {"vlm_name", "run_name", "batch_size", "grad_accum", "s1_query_batch"}, diff
    assert c2.batch_size * c2.grad_accum == c4.batch_size * c4.grad_accum == 32

    transformers = pytest.importorskip("transformers")
    try:
        hf = transformers.AutoConfig.from_pretrained(c2.vlm_name, local_files_only=True)
    except OSError:
        pytest.skip("Qwen3-VL-2B config chưa có trong cache HF")
    t, v = hf.text_config, hf.vision_config
    assert t.hidden_size == 2048 and t.num_hidden_layers == 28
    assert v.out_hidden_size == t.hidden_size
    assert c2.vlm_image_size // (v.patch_size * v.spatial_merge_size) == 16


def test_qwen3vl_2b_s2_matches_4b_except_backbone():
    """Các YAML Stage 2 của 2B chỉ khác bản 4B tương ứng ở vlm_name, run_name, init_from (và nút VRAM grad_checkpointing)."""
    import dataclasses
    from mllm.config import load_mllm_config

    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "mllm"
    c1 = load_mllm_config(cfg_dir / "qwen3vl_2b_s1.yaml")
    for sfx in ("cf", "outcome"):
        c2 = load_mllm_config(cfg_dir / f"qwen3vl_2b_s2_{sfx}.yaml")
        c4 = load_mllm_config(cfg_dir / f"qwen3vl_4b_s2_{sfx}.yaml")
        d2, d4 = dataclasses.asdict(c2), dataclasses.asdict(c4)
        diff = {k for k in d2 if d2[k] != d4[k]}
        assert {"vlm_name", "run_name", "init_from"} <= diff <= {"vlm_name", "run_name", "init_from", "grad_checkpointing"}, (sfx, diff)
        assert c2.init_from == Path(f"checkpoints/mllm/qwen3vl_2b_s1_{MLLM_SPECIALIST}")
        assert c2.grad_checkpointing == c1.grad_checkpointing
