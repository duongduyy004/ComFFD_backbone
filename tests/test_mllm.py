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
                    use_mask_channel: bool = False, model_type: str = "qwen3_vl"):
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
        spec = FrozenSpecialist(detector=det, use_mask_channel=use_mask_channel)

    mcfg = MLLMConfig(
        data_root=tmp_path,
        specialist_run=tmp_path,
        ckpt_root=tmp_path / "mllm_ckpts",
        run_name="tiny_test",
        vlm_name="local-tiny-qwen",
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        freeze_vlm_vision=True,
        grad_checkpointing=grad_checkpointing,
        use_specialist=use_specialist,
        use_mask_channel=use_mask_channel,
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
        assert proj.n_tokens == 67  # start + cls + 8x8 + end
        x = torch.rand(2, 3, 224, 224)
        sp = spec(x)
        h = proj(sp["cls"], sp["patch_last"], sp["mask_prob"])
        assert h.shape == (2, 67, 64) and h.dtype == torch.float32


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

    model, base_cfg, _ = _make_tiny_mllm(tiny, tmp_path, use_specialist=True)
    s1_cfg = base_cfg.__class__(
        **{
            **base_cfg.__dict__,
            "data_root": data_root,
            "run_name": "e2e_s1",
            "frames_per_video": 2,
            "batch_size": 2,
            "grad_accum": 1,
            "s1_epochs": 1,
            "s1_format_warmup_steps": 1,
            "val_max_frames": 16,
            "eval_batch_size": 8,
        }
    )
    s1_dir = train_stage1(s1_cfg, force=True, allow_cpu=True, device="cpu", model=model, max_opt_steps=2)
    assert (s1_dir / "done.flag").exists() and (s1_dir / "best" / "projector.pt").exists()
    # Pha 1b chạy sau khi chọn best_1a -> best/ (Stage 2 nạp) luôn đã qua format warm-up
    assert (s1_dir / "best_1a" / "projector.pt").exists()
    import json as _json
    done = _json.loads((s1_dir / "done.flag").read_text(encoding="utf-8"))
    assert done["phase_1b"] is not None and done["phase_1b"]["opt_steps"] == 1
    assert (s1_dir / "train_log.csv").exists()
    # Run dở/đã xong không bị nối đè khi thiếu --force
    with pytest.raises(FileExistsError):
        train_stage1(s1_cfg, force=False, allow_cpu=True, device="cpu", model=model, max_opt_steps=2)

    # Stage 2 GRPO chạy tiếp trên cùng model
    s2_cfg = s1_cfg.__class__(
        **{
            **s1_cfg.__dict__,
            "run_name": "e2e_s2",
            "init_from": s1_dir,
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
    # Vòng GRPO có thanh tiến trình theo opt step
    assert any(b.get("unit") == "step" and b.get("total") == 1 and "s2" in b.get("desc", "") for b in bars)

    # Eval Direct Mode -> xuất scores_*.parquet tương thích ffd.calib + đủ 3 nhóm metric
    res_p = evaluate_mllm_run(
        s2_dir, data_root=data_root, datasets=("val", "ffpp_test", "celebdf"),
        eval_rep_test=False, device="cpu", batch_size=8, bootstrap_n=20, model=model,
    )
    res = json.loads(res_p.read_text(encoding="utf-8"))
    for ds in ("val", "ffpp_test", "celebdf"):
        assert (s2_dir / f"scores_{ds}.parquet").exists()
        blk = res["datasets"][ds]
        for key in ("auc", "auc_video", "ap", "ece", "fpr_at_tpr95", "bacc", "macro_f1", "spec", "calib"):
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
    cfg = dataclasses.replace(cfg, grpo_group_size=2, grpo_max_new_tokens=5)
    model.snapshot_reference()
    model.train()
    item = {"real_image": torch.rand(3, 224, 224), "rep_image": torch.rand(3, 224, 224),
            "fake_image": torch.rand(3, 224, 224), "regions": "mouth"}
    out = _grpo_triplet_step(model, item, cfg, torch.device("cpu"), RATIONALE_PROMPTS[0])
    assert math.isfinite(out["loss"])
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for n, p in model.vlm.named_parameters() if "lora_" in n)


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


QWEN3_YAMLS = {
    "qwen3vl_4b_s1": ("qwen_vl", "Qwen/Qwen3-VL-4B-Instruct"),
    "qwen3vl_4b_s2_cf": ("qwen_vl", "Qwen/Qwen3-VL-4B-Instruct"),
    "qwen3vl_4b_s2_outcome": ("qwen_vl", "Qwen/Qwen3-VL-4B-Instruct"),
    "qwen35_4b_s1": ("qwen_vl", "Qwen/Qwen3.5-4B"),
    "qwen35_4b_s2_cf": ("qwen_vl", "Qwen/Qwen3.5-4B"),
    "qwen3_4b_textonly_s1": ("causal_lm", "Qwen/Qwen3-4B-Instruct-2507"),
}


def test_qwen3_yamls_load():
    from mllm.config import load_mllm_config

    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "mllm"
    for name, (fam, repo) in QWEN3_YAMLS.items():
        cfg = load_mllm_config(cfg_dir / f"{name}.yaml")
        assert cfg.vlm_family == fam and cfg.vlm_name == repo and cfg.run_name == name
        if fam == "qwen_vl":
            assert cfg.vlm_image_size == 256
        if "qwen35" in name:
            assert {"in_proj_qkv", "in_proj_z", "out_proj"} <= set(cfg.lora_targets)
        if "_s2_" in name:
            assert str(cfg.init_from).replace("\\", "/").endswith(name.split("_s2_")[0] + "_s1")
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
    evaluate_counterfactual_rationales(model, ds, batch_size=2, max_new_tokens=3, desc="rep_test")
    assert any(b.get("desc") == "rep_test" and b.get("total") == 2 for b in bars)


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
