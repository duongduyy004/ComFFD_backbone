"""`CompFFDMLLM`: nối `FrozenSpecialist` (`raw_rep_filt`) + `ForensicProjector` + backbone MLLM/LLM bất kỳ
(chọn hoàn toàn bằng YAML thông qua `mllm.backbones`: `qwen_vl`, `llava`, `gemma3`, `causal_lm`, ...).

Kiến trúc v2 (CompFFD-MLLM):
- Hai nhánh song song trên cùng lưới 16×16 (`x_spec` 224×224 cho `raw_rep_filt`; `x_vlm` 512×512 cho Qwen3-VL
  với Vision LoRA ở `K` block cuối và `merger` đóng băng).
- Hỗ trợ 3 kiểu fusion (`fusion_mode`): `interleave` (PA-F1: xen kẽ chuẩn 3D M-RoPE), `residual` (PA-F2: cộng
  LayerScale lên embedding lưới Qwen), và `concat`.
- Dual-LoRA (`dual_adapter=True`): adapter `"det"` cho Direct Global + Direct Part-Probing (`PA-O1`) ở Stage 1
  (đóng băng 100% sau Stage 1); adapter `"explain"` (LLM-only) cho Stage 2a + 2b (`PA-R2` GRPO) với prompt
  Part-Conditioned.

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

import contextlib
import copy
import json
import re
import shutil
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .backbones import (
    BaseVLMAdapter,
    build_prompt_sequence,
    build_vlm_adapter,
    hidden_size_of,
    load_vlm_backbone,
    qwen_patchify,
    unwrap_base,
)
from .config import MLLMConfig
from .projector import ForensicProjector
from .rewards import VALID_REGIONS
from .specialist import FrozenSpecialist

FORENSIC_PAD_TOKEN = "<|forensic_pad|>"

DIRECT_PROMPT = (
    "Inspect this facial image carefully for any signs of digital manipulation, "
    "face swapping, expression reenactment, or local blending artifacts. "
    "Is this face manipulated (fake)? Answer with a single word: Yes or No."
)

PART_PROMPTS: dict[str, str] = {
    "eyes": (
        "Inspect the eyes, eyebrows, and eyelids in this facial image for any digital manipulation, "
        "blending seams, or unnatural artifacts. Are the eyes manipulated? Answer with a single word: Yes or No."
    ),
    "nose": (
        "Inspect the nose, nostrils, and nose bridge in this facial image for any digital manipulation, "
        "blending seams, or unnatural artifacts. Is the nose manipulated? Answer with a single word: Yes or No."
    ),
    "mouth": (
        "Inspect the mouth, lips, teeth, and jaw area in this facial image for any digital manipulation, "
        "blending seams, or unnatural artifacts. Is the mouth manipulated? Answer with a single word: Yes or No."
    ),
    "skin": (
        "Inspect the facial skin texture, cheeks, and forehead in this facial image for any digital manipulation, "
        "blending seams, or unnatural artifacts. Is the skin manipulated? Answer with a single word: Yes or No."
    ),
}

RATIONALE_PROMPTS = (
    "Examine this face for manipulation traces across the eyes, nose, mouth, and skin. "
    "Respond strictly in this format: "
    "<think>brief visual reasoning</think><regions>[comma-separated subset of eyes, nose, mouth, skin, or empty]</regions><answer>Yes or No</answer>",
    "Analyze whether this face is authentic or manipulated. Check eyes, nose, mouth, and skin independently without guessing untouched areas. "
    "Use exact tags: <think>concise evidence</think><regions>[...]</regions><answer>Yes or No</answer>",
    "Perform a forensic check on this face image. Only list regions with genuine visual anomalies. "
    "Format: <think>observations</think><regions>[eyes, nose, mouth, skin subset or empty]</regions><answer>Yes or No</answer>",
    "Determine if this face is a deepfake. Report only regions that actually show artifacts; leave regions empty if real. "
    "Output format: <think>analysis</think><regions>[...]</regions><answer>Yes or No</answer>",
    "Check for localized or global facial forgery artifacts (eyes, nose, mouth, skin). "
    "Answer strictly as <think>...</think><regions>[...]</regions><answer>Yes or No</answer>",
)

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(Yes|No)\s*</answer>", re.IGNORECASE)
_CHAT_STOP_TOKENS = ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "<|endoftext|>", "<eos>")


def _answer_variant_ids(tokenizer, word: str) -> tuple[int, ...]:
    """Mọi ID 1-token của từ trả lời: "Yes" và biến thể có khoảng trắng đầu " Yes" (BPE tách khác ID)."""
    out: list[int] = []
    for w in (word, " " + word):
        ids = tokenizer.encode(w, add_special_tokens=False)
        if len(ids) == 1 and int(ids[0]) not in out:
            out.append(int(ids[0]))
    return tuple(out)


def collect_stop_ids(tokenizer, generation_config=None) -> tuple[int, ...]:
    """Tập token dừng: `tokenizer.eos_token_id`, `generation_config.eos_token_id` và token kết thúc lượt chat."""
    ids: list[int] = []

    def _add(v):
        if v is None:
            return
        for t in (v if isinstance(v, (list, tuple)) else [v]):
            if t is not None and int(t) >= 0 and int(t) not in ids:
                ids.append(int(t))

    _add(getattr(tokenizer, "eos_token_id", None))
    if generation_config is not None:
        _add(getattr(generation_config, "eos_token_id", None))
    unk = getattr(tokenizer, "unk_token_id", None)
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for tok in _CHAT_STOP_TOKENS:
        if tok in vocab:
            tid = int(vocab[tok])
            if tid != unk:
                _add(tid)
    return tuple(ids)


def load_tokenizer(cfg: MLLMConfig):
    """Nạp tokenizer cho bất kỳ backbone MLLM/LLM nào theo config."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        cfg.vlm_name, revision=cfg.vlm_revision, trust_remote_code=bool(cfg.trust_remote_code)
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def _single_token_id(tokenizer, word: str) -> int:
    ids = tokenizer.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(
            f"Từ trả lời {word!r} phải mã hóa thành đúng 1 token, nhận {ids}; "
            "chỉnh khóa `answer_yes` / `answer_no` trong YAML cho khớp tokenizer."
        )
    return int(ids[0])


def ensure_forensic_token(tokenizer, vlm) -> int:
    """Bảo đảm `<|forensic_pad|>` nằm trong tokenizer; chỉ resize embedding khi vượt quá bảng embedding sẵn có."""
    if FORENSIC_PAD_TOKEN not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({"additional_special_tokens": [FORENSIC_PAD_TOKEN]})
    pad_id = int(tokenizer.convert_tokens_to_ids(FORENSIC_PAD_TOKEN))
    emb = vlm.get_input_embeddings()
    if pad_id >= emb.num_embeddings:
        vlm.resize_token_embeddings(len(tokenizer))
    return pad_id


def pad_sequences(seqs: list[list[int]], pad_id: int, *, left_pad: bool = False) -> dict[str, torch.Tensor]:
    """Đệm batch chuỗi không đều độ dài -> `input_ids`, `attention_mask`."""
    max_len = max(len(s) for s in seqs)
    b = len(seqs)
    input_ids = torch.full((b, max_len), int(pad_id), dtype=torch.long)
    attn = torch.zeros((b, max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        n = len(s)
        if left_pad:
            input_ids[i, max_len - n:] = torch.tensor(s, dtype=torch.long)
            attn[i, max_len - n:] = 1
        else:
            input_ids[i, :n] = torch.tensor(s, dtype=torch.long)
            attn[i, :n] = 1
    return {"input_ids": input_ids, "attention_mask": attn}


_DECODER_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)$")
_VISION_PARTS = ("visual", "vision_tower", "vision_model", "multi_modal_projector", "mm_projector", "audio_tower")
_MIXER_NAMES = ("self_attn", "linear_attn", "attention", "mixer")


def _has_lora(mod: nn.Module) -> bool:
    return any("lora_A" in sub for sub, _ in mod.named_modules())


def _layer_covered(layer: nn.Module) -> bool:
    mixers = [getattr(layer, n) for n in _MIXER_NAMES if isinstance(getattr(layer, n, None), nn.Module)]
    return any(_has_lora(m) for m in mixers) if mixers else _has_lora(layer)


def lora_coverage(vlm: nn.Module) -> float:
    """Tỉ lệ decoder layer của LLM (bỏ nhánh vision/audio) có LoRA trên token mixer."""
    layers = [m for n, m in vlm.named_modules()
              if _DECODER_LAYER_RE.search(n) and not set(n.split(".")) & set(_VISION_PARTS)]
    if not layers:
        return 0.0
    return sum(_layer_covered(m) for m in layers) / len(layers)


def _warn_low_lora_coverage(vlm: nn.Module, targets, threshold: float = 0.9) -> None:
    cov = lora_coverage(vlm)
    if cov < threshold:
        warnings.warn(
            f"LoRA chỉ phủ {cov:.0%} decoder layer của LLM với lora_targets={list(targets)}; kiến trúc lai "
            f"(vd. Qwen3.5 GatedDeltaNet) cần thêm target như in_proj_qkv, in_proj_z, out_proj",
            UserWarning, stacklevel=3,
        )


class CompFFDMLLM(nn.Module):
    """Mô hình hợp nhất đa backbone: Frozen `raw_rep_filt` + Trainable `ForensicProjector` + MLLM/LLM (Dual-LoRA)."""

    def __init__(self, cfg: MLLMConfig, *, tokenizer, specialist: FrozenSpecialist | None = None,
                 vlm=None, vlm_config=None, device=None, apply_lora: bool = True):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = tokenizer
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        if vlm is None:
            base_vlm, self.vlm_commit = load_vlm_backbone(cfg, vlm_config=vlm_config, device=device)
        else:
            base_vlm, self.vlm_commit = vlm, "local"

        self.adapter: BaseVLMAdapter = build_vlm_adapter(base_vlm, cfg)
        if not self.adapter.has_vision and not cfg.use_specialist:
            raise ValueError(
                f"Backbone họ {self.adapter.family!r} không có vision encoder riêng nên bắt buộc `use_specialist=True`"
            )

        self.fusion_mode = cfg.fusion_mode if (cfg.use_specialist and self.adapter.has_vision) else "concat"

        # Đóng băng toàn bộ base VLM/LLM trước khi gắn LoRA
        for p in base_vlm.parameters():
            p.requires_grad_(False)

        self.forensic_pad_id = ensure_forensic_token(tokenizer, base_vlm) if cfg.use_specialist else None
        self.yes_id = _single_token_id(tokenizer, cfg.answer_yes)
        self.no_id = _single_token_id(tokenizer, cfg.answer_no)
        self.yes_ids = _answer_variant_ids(tokenizer, cfg.answer_yes)
        self.no_ids = _answer_variant_ids(tokenizer, cfg.answer_no)
        self.stop_ids = collect_stop_ids(tokenizer, getattr(base_vlm, "generation_config", None))
        self._ref_lora: dict[str, torch.Tensor] | None = None
        self._ref_adapter_name: str | None = None
        self.projector_ref: ForensicProjector | None = None
        self.llm_dim = hidden_size_of(base_vlm)
        self._projector_frozen = False

        if cfg.grad_checkpointing:
            base_vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base_vlm.enable_input_require_grads()

        # Specialist + Projector (dựng trước hoặc độc lập với PEFT)
        self.specialist: FrozenSpecialist | None = None
        self.projector: ForensicProjector | None = None
        if cfg.use_specialist:
            if specialist is None:
                specialist = FrozenSpecialist(
                    cfg.specialist_run,
                    use_mask_channel=cfg.use_mask_channel,
                    tap_layers=cfg.specialist_tap_layers,
                    data_root=cfg.data_root,
                    device=device,
                )
            self.specialist = specialist
            n_tap = max(1, len(specialist.tap_layers))
            self.projector = ForensicProjector(
                in_dim=specialist.dim,
                llm_dim=self.llm_dim,
                grid=specialist.grid,
                with_mask=cfg.use_mask_channel,
                init_scale=(0.1 if self.fusion_mode == "residual" else 0.5),
                downsample=cfg.projector_downsample,
                n_layers=n_tap,
                layer_scale=(self.fusion_mode == "residual"),
                use_pos_2d=cfg.projector_pos_2d,
            )
            if device is not None:
                self.projector = self.projector.to(device)

        if self.projector is not None:
            if self.fusion_mode in ("interleave", "residual") and self.adapter.n_image_tokens != self.projector.n_spatial:
                raise ValueError(
                    f"fusion_mode={self.fusion_mode!r} đòi hỏi số token lưới khớp 1-1: "
                    f"adapter.n_image_tokens={self.adapter.n_image_tokens} != projector.n_spatial={self.projector.n_spatial} "
                    f"(vlm_image_size={getattr(self.adapter, 'img_size', None)}, downsample={cfg.projector_downsample})"
                )
            self.n_forensic_tokens = (
                self.projector.n_global if self.fusion_mode == "residual" else self.projector.n_tokens
            )
        else:
            self.n_forensic_tokens = 0

        # PEFT: adapter "det" (LLM + tùy chọn Vision LoRA K block cuối) & adapter "explain" (LLM-only)
        self.has_vision_lora = False
        self.active_adapter = "det"
        if apply_lora:
            from peft import LoraConfig, get_peft_model

            targets = list(cfg.lora_targets)
            llm_targets: list[str] = []
            for name, mod in base_vlm.named_modules():
                if self.adapter.is_vision_param_name(name):
                    continue
                if name.split(".")[-1] in targets and isinstance(mod, nn.Linear):
                    llm_targets.append(name)
            if not llm_targets:
                raise ValueError(f"Không tìm thấy module LoRA nào trong nhánh LLM khớp {targets}")

            vis_targets = (
                self.adapter.vision_lora_module_names(base_vlm, cfg.vision_lora_targets, cfg.vision_lora_last_k)
                if (self.adapter.has_vision and cfg.vision_lora_targets and cfg.vision_lora_last_k > 0)
                else []
            )
            self.has_vision_lora = bool(vis_targets)
            if vis_targets:
                det_targets: list[str] = llm_targets + vis_targets
            elif not cfg.freeze_vlm_vision and self.adapter.has_vision:
                det_targets = targets
            else:
                det_targets = llm_targets

            lcfg_det = LoraConfig(
                r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                target_modules=det_targets, bias="none",
            )
            self.vlm = get_peft_model(base_vlm, lcfg_det, adapter_name="det")
            _warn_low_lora_coverage(self.vlm, targets)

            if cfg.dual_adapter:
                lcfg_exp = LoraConfig(
                    r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                    target_modules=llm_targets, bias="none",
                )
                self.vlm.add_adapter("explain", lcfg_exp)
            self.set_active_adapter("det")
        else:
            self.vlm = base_vlm
            self.adapter.set_vision_train_mode(self.vlm, False, has_vision_lora=False, last_k=0)

    def set_projector_frozen(self, frozen: bool) -> None:
        self._projector_frozen = bool(frozen)
        if self.projector is not None:
            for p in self.projector.parameters():
                p.requires_grad_(not self._projector_frozen)

    def set_active_adapter(self, name: str) -> None:
        """Chuyển adapter PEFT đang hoạt động (`"det"` hoặc `"explain"`), đồng bộ `requires_grad` & vision eval."""
        if name not in ("det", "explain"):
            raise ValueError(f"Adapter phải là 'det' hoặc 'explain', nhận {name!r}")
        if hasattr(self.vlm, "peft_config") and name not in self.vlm.peft_config:
            raise ValueError(f"Model không có adapter {name!r}; hiện có {list(self.vlm.peft_config)}")
        self.active_adapter = name
        if hasattr(self.vlm, "set_adapter"):
            self.vlm.set_adapter(name)
        if name == "explain" and self.has_vision_lora and hasattr(self.vlm, "peft_config"):
            from peft.tuners.tuners_utils import BaseTunerLayer

            for mod_name, mod in self.vlm.named_modules():
                if isinstance(mod, BaseTunerLayer) and self.adapter.is_vision_param_name(mod_name):
                    if "det" in getattr(mod, "lora_A", {}):
                        mod.set_adapter("det")
            for p_name, p in self.vlm.named_parameters():
                if self.adapter.is_vision_param_name(p_name):
                    p.requires_grad_(False)
        # Chỉ giữ gradient trên projector khi đang ở "det" và không bị đóng băng tạm
        if self.projector is not None:
            grad_proj = (name == "det") and (not self._projector_frozen)
            for p in self.projector.parameters():
                p.requires_grad_(grad_proj)
        self.adapter.set_vision_train_mode(
            self.vlm, self.training and name == "det",
            has_vision_lora=self.has_vision_lora, last_k=self.cfg.vision_lora_last_k,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.specialist is not None:
            self.specialist.eval()
        self.adapter.set_vision_train_mode(
            self.vlm, mode and self.active_adapter == "det",
            has_vision_lora=self.has_vision_lora, last_k=self.cfg.vision_lora_last_k,
        )
        return self

    def trainable_param_groups(
        self,
        lr_proj: float,
        lr_lora: float,
        weight_decay: float,
        *,
        lr_vision_lora: float | None = None,
        projector_only: bool = False,
    ) -> list[dict]:
        groups = []
        if self.projector is not None:
            p_proj = [p for p in self.projector.parameters() if p.requires_grad]
            if p_proj:
                groups.append({"name": "proj", "params": p_proj, "lr": float(lr_proj), "weight_decay": float(weight_decay)})
        if not projector_only:
            p_vis, p_llm = [], []
            for n, p in self.vlm.named_parameters():
                if not p.requires_grad:
                    continue
                if self.adapter.is_vision_param_name(n):
                    p_vis.append(p)
                else:
                    p_llm.append(p)
            if p_vis:
                vlr = float(lr_vision_lora if lr_vision_lora is not None else self.cfg.lr_vision_lora)
                groups.append({"name": "vis_lora", "params": p_vis, "lr": vlr, "weight_decay": float(weight_decay)})
            if p_llm:
                groups.append({"name": "llm_lora", "params": p_llm, "lr": float(lr_lora), "weight_decay": float(weight_decay)})
        if not groups:
            raise RuntimeError("CompFFDMLLM không có tham số nào requires_grad=True")
        return groups

    def compute_forensic_tokens(
        self, x_rgb: torch.Tensor, *, projector: ForensicProjector | None = None
    ) -> torch.Tensor | None:
        if not self.cfg.use_specialist:
            return None
        proj = projector if projector is not None else self.projector
        assert self.specialist is not None and proj is not None
        sp = self.specialist(x_rgb)
        return proj(sp["cls"], sp["patch_last"], sp["mask_prob"], sp.get("patch_layers"))

    # ------------------------------------------------------------------ π_ref cho GRPO
    def snapshot_reference(self, adapter_name: str | None = None) -> None:
        """Chụp trạng thái hiện tại làm chính sách tham chiếu π_ref cho KL ở Stage 2."""
        target_ad = adapter_name or self.active_adapter
        if hasattr(self.vlm, "peft_config") and target_ad != self.active_adapter:
            self.set_active_adapter(target_ad)
        self._ref_lora = {n: p.detach().clone() for n, p in self.vlm.named_parameters() if p.requires_grad}
        self._ref_adapter_name = target_ad
        if not self._ref_lora:
            raise RuntimeError("snapshot_reference: không có tham số LoRA nào requires_grad=True")
        if self.projector is not None and not (self.cfg.dual_adapter and target_ad == "explain"):
            self.projector_ref = copy.deepcopy(self.projector)
            for p in self.projector_ref.parameters():
                p.requires_grad_(False)
            self.projector_ref.eval()
        else:
            self.projector_ref = None

    @contextlib.contextmanager
    def _reference_weights(self):
        """Tạm chép trọng số LoRA của π_ref vào mô hình (no_grad, eval), rồi khôi phục."""
        if self._ref_lora is None:
            raise RuntimeError("Chưa có π_ref: gọi `model.snapshot_reference()` trước")
        params = dict(self.vlm.named_parameters())
        backup: dict[str, torch.Tensor] = {}
        was_training = self.vlm.training
        with torch.no_grad():
            for n, t in self._ref_lora.items():
                backup[n] = params[n].detach().clone()
                params[n].copy_(t)
        self.vlm.eval()
        try:
            yield
        finally:
            with torch.no_grad():
                for n, t in backup.items():
                    params[n].copy_(t)
            self.vlm.train(was_training)
            self.adapter.set_vision_train_mode(
                self.vlm, was_training and self.active_adapter == "det",
                has_vision_lora=self.has_vision_lora, last_k=self.cfg.vision_lora_last_k,
            )

    # ------------------------------------------------------------------ Context fusion
    @contextlib.contextmanager
    def _fusion_context(self, h_spec: torch.Tensor | None, *, use_residual_visual_hook: bool = True):
        """Tiêm `h_spec` vào mô hình theo `self.fusion_mode` (`concat` | `interleave` | `residual`)."""
        if h_spec is None or self.forensic_pad_id is None:
            yield
            return
        pad_id = self.forensic_pad_id
        emb_layer = self.vlm.get_input_embeddings()
        if self.fusion_mode == "residual":
            global_src, spatial_src = ForensicProjector.split_tokens(h_spec)
            scatter_src = global_src
        else:
            scatter_src = h_spec
            spatial_src = None
        n_tok = int(scatter_src.shape[1])

        def _emb_hook(_mod, args, output):
            input_ids = args[0]
            if input_ids.ndim != 2 or input_ids.shape[1] < n_tok:
                return output
            mask = input_ids == pad_id
            if not mask.any():
                return output
            b_cur = input_ids.shape[0]
            b_src = scatter_src.shape[0]
            src = scatter_src
            if b_cur != b_src:
                if b_cur % b_src != 0:
                    raise RuntimeError(f"Batch {b_cur} không chia hết cho batch forensic {b_src}")
                src = scatter_src.repeat_interleave(b_cur // b_src, dim=0)
            src = src.to(device=output.device, dtype=output.dtype)
            if int(mask.sum()) * output.shape[-1] != src.numel():
                raise RuntimeError(
                    f"Số vị trí <|forensic_pad|> ({int(mask.sum())}) != số forensic token ({src.shape[0] * src.shape[1]})"
                )
            return output.masked_scatter(mask.unsqueeze(-1), src.reshape(-1, output.shape[-1]))

        handles = [emb_layer.register_forward_hook(_emb_hook)]
        if self.fusion_mode == "residual" and use_residual_visual_hook and spatial_src is not None:
            inner = getattr(unwrap_base(self.vlm), "model", None)
            vis_mod = getattr(inner, "visual", None) if inner is not None else None
            if vis_mod is not None:
                def _vis_hook(_mod, _args, out):
                    po = out.pooler_output
                    b_src = spatial_src.shape[0]
                    if torch.is_tensor(po):
                        n_img = spatial_src.shape[1]
                        b_cur = po.shape[0] // n_img
                        add = spatial_src
                        if b_cur != b_src:
                            add = spatial_src.repeat_interleave(b_cur // b_src, dim=0)
                        add = add.reshape(-1, po.shape[-1]).to(device=po.device, dtype=po.dtype)
                        out_new = copy.copy(out)
                        out_new.pooler_output = po + add
                        return out_new
                    return out

                handles.append(vis_mod.register_forward_hook(_vis_hook))

        try:
            rope_ctx = (
                self.adapter.interleaved_rope_context(self.vlm, self.forensic_pad_id)
                if self.fusion_mode == "interleave"
                else contextlib.nullcontext()
            )
            with rope_ctx:
                yield
        finally:
            for h in handles:
                h.remove()

    # Giữ alias cũ nếu có test/caller gọi
    _forensic_context = _fusion_context

    def _encode_prompt(self, prompt_text: str, target_text: str | None = None, *,
                       assistant_prefix: str = "", return_split: bool = False):
        return build_prompt_sequence(
            self.tokenizer,
            chat_style=self.cfg.vlm_chat_template,
            image_token_id=self.adapter.image_token_id,
            n_image_tokens=self.adapter.n_image_tokens,
            vision_start_id=self.adapter.vision_start_id,
            vision_end_id=self.adapter.vision_end_id,
            forensic_pad_id=self.forensic_pad_id,
            n_forensic_tokens=self.n_forensic_tokens,
            prompt_text=prompt_text,
            target_text=target_text,
            assistant_prefix=assistant_prefix,
            fusion_mode=self.fusion_mode,
            return_split=return_split,
        )

    def _with_seq_kwargs(self, d: dict[str, torch.Tensor], device) -> dict[str, torch.Tensor]:
        out = {k: v.to(device) for k, v in d.items()}
        out.update(self.adapter.prepare_sequence_kwargs(out["input_ids"]))
        return out

    def build_direct_batch(self, batch_size: int, device, prompt: str = DIRECT_PROMPT) -> dict[str, torch.Tensor]:
        ids, _ = self._encode_prompt(prompt, assistant_prefix=self.cfg.vlm_direct_prefix)
        t = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1).contiguous()
        out = {"input_ids": t, "attention_mask": torch.ones_like(t)}
        out.update(self.adapter.prepare_sequence_kwargs(t))
        return out

    def build_prompt_batch(self, prompts: list[str], device, *, left_pad: bool = True) -> dict[str, torch.Tensor]:
        seqs = [self._encode_prompt(p)[0] for p in prompts]
        return self._with_seq_kwargs(pad_sequences(seqs, self.tokenizer.pad_token_id, left_pad=left_pad), device)

    def build_sft_batch(self, prompts: list[str], targets: list[str], device) -> dict[str, torch.Tensor]:
        seqs, labels_list = [], []
        for p, tgt in zip(prompts, targets):
            ids, plen = self._encode_prompt(p, target_text=tgt)
            seqs.append(ids)
            labels_list.append([-100] * plen + ids[plen:])
        padded = pad_sequences(seqs, self.tokenizer.pad_token_id, left_pad=False)
        max_len = padded["input_ids"].shape[1]
        labels = torch.full((len(seqs), max_len), -100, dtype=torch.long)
        for i, lb in enumerate(labels_list):
            labels[i, :len(lb)] = torch.tensor(lb, dtype=torch.long)
        padded["labels"] = labels
        return self._with_seq_kwargs(padded, device)

    def _forward_with_mm(
        self,
        seq_kw: dict[str, torch.Tensor],
        h_spec: torch.Tensor | None,
        vis_kw: dict[str, torch.Tensor],
        mm_out: dict | None,
        *,
        logits_to_keep: int = 1,
    ):
        if mm_out is not None:
            mm_use = mm_out
            if self.fusion_mode == "residual" and h_spec is not None:
                _, spatial_n = ForensicProjector.split_tokens(h_spec)
                mm_use = self.adapter.apply_residual_to_mm_outputs(mm_out, spatial_n)
            extra = {k: v for k, v in vis_kw.items() if k != "pixel_values"}
            with self._fusion_context(h_spec, use_residual_visual_hook=False):
                return self.vlm(
                    **seq_kw, **extra, mm_encoder_outputs=mm_use,
                    use_cache=False, logits_to_keep=logits_to_keep,
                )
        with self._fusion_context(h_spec, use_residual_visual_hook=True):
            return self.vlm(**seq_kw, **vis_kw, use_cache=False, logits_to_keep=logits_to_keep)

    def forward_direct_logit(
        self, x_rgb: torch.Tensor, *, x_vlm: torch.Tensor | None = None, prompt: str = DIRECT_PROMPT
    ) -> dict[str, torch.Tensor]:
        """Direct Mode (1 bước forward): trả `logit = z_Yes - z_No` (float32) cùng `last_logits` [B, V]."""
        dev = x_rgb.device
        b = x_rgb.shape[0]
        h_spec = self.compute_forensic_tokens(x_rgb)
        vis_kw = self.adapter.prepare_vision_inputs(x_vlm if x_vlm is not None else x_rgb)
        seq_kw = self.build_direct_batch(b, dev, prompt=prompt)
        with self._fusion_context(h_spec):
            out = self.vlm(**seq_kw, **vis_kw, use_cache=False, logits_to_keep=1)
        last = out.logits[:, -1, :].float()
        z_yes = last[:, self.yes_id]
        z_no = last[:, self.no_id]
        return {"logit": z_yes - z_no, "yes_logit": z_yes, "no_logit": z_no, "last_logits": last}

    def forward_direct_parts(
        self,
        x_rgb: torch.Tensor,
        *,
        x_vlm: torch.Tensor | None = None,
        use_prefix_cache: bool = True,
    ) -> dict:
        """Direct Multi-Part Probing (`PA-O1`): 1 global + 4 part (`eyes, nose, mouth, skin`) dùng chung 1 lần mã hóa ảnh.
        Ở chế độ không gradient (eval/infer) trên `qwen3_vl`, dùng prefix KV-cache để chỉ prefill 131/515 token 1 lần."""
        dev = x_rgb.device
        b = x_rgb.shape[0]
        h_spec = self.compute_forensic_tokens(x_rgb)
        vis_kw = self.adapter.prepare_vision_inputs(x_vlm if x_vlm is not None else x_rgb)
        mm_out = self.adapter.encode_vision_features(self.vlm, vis_kw)
        queries = [("global", DIRECT_PROMPT)] + [(r, PART_PROMPTS[r]) for r in VALID_REGIONS]

        mtype = str(getattr(unwrap_base(self.vlm).config, "model_type", "")).lower()
        can_prefix_cache = (
            (not torch.is_grad_enabled())
            and use_prefix_cache
            and self.adapter.family == "qwen_vl"
            and mtype in ("qwen3_vl", "qwen3_vl_moe")
            and mm_out is not None
        )

        logits_map: dict[str, torch.Tensor] = {}
        last_global = None
        if can_prefix_cache:
            prefix_ids, _ = self._encode_prompt(
                DIRECT_PROMPT, assistant_prefix=self.cfg.vlm_direct_prefix, return_split=True
            )
            pre_t = torch.tensor(prefix_ids, dtype=torch.long, device=dev).unsqueeze(0).expand(b, -1).contiguous()
            pre_kw = {"input_ids": pre_t, "attention_mask": torch.ones_like(pre_t)}
            pre_kw.update(self.adapter.prepare_sequence_kwargs(pre_t))
            mm_use = mm_out
            if self.fusion_mode == "residual" and h_spec is not None:
                _, spatial_n = ForensicProjector.split_tokens(h_spec)
                mm_use = self.adapter.apply_residual_to_mm_outputs(mm_out, spatial_n)
            extra = {k: v for k, v in vis_kw.items() if k != "pixel_values"}
            with self._fusion_context(h_spec, use_residual_visual_hook=False):
                pre_out = self.vlm(**pre_kw, **extra, mm_encoder_outputs=mm_use, use_cache=True, logits_to_keep=1)
            prefix_cache = pre_out.past_key_values
            inner = unwrap_base(self.vlm).model
            rope_deltas = inner.rope_deltas.clone()
            l_pre = int(pre_t.shape[1])

            for key, prompt_txt in queries:
                _, suf_ids = self._encode_prompt(
                    prompt_txt, assistant_prefix=self.cfg.vlm_direct_prefix, return_split=True
                )
                suf_t = torch.tensor(suf_ids, dtype=torch.long, device=dev).unsqueeze(0).expand(b, -1).contiguous()
                l_suf = int(suf_t.shape[1])
                attn = torch.ones((b, l_pre + l_suf), dtype=torch.long, device=dev)
                pos = torch.arange(l_pre, l_pre + l_suf, dtype=torch.long, device=dev).view(1, 1, -1).expand(3, b, -1)
                pos = pos + rope_deltas.to(dev).view(1, b, 1)
                out = self.vlm(
                    input_ids=suf_t, attention_mask=attn, position_ids=pos,
                    past_key_values=copy.deepcopy(prefix_cache), use_cache=True, logits_to_keep=1,
                )
                last = out.logits[:, -1, :].float()
                if key == "global":
                    last_global = last
                logits_map[key] = last[:, self.yes_id] - last[:, self.no_id]
        else:
            for key, prompt_txt in queries:
                seq_kw = self.build_direct_batch(b, dev, prompt=prompt_txt)
                out = self._forward_with_mm(seq_kw, h_spec, vis_kw, mm_out, logits_to_keep=1)
                last = out.logits[:, -1, :].float()
                if key == "global":
                    last_global = last
                logits_map[key] = last[:, self.yes_id] - last[:, self.no_id]

        z_global = logits_map["global"]
        part_logits = torch.stack([logits_map[r] for r in VALID_REGIONS], dim=1)  # [B, 4]
        probs = {"global": torch.sigmoid(z_global)}
        for i, r in enumerate(VALID_REGIONS):
            probs[r] = torch.sigmoid(part_logits[:, i])
        return {
            "logit": z_global,
            "part_logits": part_logits,
            "max_part_logit": part_logits.max(dim=1).values,
            "last_logits_global": last_global,
            "probs": probs,
        }

    @contextlib.contextmanager
    def _s1_section(self, name: str):
        """Đo thời gian (giây, có synchronize) của 1 đoạn Stage 1 khi `self._s1_prof` là dict (smoke --profile);
        mặc định None -> không làm gì."""
        prof = getattr(self, "_s1_prof", None)
        if prof is None:
            yield
            return
        import time
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            prof[name] = prof.get(name, 0.0) + time.perf_counter() - t0

    def _s1_suffix_list(self, prompt_txt: str) -> list[int]:
        cache = self.__dict__.setdefault("_s1_tok_cache", {})
        key = ("suf_list", prompt_txt, self.cfg.vlm_direct_prefix)
        if key not in cache:
            cache[key] = list(
                self._encode_prompt(prompt_txt, assistant_prefix=self.cfg.vlm_direct_prefix, return_split=True)[1]
            )
        return cache[key]

    def _s1_suffix_ids(self, prompt_txt: str, n: int, dev) -> torch.Tensor:
        """Token đuôi của 1 truy vấn, cache sẵn trên `dev` (tránh tokenize + copy H2D mỗi micro-batch)."""
        cache = self.__dict__.setdefault("_s1_tok_cache", {})
        key = ("suf", prompt_txt, self.cfg.vlm_direct_prefix, int(n), str(dev))
        if key not in cache:
            ids = self._s1_suffix_list(prompt_txt)
            cache[key] = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0).expand(int(n), -1).contiguous()
        return cache[key]

    def _s1_prefix_inputs(self, b: int, dev, vis_kw: dict, h_spec) -> tuple[dict, torch.Tensor]:
        """`input_ids`, `mm_token_type_ids`, `position_ids` (3D M-RoPE) và `rope_deltas` của prefix Stage 1.
        Bố cục token prefix không đổi giữa các micro-batch (chỉ phụ thuộc batch và kích thước ảnh) nên tính 1 lần
        rồi cache: tránh `.tolist()` / `.item()` + vòng Python của `get_rope_index` mỗi lần forward."""
        cache = self.__dict__.setdefault("_s1_tok_cache", {})
        key = ("pre", int(b), str(dev), self.fusion_mode, self.cfg.vlm_direct_prefix,
               tuple((k, tuple(v.shape)) for k, v in sorted(vis_kw.items()) if torch.is_tensor(v)))
        if key not in cache:
            prefix_ids, _ = self._encode_prompt(
                DIRECT_PROMPT, assistant_prefix=self.cfg.vlm_direct_prefix, return_split=True
            )
            pre_t = torch.tensor(prefix_ids, dtype=torch.long, device=dev).unsqueeze(0).expand(b, -1).contiguous()
            seq_kw = self.adapter.prepare_sequence_kwargs(pre_t)
            inner = unwrap_base(self.vlm).model
            with self._fusion_context(h_spec, use_residual_visual_hook=False):
                pos, deltas = inner.get_rope_index(
                    pre_t, mm_token_type_ids=seq_kw.get("mm_token_type_ids"),
                    image_grid_thw=vis_kw.get("image_grid_thw"), video_grid_thw=None, attention_mask=None,
                )
            pre_kw = {"input_ids": pre_t, "attention_mask": None, "position_ids": pos.to(dev), **seq_kw}
            cache[key] = (pre_kw, deltas.to(dev).view(-1).clone())
        pre_kw, deltas = cache[key]
        return dict(pre_kw), deltas

    def _llm_decoder_layers(self) -> list[nn.Module]:
        return [m for n, m in self.vlm.named_modules()
                if _DECODER_LAYER_RE.search(n) and not set(n.split(".")) & set(_VISION_PARTS)]

    @contextlib.contextmanager
    def _s1_compiled(self):
        """Bật `torch.compile` cho từng tầng decoder LLM trong phạm vi bước train Stage 1 (`cfg.s1_compile`).
        Bản compile tạo 1 lần rồi gắn/gỡ qua `_compiled_call_impl`: eval / generate (KV tăng dần) vẫn chạy eager."""
        if not bool(getattr(self.cfg, "s1_compile", False)):
            yield
            return
        pairs = self.__dict__.get("_s1_compiled_pairs")
        if pairs is None:
            import torch._dynamo.config as dcfg

            layers = self._llm_decoder_layers()
            # Mỗi tầng chuyên biệt hóa theo `layer_idx` + vài hình dạng (prefix, đuôi, MIL) -> nâng giới hạn recompile
            need = 16 * max(1, len(layers))
            if hasattr(dcfg, "recompile_limit"):
                dcfg.recompile_limit = max(int(dcfg.recompile_limit), need)
            elif hasattr(dcfg, "cache_size_limit"):
                dcfg.cache_size_limit = max(int(dcfg.cache_size_limit), need)
            if hasattr(dcfg, "accumulated_recompile_limit"):
                dcfg.accumulated_recompile_limit = max(int(dcfg.accumulated_recompile_limit), 4 * need)
            kw: dict = {"backend": self.cfg.s1_compile_backend}
            if self.cfg.s1_compile_mode and self.cfg.s1_compile_backend == "inductor":
                kw["mode"] = self.cfg.s1_compile_mode
            pairs = [(layer, torch.compile(layer._call_impl, **kw)) for layer in layers]
            self.__dict__["_s1_compiled_pairs"] = pairs
        prev = [layer._compiled_call_impl for layer, _ in pairs]
        for layer, fn in pairs:
            layer._compiled_call_impl = fn
        try:
            yield
        finally:
            for (layer, _), old in zip(pairs, prev):
                layer._compiled_call_impl = old

    def _prefix_kv_train_enabled(self, mm_leaf) -> bool:
        """Bật prefix KV-cache khi train chỉ với `qwen3_vl` (full attention, đã kiểm exact ở nhánh eval),
        có `mm_encoder_outputs`, không bật grad checkpointing (HF ép `use_cache=False` khi checkpointing)."""
        if not bool(getattr(self.cfg, "s1_prefix_kv_train", False)) or mm_leaf is None:
            return False
        if bool(getattr(self.cfg, "grad_checkpointing", False)) or not torch.is_grad_enabled():
            return False
        mtype = str(getattr(unwrap_base(self.vlm).config, "model_type", "")).lower()
        return self.adapter.family == "qwen_vl" and mtype in ("qwen3_vl", "qwen3_vl_moe")

    def backward_direct_parts_detached(self, *args, **kwargs) -> dict:
        """Xem `_backward_direct_parts_detached_impl`; bọc thêm `torch.compile` các tầng decoder khi `s1_compile`."""
        with self._s1_compiled():
            return self._backward_direct_parts_detached_impl(*args, **kwargs)

    def _backward_direct_parts_detached_impl(
        self,
        x_rgb: torch.Tensor,
        y_soft: torch.Tensor,
        y_hard: torch.Tensor,
        part_targets: torch.Tensor,
        has_part_gt: torch.Tensor,
        w_part_pos: torch.Tensor,
        w_part_neg: torch.Tensor,
        *,
        is_rep: torch.Tensor | None = None,
        w_real: float = 0.375,
        part_frac: float = 0.75,
        mil_frac: float = 0.25,
        x_vlm: torch.Tensor | None = None,
        loss_scale: float = 1.0,
        host_has_part_gt: torch.Tensor | None = None,
        host_y_hard: torch.Tensor | None = None,
        defer_sync: bool = False,
    ) -> dict:
        """Forward + backward từng truy vấn với detached leaves tại `H_spec` và `mm_encoder_outputs`.
        Gradient chảy vào `ForensicProjector`, `Vision LoRA` và `LLM LoRA` bằng ĐÚNG gradient của tổng loss
        nhưng đỉnh VRAM chỉ bằng 1 truy vấn (kể cả phần MIL max-part trên `raw fake`).

        `part_frac` / `mil_frac`: tỉ lệ kỳ vọng mẫu có GT vùng (real + rep) và mẫu `raw fake` trong 1 batch của sampler
        (mặc định 0.75 / 0.25 ứng với quota real 0.5, fake 0.25, rep 0.25); dùng làm mẫu số chuẩn hóa cho `backward`.
        Các giá trị LOG (`loss`, `part_bce`, `mil_bce`) là BCE trung bình thật trên số mẫu thực sự có mặt
        (`n_part`, `n_mil`), KHÔNG bị nhân hệ số chuẩn hóa; giá trị đã chuẩn hóa dùng cho backward trả ở `*_norm`.

        Giảm đồng bộ CPU-GPU: `host_has_part_gt` / `host_y_hard` (bản CPU của nhãn) cho phép quyết định luồng
        điều khiển không cần đọc GPU; `defer_sync=True` trả giá trị log dạng tensor 0-chiều + cờ `finite`
        (người gọi tự kiểm, vd. ở bước optimizer) thay vì `.item()` / raise ngay."""
        dev = x_rgb.device
        cfg = self.cfg
        b = x_rgb.shape[0]
        with self._s1_section("specialist_proj_fwd"):
            h_spec_orig = self.compute_forensic_tokens(x_rgb)
        with self._s1_section("vision_fwd"):
            vis_kw = self.adapter.prepare_vision_inputs(x_vlm if x_vlm is not None else x_rgb)
            mm_orig = self.adapter.encode_vision_features(self.vlm, vis_kw)

        leaf_sources: list[torch.Tensor] = []
        leaf_clones: list[torch.Tensor] = []

        if mm_orig is not None:
            if h_spec_orig is not None and h_spec_orig.requires_grad:
                h_leaf = h_spec_orig.detach().requires_grad_(True)
                leaf_sources.append(h_spec_orig)
                leaf_clones.append(h_leaf)
            else:
                h_leaf = h_spec_orig

            mm_img = copy.copy(mm_orig["image"])
            po = mm_img.pooler_output
            if isinstance(po, tuple):
                new_po = []
                for t in po:
                    if t.requires_grad:
                        tl = t.detach().requires_grad_(True)
                        leaf_sources.append(t)
                        leaf_clones.append(tl)
                        new_po.append(tl)
                    else:
                        new_po.append(t)
                mm_img.pooler_output = tuple(new_po)
            elif torch.is_tensor(po) and po.requires_grad:
                tl = po.detach().requires_grad_(True)
                leaf_sources.append(po)
                leaf_clones.append(tl)
                mm_img.pooler_output = tl

            ds = getattr(mm_img, "deepstack_features", None)
            if ds is not None:
                new_ds = []
                for layer_ds in ds:
                    if isinstance(layer_ds, (list, tuple)):
                        nl = []
                        for t in layer_ds:
                            if t.requires_grad:
                                tl = t.detach().requires_grad_(True)
                                leaf_sources.append(t)
                                leaf_clones.append(tl)
                                nl.append(tl)
                            else:
                                nl.append(t)
                        new_ds.append(type(layer_ds)(nl))
                    else:
                        new_ds.append(layer_ds)
                mm_img.deepstack_features = type(ds)(new_ds)
            mm_leaf: dict | None = {**mm_orig, "image": mm_img}
        else:
            h_leaf = h_spec_orig
            mm_leaf = None

        def _slice_mm(mm_d: dict | None, idx_list: list[int]):
            if mm_d is None:
                return None
            img = copy.copy(mm_d["image"])
            if isinstance(img.pooler_output, tuple):
                img.pooler_output = tuple(img.pooler_output[i] for i in idx_list)
            ds_cur = getattr(img, "deepstack_features", None)
            if ds_cur is not None:
                img.deepstack_features = type(ds_cur)(
                    tuple(layer_ds[i] for i in idx_list) if isinstance(layer_ds, (list, tuple)) else layer_ds
                    for layer_ds in ds_cur
                )
            return {**mm_d, "image": img}

        def _slice_vis(vk: dict[str, torch.Tensor], idx_list: list[int]):
            if len(idx_list) == b:
                return vk
            if "pixel_values" in vk and "image_grid_thw" not in vk:
                return {**vk, "pixel_values": vk["pixel_values"][idx_list]}
            # Fallback cho Qwen khi mm_out=None (không xảy ra với Qwen3-VL)
            return self.adapter.prepare_vision_inputs(
                (x_vlm if x_vlm is not None else x_rgb)[idx_list]
            )

        # Prefix KV-cache cho train: prefill phần chung (system + khối ảnh/forensic) 1 lần, tách K/V thành leaf;
        # mỗi truy vấn chỉ chạy phần đuôi rồi backward ngay (gradient tích lũy ở K/V leaves). Cuối hàm đẩy 1 lần
        # từ K/V về prefix -> `h_leaf` / `mm_leaf` -> ForensicProjector & Vision LoRA. Gradient trùng cách cũ khi
        # lora_dropout=0; khi dropout>0 các truy vấn dùng chung 1 mask dropout trên prefix (cùng kỳ vọng, khác phương sai).
        kv_src: list[torch.Tensor] = []
        kv_leaf: list[tuple[torch.Tensor, torch.Tensor]] = []
        use_prefix_kv = self._prefix_kv_train_enabled(mm_leaf)
        if use_prefix_kv:
            from transformers import DynamicCache

            pre_kw, rope_deltas = self._s1_prefix_inputs(b, dev, vis_kw, h_leaf)
            pre_t = pre_kw["input_ids"]
            mm_pre = mm_leaf
            if self.fusion_mode == "residual" and h_leaf is not None:
                _, spatial_n = ForensicProjector.split_tokens(h_leaf)
                mm_pre = self.adapter.apply_residual_to_mm_outputs(mm_leaf, spatial_n)
            extra_pre = {k: v for k, v in vis_kw.items() if k != "pixel_values"}
            with self._s1_section("llm_prefix_fwd"), self._fusion_context(h_leaf, use_residual_visual_hook=False):
                pre_out = self.vlm(**pre_kw, **extra_pre, mm_encoder_outputs=mm_pre, use_cache=True, logits_to_keep=1)
            pre_cache = pre_out.past_key_values
            l_pre = int(pre_t.shape[1])
            for layer in pre_cache.layers:
                pair = []
                for t in (layer.keys, layer.values):
                    if t.requires_grad:
                        tl = t.detach().requires_grad_(True)
                        kv_src.append(t)
                        pair.append(tl)
                    else:
                        pair.append(t.detach())
                kv_leaf.append((pair[0], pair[1]))
            # Giữ đồ thị prefix qua `kv_src`; bỏ tham chiếu tới cache/output để không giữ thêm bản sao
            del pre_out, pre_cache

        def _run_query_prefix(prompt_txt: str, idx_list: list[int] | None = None):
            n = b if idx_list is None else len(idx_list)
            suf_t = self._s1_suffix_ids(prompt_txt, n, dev)
            l_suf = int(suf_t.shape[1])
            rd = rope_deltas if idx_list is None else rope_deltas[idx_list]
            pos = torch.arange(l_pre, l_pre + l_suf, dtype=torch.long, device=dev).view(1, 1, -1).expand(3, n, -1)
            pos = pos + rd.view(1, n, 1)
            kv = kv_leaf if idx_list is None else [(k[idx_list], v[idx_list]) for k, v in kv_leaf]
            out = self.vlm(
                input_ids=suf_t,
                attention_mask=None,  # không padding: mask nhân quả suy từ cache_position (tránh fast_all -> sync)
                position_ids=pos,
                past_key_values=DynamicCache(ddp_cache_data=kv),
                use_cache=True,
                logits_to_keep=1,
            )
            last = out.logits[:, -1, :].float()
            return last[:, self.yes_id] - last[:, self.no_id], last

        def _run_query(prompt_txt: str, idx_list: list[int] | None = None):
            with self._s1_section("llm_query_fwd"):
                return _run_query_inner(prompt_txt, idx_list)

        def _run_query_inner(prompt_txt: str, idx_list: list[int] | None = None):
            if use_prefix_kv:
                return _run_query_prefix(prompt_txt, idx_list)
            if idx_list is None:
                seq_kw = self.build_direct_batch(b, dev, prompt=prompt_txt)
                out = self._forward_with_mm(seq_kw, h_leaf, vis_kw, mm_leaf, logits_to_keep=1)
            else:
                h_sub = h_leaf[idx_list] if h_leaf is not None else None
                mm_sub = _slice_mm(mm_leaf, idx_list)
                vk_sub = _slice_vis(vis_kw, idx_list)
                seq_kw = self.build_direct_batch(len(idx_list), dev, prompt=prompt_txt)
                out = self._forward_with_mm(seq_kw, h_sub, vk_sub, mm_sub, logits_to_keep=1)
            last = out.logits[:, -1, :].float()
            return last[:, self.yes_id] - last[:, self.no_id], last

        # Gộp nhiều truy vấn đuôi vào 1 lượt forward/backward (chiều batch, left-pad) khi dùng prefix KV: truy vấn
        # đuôi ~46 token bị chặn bởi chi phí cố định mỗi lượt gọi (Python HF/PEFT + launch kernel), không phải FLOPs.
        def _run_queries_prefix(prompts: list[str]):
            sufs = [self._s1_suffix_list(p) for p in prompts]
            nq = len(sufs)
            if nq == 1:
                return [_run_query_prefix(prompts[0])]
            l_max = max(len(sf) for sf in sufs)
            n = nq * b
            pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
            ids = torch.full((n, l_max), int(pad_id), dtype=torch.long, device=dev)
            attn = torch.zeros((n, l_pre + l_max), dtype=torch.long, device=dev)
            attn[:, :l_pre] = 1
            pos1 = torch.full((n, l_max), l_pre, dtype=torch.long, device=dev)
            for qi, sf in enumerate(sufs):
                ls = len(sf)
                r0, r1 = qi * b, (qi + 1) * b
                ids[r0:r1, l_max - ls:] = torch.tensor(sf, dtype=torch.long, device=dev)
                attn[r0:r1, l_pre + l_max - ls:] = 1
                pos1[r0:r1, l_max - ls:] = torch.arange(l_pre, l_pre + ls, dtype=torch.long, device=dev)
            pos = pos1.unsqueeze(0).expand(3, n, l_max) + rope_deltas.repeat(nq).view(1, n, 1)
            kv = [(k.repeat(nq, 1, 1, 1), v.repeat(nq, 1, 1, 1)) for k, v in kv_leaf]
            out = self.vlm(
                input_ids=ids, attention_mask=attn, position_ids=pos,
                past_key_values=DynamicCache(ddp_cache_data=kv), use_cache=True, logits_to_keep=1,
            )
            last = out.logits[:, -1, :].float()
            z = last[:, self.yes_id] - last[:, self.no_id]
            return [(z[qi * b:(qi + 1) * b], last[qi * b:(qi + 1) * b]) for qi in range(nq)]

        queries: list[tuple[str, str]] = [("global", DIRECT_PROMPT)]
        if cfg.use_part_probing:
            queries += [(r, PART_PROMPTS[r]) for r in VALID_REGIONS]
        q_batch = max(1, min(int(getattr(cfg, "s1_query_batch", 1)), len(queries))) if use_prefix_kv else 1
        chunks = [queries[i:i + q_batch] for i in range(0, len(queries), q_batch)]

        vocab_tgt = torch.where(y_hard == 1, self.yes_id, self.no_id)
        f32 = dict(device=dev, dtype=torch.float32)
        zero = torch.zeros((), **f32)
        bce_g_t = zero
        loss_g_t = zero
        part_norm_t = zero   # tổng BCE đã chuẩn hóa / 4 (dùng cho backward)
        part_sum_t = zero    # tổng BCE thô / 4 (log)
        mil_norm_t = zero
        mil_sum_t = zero
        finite_terms: list[torch.Tensor] = []
        part_logits_det: dict[str, torch.Tensor] = {}
        n_gt = 0
        n_rf = 0
        mil_on = False
        if cfg.use_part_probing:
            # Quyết định luồng điều khiển bằng bản CPU của nhãn (không đọc GPU)
            hg_host = (host_has_part_gt if host_has_part_gt is not None else has_part_gt).detach().to("cpu").bool()
            yh_host = (host_y_hard if host_y_hard is not None else y_hard).detach().to("cpu")
            rf_host = (~hg_host) & (yh_host == 1)
            n_gt = int(hg_host.sum())
            n_rf = int(rf_host.sum())
            # Trọng số mask thay cho chỉ số boolean (`z[has_gt]` gọi nonzero -> sync); cùng giá trị tổng
            has_gt_f = has_part_gt.bool().to(torch.float32)
            raw_fake_f = ((~has_part_gt.bool()) & (y_hard == 1)).to(torch.float32)
            rep_mask = is_rep.bool() if is_rep is not None else (part_targets.max(dim=1).values > 0.5)
            # Mẫu số cố định = kỳ vọng số mẫu có GT vùng (real + rep = 3/4 batch). Không kẹp >= 1: với batch_size=1
            # (mọi config Stage 1) kẹp làm part loss yếu đi 25% so với trọng số thiết kế.
            denom_gt = max(float(part_frac), 1e-6) * float(b)
            # Chuẩn hóa theo kỳ vọng số mẫu raw fake trong macro-batch (`mil_frac` * batch) để bất biến với batch_size
            denom_rf = max(float(mil_frac), 1e-6) * float(b)
            mil_on = n_rf > 0 and cfg.s1_mil_loss_weight > 0.0
        mil_done = False

        for chunk in chunks:
            with self._s1_section("llm_query_fwd"):
                if use_prefix_kv:
                    outs = _run_queries_prefix([pt for _, pt in chunk])
                else:
                    outs = [_run_query_inner(pt) for _, pt in chunk]
            loss_terms: list[torch.Tensor] = []
            z_live: dict[str, torch.Tensor] = {}
            for (key, _), (z_q, last_q) in zip(chunk, outs):
                if key == "global":
                    bce_g = F.binary_cross_entropy_with_logits(z_q, y_soft)
                    ce_vocab = F.cross_entropy(last_q, vocab_tgt)
                    loss_g = bce_g + float(cfg.s1_vocab_ce_weight) * ce_vocab
                    loss_terms.append(loss_g)
                    finite_terms.append(loss_g.detach())
                    bce_g_t = bce_g.detach()
                    loss_g_t = loss_g.detach()
                    continue
                i = VALID_REGIONS.index(key)
                part_logits_det[key] = z_q.detach()
                z_live[key] = z_q
                if n_gt > 0 and cfg.s1_part_loss_weight > 0.0:
                    t_i = part_targets[:, i]
                    w_rep_i = torch.where(t_i > 0.5, w_part_pos[i], w_part_neg[i])
                    w_i = torch.where(rep_mask, w_rep_i, torch.full_like(t_i, float(w_real))) * has_gt_f
                    bce_sum_i = F.binary_cross_entropy_with_logits(z_q, t_i, weight=w_i, reduction="sum")
                    bce_i = bce_sum_i / denom_gt
                    loss_terms.append((float(cfg.s1_part_loss_weight) / len(VALID_REGIONS)) * bce_i)
                    finite_terms.append(bce_i.detach())
                    part_norm_t = part_norm_t + bce_i.detach() / len(VALID_REGIONS)
                    part_sum_t = part_sum_t + bce_sum_i.detach() / len(VALID_REGIONS)
            # MIL max-part gộp ngay vào lượt này khi đủ 4 part (logit max-part chính là logit part đã có)
            if mil_on and len(z_live) == len(VALID_REGIONS):
                z_mat = torch.stack([z_live[r] for r in VALID_REGIONS], dim=1)
                z_max = z_mat.gather(1, z_mat.detach().argmax(dim=1, keepdim=True)).squeeze(1)
                bce_sum_m = F.binary_cross_entropy_with_logits(
                    z_max, torch.ones_like(z_max), weight=raw_fake_f, reduction="sum"
                )
                bce_m = bce_sum_m / denom_rf
                loss_terms.append(float(cfg.s1_mil_loss_weight) * bce_m)
                finite_terms.append(bce_m.detach())
                mil_norm_t = mil_norm_t + bce_m.detach()
                mil_sum_t = mil_sum_t + bce_sum_m.detach()
                mil_done = True
            if loss_terms:
                loss_chunk = loss_terms[0]
                for t in loss_terms[1:]:
                    loss_chunk = loss_chunk + t
                if loss_chunk.requires_grad:
                    with self._s1_section("llm_query_bwd"):
                        (loss_chunk * float(loss_scale)).backward()
            del outs, loss_terms, z_live

        if mil_on and not mil_done:
            # Cần argmax trên GPU để chọn prompt -> 1 lần sync, chỉ ở micro-batch có raw fake
            rf_idx = rf_host.nonzero(as_tuple=False).flatten().tolist()
            z_mat = torch.stack([part_logits_det[r] for r in VALID_REGIONS], dim=1)  # [B, 4]
            k_star = z_mat[rf_idx].argmax(dim=1).tolist()
            by_k: dict[int, list[int]] = {}
            for row_i, kv in zip(rf_idx, k_star):
                by_k.setdefault(int(kv), []).append(int(row_i))
            for kv, rows in by_k.items():
                z_m, _ = _run_query(PART_PROMPTS[VALID_REGIONS[kv]], idx_list=rows)
                bce_sum_m = F.binary_cross_entropy_with_logits(z_m, torch.ones_like(z_m), reduction="sum")
                bce_m = bce_sum_m / denom_rf
                finite_terms.append(bce_m.detach())
                with self._s1_section("llm_query_bwd"):
                    (bce_m * float(cfg.s1_mil_loss_weight) * float(loss_scale)).backward()
                mil_norm_t = mil_norm_t + bce_m.detach()
                mil_sum_t = mil_sum_t + bce_sum_m.detach()
                del z_m

        part_bce_t = part_sum_t / n_gt if n_gt > 0 else zero
        mil_bce_t = mil_sum_t / n_rf if mil_on else zero
        loss_total_t = loss_g_t
        if cfg.use_part_probing:
            loss_total_t = loss_total_t + float(cfg.s1_part_loss_weight) * part_bce_t
            if mil_on:
                loss_total_t = loss_total_t + float(cfg.s1_mil_loss_weight) * mil_bce_t
        finite_t = torch.isfinite(torch.stack(finite_terms)).all() if finite_terms else torch.ones((), dtype=torch.bool, device=dev)
        n_part_log = n_gt if cfg.use_part_probing else 0
        n_mil_log = n_rf if mil_on else 0

        # Prefix KV: đẩy gradient tích lũy ở K/V leaves ngược qua prefix (LLM LoRA trên token ảnh/forensic)
        # về `h_leaf` / `mm_leaf`; phải chạy TRƯỚC bước đẩy leaves bên dưới.
        if kv_src:
            kv_leaf_flat = [t for pair in kv_leaf for t in pair if t.requires_grad]
            kv_pairs = [(s, l.grad) for s, l in zip(kv_src, kv_leaf_flat) if l.grad is not None]
            if kv_pairs:
                with self._s1_section("llm_prefix_bwd"):
                    torch.autograd.backward([p[0] for p in kv_pairs], [p[1] for p in kv_pairs])
            del kv_pairs, kv_leaf_flat
        kv_src.clear()
        kv_leaf.clear()

        # Đẩy gradient tích lũy ở detached leaves ngược về ForensicProjector & Vision LoRA
        grad_pairs =[(src, cln.grad) for src, cln in zip(leaf_sources, leaf_clones) if cln.grad is not None]
        if grad_pairs:
            with self._s1_section("vision_proj_bwd"):
                torch.autograd.backward([p[0] for p in grad_pairs], [p[1] for p in grad_pairs])

        log_keys = ("loss", "direct_bce", "part_bce", "mil_bce", "part_bce_norm", "mil_bce_norm")
        log_t = torch.stack([loss_total_t, bce_g_t, part_bce_t, mil_bce_t, part_norm_t, mil_norm_t]).detach().float()
        if defer_sync:
            out = {k: log_t[j] for j, k in enumerate(log_keys)}
            out.update({"n_part": n_part_log, "n_mil": n_mil_log, "finite": finite_t})
            return out
        if not bool(finite_t):
            raise FloatingPointError("Stage 1 loss (Global/Part/MIL) không hữu hạn")
        vals = log_t.tolist()
        out = {k: float(vals[j]) for j, k in enumerate(log_keys)}
        out.update({"n_part": n_part_log, "n_mil": n_mil_log})
        return out

    def forward_sft_loss(
        self, x_rgb: torch.Tensor, prompts: list[str], targets: list[str], *, x_vlm: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Cross-Entropy chỉ tính trên phần trả lời của assistant."""
        dev = x_rgb.device
        h_spec = self.compute_forensic_tokens(x_rgb)
        vis_kw = self.adapter.prepare_vision_inputs(x_vlm if x_vlm is not None else x_rgb)
        batch = self.build_sft_batch(prompts, targets, dev)
        with self._fusion_context(h_spec):
            out = self.vlm(**batch, **vis_kw, use_cache=False)
        return out.loss

    @torch.no_grad()
    def generate_rationale(
        self,
        x_rgb: torch.Tensor,
        prompts: list[str],
        *,
        x_vlm: torch.Tensor | None = None,
        num_return_sequences: int = 1,
        do_sample: bool = False,
        temperature: float = 1.0,
        max_new_tokens: int = 120,
    ) -> dict:
        """Rationale Mode: sinh `<think>...</think><regions>[...]</regions><answer>Yes/No</answer>`."""
        was_training = self.training
        self.eval()
        dev = x_rgb.device
        try:
            g = int(num_return_sequences)
            h_spec = self.compute_forensic_tokens(x_rgb)
            x_v_src = x_vlm if x_vlm is not None else x_rgb
            x_rep = x_v_src.repeat_interleave(g, dim=0) if g > 1 else x_v_src
            h_spec_rep = h_spec.repeat_interleave(g, dim=0) if (h_spec is not None and g > 1) else h_spec
            vis_kw = self.adapter.prepare_vision_inputs(x_rep)
            prompts_rep = [p for p in prompts for _ in range(g)] if g > 1 else prompts
            pin = self.build_prompt_batch(prompts_rep, dev, left_pad=True)
            prompt_len = int(pin["input_ids"].shape[1])

            gen_kw: dict = {
                **pin,
                **vis_kw,
                "max_new_tokens": int(max_new_tokens),
                "do_sample": bool(do_sample),
                "num_return_sequences": 1,
                "pad_token_id": int(self.tokenizer.pad_token_id),
                "eos_token_id": list(self.stop_ids) if self.stop_ids else None,
                "return_dict_in_generate": True,
                "output_logits": True,
                "use_cache": True,
                "repetition_penalty": 1.0,
            }
            if do_sample:
                gen_kw.update(temperature=float(temperature), top_k=0, top_p=1.0)
            bad_ids = self.adapter.forbidden_gen_token_ids(self.forensic_pad_id)
            if bad_ids:
                gen_kw["bad_words_ids"] = bad_ids

            with self._fusion_context(h_spec_rep):
                gen_out = self.vlm.generate(**gen_kw)

            full_ids = gen_out.sequences
            gen_ids = full_ids[:, prompt_len:]
            scores = gen_out.logits
            texts = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

            answer_probs: list[float | None] = []
            ans_ids = set(self.yes_ids) | set(self.no_ids)
            yes_t = torch.tensor(self.yes_ids, dtype=torch.long)
            no_t = torch.tensor(self.no_ids, dtype=torch.long)
            for row_idx, txt in enumerate(texts):
                p_fake = None
                if _ANSWER_TAG_RE.search(txt) and scores:
                    pos = self._answer_position(gen_ids[row_idx].tolist(), ans_ids)
                    if pos is not None and pos < len(scores):
                        sc = scores[pos][row_idx].float()
                        z_yes = torch.logsumexp(sc[yes_t.to(sc.device)], dim=0)
                        z_no = torch.logsumexp(sc[no_t.to(sc.device)], dim=0)
                        p_fake = float(torch.sigmoid(z_yes - z_no).item())
                answer_probs.append(p_fake)

            gen_mask = self._generation_mask(gen_ids)
            full_mask = torch.cat([pin["attention_mask"], gen_mask], dim=1)
            return {
                "texts": texts,
                "gen_ids": gen_ids,
                "gen_mask": gen_mask,
                "full_ids": full_ids,
                "full_mask": full_mask,
                "prompt_len": prompt_len,
                "answer_probs": answer_probs,
            }
        finally:
            self.train(was_training)

    def _answer_position(self, row_toks: list[int], ans_ids: set[int]) -> int | None:
        for t_idx in range(len(row_toks) - 1, -1, -1):
            if row_toks[t_idx] not in ans_ids:
                continue
            prefix = self.tokenizer.decode(row_toks[:t_idx], skip_special_tokens=True)
            if prefix.rstrip().endswith("<answer>"):
                return t_idx
        return None

    def _generation_mask(self, gen_ids: torch.Tensor) -> torch.Tensor:
        if not self.stop_ids:
            pad_id = self.tokenizer.pad_token_id
            return (gen_ids != int(pad_id)).long() if pad_id is not None else torch.ones_like(gen_ids)
        stop = torch.tensor(self.stop_ids, dtype=gen_ids.dtype, device=gen_ids.device)
        is_stop = torch.isin(gen_ids, stop)
        cum = is_stop.long().cumsum(dim=1)
        return ((cum == 0) | (is_stop & (cum == 1))).long()

    def sequence_logprobs(
        self,
        x_rgb: torch.Tensor,
        full_ids: torch.Tensor,
        full_mask: torch.Tensor,
        prompt_len: int,
        *,
        x_vlm: torch.Tensor | None = None,
        group_size: int = 1,
        reference: bool = False,
        precomputed_h_spec: torch.Tensor | None = None,
        precomputed_mm_out: dict | None = None,
    ) -> torch.Tensor:
        """Log-xác suất từng token sinh ra [B*G, L_gen] cho GRPO policy loss & KL reference."""
        if reference:
            with torch.no_grad(), self._reference_weights():
                return self._sequence_logprobs_impl(
                    x_rgb, full_ids, full_mask, prompt_len, group_size,
                    self.projector_ref, x_vlm=x_vlm,
                    precomputed_h_spec=precomputed_h_spec, precomputed_mm_out=precomputed_mm_out,
                )
        return self._sequence_logprobs_impl(
            x_rgb, full_ids, full_mask, prompt_len, group_size, None,
            x_vlm=x_vlm, precomputed_h_spec=precomputed_h_spec, precomputed_mm_out=precomputed_mm_out,
        )

    def _sequence_logprobs_impl(
        self, x_rgb, full_ids, full_mask, prompt_len, group_size, projector,
        *, x_vlm=None, precomputed_h_spec=None, precomputed_mm_out=None,
    ):
        n_gen = int(full_ids.shape[1]) - int(prompt_len)
        if n_gen <= 0:
            return full_ids.new_zeros((full_ids.shape[0], 0), dtype=torch.float32)

        h_spec = precomputed_h_spec if precomputed_h_spec is not None else self.compute_forensic_tokens(x_rgb, projector=projector)
        if h_spec is not None and group_size > 1 and h_spec.shape[0] != full_ids.shape[0]:
            h_spec_rep = h_spec.repeat_interleave(group_size, dim=0)
        else:
            h_spec_rep = h_spec

        x_v_src = x_vlm if x_vlm is not None else x_rgb
        x_rep = x_v_src.repeat_interleave(group_size, dim=0) if group_size > 1 else x_v_src
        vis_kw = self.adapter.prepare_vision_inputs(x_rep)
        seq_extra = self.adapter.prepare_sequence_kwargs(full_ids)

        if precomputed_mm_out is not None:
            mm_rep = precomputed_mm_out
            if group_size > 1:
                img = copy.copy(mm_rep["image"])
                if isinstance(img.pooler_output, tuple):
                    img.pooler_output = tuple(t for t in img.pooler_output for _ in range(group_size))
                ds = getattr(img, "deepstack_features", None)
                if ds is not None:
                    img.deepstack_features = type(ds)(
                        tuple(t for t in layer_ds for _ in range(group_size))
                        if isinstance(layer_ds, (list, tuple)) else layer_ds
                        for layer_ds in ds
                    )
                mm_rep = {**mm_rep, "image": img}
            if self.fusion_mode == "residual" and h_spec_rep is not None:
                _, spatial_n = ForensicProjector.split_tokens(h_spec_rep)
                mm_rep = self.adapter.apply_residual_to_mm_outputs(mm_rep, spatial_n)
            extra = {k: v for k, v in vis_kw.items() if k != "pixel_values"}
            with self._fusion_context(h_spec_rep, use_residual_visual_hook=False):
                out = self.vlm(
                    input_ids=full_ids, attention_mask=full_mask,
                    **seq_extra, **extra, mm_encoder_outputs=mm_rep,
                    use_cache=False, logits_to_keep=n_gen + 1,
                )
        else:
            with self._fusion_context(h_spec, use_residual_visual_hook=True):
                out = self.vlm(
                    input_ids=full_ids, attention_mask=full_mask,
                    **seq_extra, **vis_kw,
                    use_cache=False, logits_to_keep=n_gen + 1,
                )

        logits = out.logits[:, -(n_gen + 1):-1, :].float()
        target_ids = full_ids[:, prompt_len:]
        tok_logit = logits.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        return tok_logit - torch.logsumexp(logits, dim=-1)

    def save_trainable(self, out_dir: Path, *, selected_adapters: list[str] | None = None) -> None:
        """Lưu `projector.pt` + các PEFT adapter trong `lora_adapter/` + `meta.json`."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.projector is not None:
            torch.save(self.projector.state_dict(), out_dir / "projector.pt")
        adapters: list[str] = []
        adapter_dir = out_dir / "lora_adapter"
        if adapter_dir.exists():
            shutil.rmtree(adapter_dir)
        if hasattr(self.vlm, "save_pretrained"):
            if hasattr(self.vlm, "peft_config"):
                self.vlm.save_pretrained(adapter_dir, selected_adapters=selected_adapters)
                adapters = list(selected_adapters) if selected_adapters is not None else list(self.vlm.peft_config.keys())
            else:
                self.vlm.save_pretrained(adapter_dir)
        meta = {
            "vlm_family": self.adapter.family,
            "vlm_class": self.cfg.vlm_class,
            "vlm_name": self.cfg.vlm_name,
            "vlm_commit": self.vlm_commit,
            "vlm_image_size": getattr(self.adapter, "img_size", None),
            "use_specialist": self.cfg.use_specialist,
            "use_mask_channel": self.cfg.use_mask_channel,
            "fusion_mode": self.fusion_mode,
            "projector_downsample": self.cfg.projector_downsample,
            "specialist_tap_layers": list(self.cfg.specialist_tap_layers),
            "vision_lora_targets": list(self.cfg.vision_lora_targets),
            "vision_lora_last_k": self.cfg.vision_lora_last_k,
            "dual_adapter": self.cfg.dual_adapter,
            "adapters": adapters,
            "n_forensic_tokens": self.n_forensic_tokens,
            "n_image_tokens": self.adapter.n_image_tokens,
            "specialist_provenance": self.specialist.provenance if self.specialist is not None else {},
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def available_adapters_in_ckpt(self, ckpt_dir: Path) -> list[str]:
        adapter_dir = Path(ckpt_dir) / "lora_adapter"
        if not adapter_dir.exists():
            return []
        found = [
            p.name for p in sorted(adapter_dir.iterdir())
            if p.is_dir() and ((p / "adapter_model.safetensors").exists() or (p / "adapter_model.bin").exists())
        ]
        if found:
            return found
        if (adapter_dir / "adapter_model.safetensors").exists() or (adapter_dir / "adapter_model.bin").exists():
            return [self.active_adapter]
        return []

    def load_trainable(self, ckpt_dir: Path, *, adapters: tuple[str, ...] | None = None) -> None:
        ckpt_dir = Path(ckpt_dir)
        meta_path = ckpt_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for key, cur in (
                ("vlm_name", self.cfg.vlm_name),
                ("vlm_family", self.adapter.family),
                ("fusion_mode", self.fusion_mode),
            ):
                if meta.get(key) is not None and meta[key] != cur:
                    raise ValueError(f"Checkpoint {ckpt_dir} có {key}={meta[key]!r}, khác model hiện tại {cur!r}")
        if self.projector is not None:
            p_path = ckpt_dir / "projector.pt"
            if not p_path.exists():
                raise FileNotFoundError(f"Thiếu {p_path}")
            self.projector.load_state_dict(torch.load(p_path, map_location="cpu", weights_only=True))

        adapter_dir = ckpt_dir / "lora_adapter"
        if adapter_dir.exists() and hasattr(self.vlm, "peft_config"):
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            to_load = list(adapters) if adapters is not None else self.available_adapters_in_ckpt(ckpt_dir)
            if not to_load:
                raise FileNotFoundError(f"Không thấy adapter_model trong {adapter_dir}")
            for ad_name in to_load:
                if ad_name not in self.vlm.peft_config:
                    continue
                sub = adapter_dir / ad_name
                src_dir = sub if sub.is_dir() else adapter_dir
                sf = src_dir / "adapter_model.safetensors"
                bn = src_dir / "adapter_model.bin"
                if sf.exists():
                    sd = load_file(str(sf), device="cpu")
                elif bn.exists():
                    sd = torch.load(bn, map_location="cpu", weights_only=True)
                else:
                    raise FileNotFoundError(f"Không thấy adapter_model cho {ad_name!r} trong {src_dir}")
                res = set_peft_model_state_dict(self.vlm, sd, adapter_name=ad_name)
                unexpected = list(getattr(res, "unexpected_keys", []) or [])
                all_adapters = set(self.vlm.peft_config.keys())
                other_tags = tuple(f".{a}." for a in all_adapters if a != ad_name)
                missing_lora = [
                    k for k in (getattr(res, "missing_keys", []) or [])
                    if "lora_" in k and not any(tag in k for tag in other_tags)
                ]
                if unexpected or missing_lora:
                    raise RuntimeError(
                        f"LoRA checkpoint {src_dir} ({ad_name}) không khớp model hiện tại: "
                        f"{len(unexpected)} unexpected key (vd. {unexpected[:3]}), "
                        f"{len(missing_lora)} LoRA key thiếu (vd. {missing_lora[:3]}); "
                        f"kiểm `lora_targets`/`vision_lora_targets`/`vlm_name` của run nguồn"
                    )


__all__ = [
    "CompFFDMLLM",
    "DIRECT_PROMPT",
    "FORENSIC_PAD_TOKEN",
    "PART_PROMPTS",
    "RATIONALE_PROMPTS",
    "load_tokenizer",
    "qwen_patchify",
]
