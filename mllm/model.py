"""`CompFFDMLLM`: nối `FrozenSpecialist` (`raw_rep_filt`) + `ForensicProjector` + backbone MLLM/LLM bất kỳ
(chọn hoàn toàn bằng YAML thông qua `mllm.backbones`: `qwen_vl`, `llava`, `gemma3`, `causal_lm`, ...).

Cơ chế tiêm token không phụ thuộc họ LLM:
- Dùng 1 token đặc biệt `<|forensic_pad|>` (lặp `n_tokens = 67` lần trong `input_ids`) và hook prefill tạm trên
  `embed_tokens` trong context manager `_forensic_context(h_spec)` để `masked_scatter` `H_spec` vào đúng vị trí.
- Mọi khác biệt giữa các họ backbone (nạp class, tiền xử lý ảnh, kwargs chuỗi như `mm_token_type_ids`/`token_type_ids`,
  định dạng chat, danh sách module vision đóng băng, token cấm khi `generate`) đều được tách gọn sang `BaseVLMAdapter`.

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

import contextlib
import copy
import json
import re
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
)
from .config import MLLMConfig
from .projector import ForensicProjector
from .specialist import FrozenSpecialist

FORENSIC_PAD_TOKEN = "<|forensic_pad|>"

DIRECT_PROMPT = (
    "Inspect this facial image carefully for any signs of digital manipulation, "
    "face swapping, expression reenactment, or local blending artifacts. "
    "Is this face manipulated (fake)? Answer with a single word: Yes or No."
)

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
    """Tập token dừng: `tokenizer.eos_token_id`, `generation_config.eos_token_id` (int hoặc list) và token kết thúc
    lượt của chat template (`<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`...) nếu tokenizer có."""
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
    """Layer được tính là phủ khi token mixer (self_attn / linear_attn ...) có LoRA; LoRA chỉ ở MLP không đủ.
    Layer không có mixer nhận diện được thì chỉ cần có LoRA ở bất kỳ đâu."""
    mixers = [getattr(layer, n) for n in _MIXER_NAMES if isinstance(getattr(layer, n, None), nn.Module)]
    return any(_has_lora(m) for m in mixers) if mixers else _has_lora(layer)


def lora_coverage(vlm: nn.Module) -> float:
    """Tỉ lệ decoder layer của LLM (bỏ nhánh vision/audio) có LoRA trên token mixer. Trả 0.0 nếu không thấy layer."""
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
    """Mô hình hợp nhất đa backbone: Frozen `raw_rep_filt` + Trainable `ForensicProjector` + MLLM/LLM (LoRA/QLoRA)."""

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

        # Đóng băng toàn bộ base VLM/LLM trước khi gắn LoRA
        for p in base_vlm.parameters():
            p.requires_grad_(False)

        self.forensic_pad_id = ensure_forensic_token(tokenizer, base_vlm) if cfg.use_specialist else None
        self.yes_id = _single_token_id(tokenizer, cfg.answer_yes)
        self.no_id = _single_token_id(tokenizer, cfg.answer_no)
        self.yes_ids = _answer_variant_ids(tokenizer, cfg.answer_yes)
        self.no_ids = _answer_variant_ids(tokenizer, cfg.answer_no)
        self.stop_ids = collect_stop_ids(tokenizer, getattr(base_vlm, "generation_config", None))
        # Snapshot π_ref cho GRPO (đặt bởi `snapshot_reference()`); không lưu vào checkpoint
        self._ref_lora: dict[str, torch.Tensor] | None = None
        self.projector_ref: ForensicProjector | None = None
        self.llm_dim = hidden_size_of(base_vlm)

        if cfg.grad_checkpointing:
            base_vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base_vlm.enable_input_require_grads()

        if apply_lora:
            from peft import LoraConfig, get_peft_model

            targets = list(cfg.lora_targets)
            if cfg.freeze_vlm_vision and self.adapter.has_vision:
                lm_targets = []
                for name, mod in base_vlm.named_modules():
                    if self.adapter.is_vision_param_name(name):
                        continue
                    leaf = name.split(".")[-1]
                    if leaf in targets and isinstance(mod, nn.Linear):
                        lm_targets.append(name)
                if not lm_targets:
                    raise ValueError(f"Không tìm thấy module LoRA nào trong nhánh LLM khớp {targets}")
                lcfg = LoraConfig(
                    r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                    target_modules=lm_targets, bias="none",
                )
            else:
                lcfg = LoraConfig(
                    r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                    target_modules=targets, bias="none",
                )
            self.vlm = get_peft_model(base_vlm, lcfg)
            _warn_low_lora_coverage(self.vlm, targets)
        else:
            self.vlm = base_vlm

        if cfg.freeze_vlm_vision:
            for vm in self.adapter.vision_modules(self.vlm):
                for p in vm.parameters():
                    p.requires_grad_(False)
                vm.eval()

        # Specialist + Projector
        self.specialist: FrozenSpecialist | None = None
        self.projector: ForensicProjector | None = None
        if cfg.use_specialist:
            if specialist is None:
                specialist = FrozenSpecialist(
                    cfg.specialist_run, use_mask_channel=cfg.use_mask_channel,
                    data_root=cfg.data_root, device=device,
                )
            self.specialist = specialist
            self.projector = ForensicProjector(
                in_dim=specialist.dim, llm_dim=self.llm_dim, grid=specialist.grid,
                with_mask=cfg.use_mask_channel,
            )
            if device is not None:
                self.projector = self.projector.to(device)
        self.n_forensic_tokens = self.projector.n_tokens if self.projector is not None else 0

    def train(self, mode: bool = True):
        super().train(mode)
        if self.specialist is not None:
            self.specialist.eval()
        if self.cfg.freeze_vlm_vision:
            for vm in self.adapter.vision_modules(self.vlm):
                vm.eval()
        return self

    def trainable_param_groups(self, lr_proj: float, lr_lora: float, weight_decay: float) -> list[dict]:
        groups = []
        if self.projector is not None:
            p_proj = [p for p in self.projector.parameters() if p.requires_grad]
            if p_proj:
                groups.append({"params": p_proj, "lr": lr_proj, "weight_decay": weight_decay})
        p_lora = [p for p in self.vlm.parameters() if p.requires_grad]
        if p_lora:
            groups.append({"params": p_lora, "lr": lr_lora, "weight_decay": weight_decay})
        if not groups:
            raise RuntimeError("CompFFDMLLM không có tham số nào requires_grad=True")
        return groups

    def compute_forensic_tokens(self, x_rgb: torch.Tensor, *, projector: ForensicProjector | None = None
                                ) -> torch.Tensor | None:
        if not self.cfg.use_specialist:
            return None
        proj = projector if projector is not None else self.projector
        assert self.specialist is not None and proj is not None
        sp = self.specialist(x_rgb)
        return proj(sp["cls"], sp["patch_last"], sp["mask_prob"])

    # ------------------------------------------------------------------ π_ref cho GRPO
    def snapshot_reference(self) -> None:
        """Chụp trạng thái hiện tại (LoRA + projector) làm chính sách tham chiếu π_ref cho KL ở Stage 2.

        Gọi NGAY sau khi nạp checkpoint Stage 1 -> π_ref = π_Stage1 (không phải base LLM chưa từng thấy forensic
        token). Chi phí: 1 bản sao LoRA (+ 1 bản sao tạm khi hoán đổi) và 1 projector, cỡ vài chục MB."""
        self._ref_lora = {n: p.detach().clone() for n, p in self.vlm.named_parameters() if p.requires_grad}
        if not self._ref_lora:
            raise RuntimeError("snapshot_reference: không có tham số LoRA nào requires_grad=True")
        if self.projector is not None:
            self.projector_ref = copy.deepcopy(self.projector)
            for p in self.projector_ref.parameters():
                p.requires_grad_(False)
            self.projector_ref.eval()

    @contextlib.contextmanager
    def _reference_weights(self):
        """Tạm chép trọng số LoRA của π_ref vào mô hình (no_grad, eval để tắt dropout), rồi khôi phục."""
        if self._ref_lora is None:
            raise RuntimeError("Chưa có π_ref: gọi `model.snapshot_reference()` sau khi nạp checkpoint Stage 1")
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
            if self.cfg.freeze_vlm_vision:
                for vm in self.adapter.vision_modules(self.vlm):
                    vm.eval()

    @contextlib.contextmanager
    def _forensic_context(self, h_spec: torch.Tensor | None):
        """Tiêm `h_spec` [B, n_forensic, d_L] vào đúng các vị trí `<|forensic_pad|>` ở bước prefill."""
        if h_spec is None or self.forensic_pad_id is None:
            yield
            return
        pad_id = self.forensic_pad_id
        emb_layer = self.vlm.get_input_embeddings()
        n_tok = int(h_spec.shape[1])

        def _hook(_mod, args, output):
            input_ids = args[0]
            if input_ids.ndim != 2 or input_ids.shape[1] < n_tok:
                return output
            mask = input_ids == pad_id
            if not mask.any():
                return output
            b_cur = input_ids.shape[0]
            b_src = h_spec.shape[0]
            src = h_spec
            if b_cur != b_src:
                if b_cur % b_src != 0:
                    raise RuntimeError(f"Batch generate {b_cur} không chia hết cho batch forensic {b_src}")
                src = h_spec.repeat_interleave(b_cur // b_src, dim=0)
            src = src.to(device=output.device, dtype=output.dtype)
            if int(mask.sum()) * output.shape[-1] != src.numel():
                raise RuntimeError(
                    f"Số vị trí <|forensic_pad|> ({int(mask.sum())}) != số forensic token ({src.shape[0] * src.shape[1]})"
                )
            return output.masked_scatter(mask.unsqueeze(-1), src.reshape(-1, output.shape[-1]))

        handle = emb_layer.register_forward_hook(_hook)
        try:
            yield
        finally:
            handle.remove()

    def _encode_prompt(self, prompt_text: str, target_text: str | None = None, *,
                       assistant_prefix: str = "") -> tuple[list[int], int]:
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

    def forward_direct_logit(self, x_rgb: torch.Tensor, *, prompt: str = DIRECT_PROMPT) -> dict[str, torch.Tensor]:
        """Direct Mode (1 bước forward): trả `logit = z_Yes - z_No` (float32) cùng `last_logits` [B, V]."""
        dev = x_rgb.device
        b = x_rgb.shape[0]
        h_spec = self.compute_forensic_tokens(x_rgb)
        vis_kw = self.adapter.prepare_vision_inputs(x_rgb)
        seq_kw = self.build_direct_batch(b, dev, prompt=prompt)
        with self._forensic_context(h_spec):
            out = self.vlm(**seq_kw, **vis_kw, use_cache=False, logits_to_keep=1)
        last = out.logits[:, -1, :].float()
        z_yes = last[:, self.yes_id]
        z_no = last[:, self.no_id]
        return {"logit": z_yes - z_no, "yes_logit": z_yes, "no_logit": z_no, "last_logits": last}

    def forward_sft_loss(self, x_rgb: torch.Tensor, prompts: list[str], targets: list[str]) -> torch.Tensor:
        """Pha 1b Format/Region Warm-up: Cross-Entropy chỉ tính trên phần trả lời của assistant."""
        dev = x_rgb.device
        h_spec = self.compute_forensic_tokens(x_rgb)
        vis_kw = self.adapter.prepare_vision_inputs(x_rgb)
        batch = self.build_sft_batch(prompts, targets, dev)
        with self._forensic_context(h_spec):
            out = self.vlm(**batch, **vis_kw, use_cache=False)
        return out.loss

    @torch.no_grad()
    def generate_rationale(self, x_rgb: torch.Tensor, prompts: list[str], *,
                           num_return_sequences: int = 1, do_sample: bool = False,
                           temperature: float = 1.0, max_new_tokens: int = 120) -> dict:
        """Rationale Mode: sinh `<think>...</think><regions>[...]</regions><answer>Yes/No</answer>`."""
        was_training = self.training
        self.eval()
        dev = x_rgb.device
        try:
            g = int(num_return_sequences)
            h_spec = self.compute_forensic_tokens(x_rgb)
            x_rep = x_rgb.repeat_interleave(g, dim=0) if g > 1 else x_rgb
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
                "output_logits": True,  # logits THÔ (trước temperature/top-k/top-p/repetition penalty) cho p_fake
                "use_cache": True,
                # Ghi đè generation_config của checkpoint (Qwen3-VL-4B-Instruct: do_sample=True, top_k=20,
                # top_p=0.8, temperature=0.7; Qwen3.5-4B không có generation_config.json): rollout GRPO lấy mẫu theo
                # `temperature` truyền vào (grpo_temperature), không cắt top-k/top-p, để G rollout đủ đa dạng.
                "repetition_penalty": 1.0,
            }
            if do_sample:
                gen_kw.update(temperature=float(temperature), top_k=0, top_p=1.0)
            bad_ids = self.adapter.forbidden_gen_token_ids(self.forensic_pad_id)
            if bad_ids:
                gen_kw["bad_words_ids"] = bad_ids

            with self._forensic_context(h_spec_rep):
                gen_out = self.vlm.generate(**gen_kw)

            full_ids = gen_out.sequences
            gen_ids = full_ids[:, prompt_len:]
            scores = gen_out.logits  # tuple L_gen x [B*G, V], logits thô của mô hình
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
        """Vị trí token trả lời đứng NGAY sau tag `<answer>` (bỏ khoảng trắng); không dò ngược theo ID vì chữ
        "No"/"Yes" có thể xuất hiện trong `<think>`. Trả None nếu không có."""
        for t_idx in range(len(row_toks) - 1, -1, -1):
            if row_toks[t_idx] not in ans_ids:
                continue
            prefix = self.tokenizer.decode(row_toks[:t_idx], skip_special_tokens=True)
            if prefix.rstrip().endswith("<answer>"):
                return t_idx
        return None

    def _generation_mask(self, gen_ids: torch.Tensor) -> torch.Tensor:
        """Mask [B, L_gen]: giữ token tới và GỒM token dừng đầu tiên (bất kỳ id trong `stop_ids`), bỏ phần sau."""
        if not self.stop_ids:
            pad_id = self.tokenizer.pad_token_id
            return (gen_ids != int(pad_id)).long() if pad_id is not None else torch.ones_like(gen_ids)
        stop = torch.tensor(self.stop_ids, dtype=gen_ids.dtype, device=gen_ids.device)
        is_stop = torch.isin(gen_ids, stop)
        cum = is_stop.long().cumsum(dim=1)
        return ((cum == 0) | (is_stop & (cum == 1))).long()

    def sequence_logprobs(self, x_rgb: torch.Tensor, full_ids: torch.Tensor, full_mask: torch.Tensor,
                          prompt_len: int, *, group_size: int = 1, reference: bool = False) -> torch.Tensor:
        """Log-xác suất từng token sinh ra [B*G, L_gen] cho GRPO policy loss & KL reference.

        `reference=True`: tính dưới π_ref (snapshot Stage 1: LoRA + projector đóng băng), không gradient.
        Chỉ giữ logits của phần sinh ra (`logits_to_keep = L_gen + 1`) để không tạo tensor [B, L_full, V] float32."""
        if reference:
            with torch.no_grad(), self._reference_weights():
                return self._sequence_logprobs_impl(x_rgb, full_ids, full_mask, prompt_len, group_size,
                                                    self.projector_ref)
        return self._sequence_logprobs_impl(x_rgb, full_ids, full_mask, prompt_len, group_size, None)

    def _sequence_logprobs_impl(self, x_rgb, full_ids, full_mask, prompt_len, group_size, projector):
        h_spec = self.compute_forensic_tokens(x_rgb, projector=projector)
        x_rep = x_rgb.repeat_interleave(group_size, dim=0) if group_size > 1 else x_rgb
        vis_kw = self.adapter.prepare_vision_inputs(x_rep)
        seq_extra = self.adapter.prepare_sequence_kwargs(full_ids)
        n_gen = int(full_ids.shape[1]) - int(prompt_len)
        if n_gen <= 0:
            return full_ids.new_zeros((full_ids.shape[0], 0), dtype=torch.float32)
        with self._forensic_context(h_spec):
            out = self.vlm(
                input_ids=full_ids,
                attention_mask=full_mask,
                **seq_extra,
                **vis_kw,
                use_cache=False,
                logits_to_keep=n_gen + 1,
            )
        logits = out.logits[:, -(n_gen + 1):-1, :].float()  # vị trí prompt_len-1 .. L-2 dự đoán token sinh ra
        target_ids = full_ids[:, prompt_len:]
        tok_logit = logits.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        return tok_logit - torch.logsumexp(logits, dim=-1)

    def save_trainable(self, out_dir: Path) -> None:
        """Chỉ lưu phần được train: `projector.pt` + `lora_adapter/` (~100-200 MB)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.projector is not None:
            torch.save(self.projector.state_dict(), out_dir / "projector.pt")
        if hasattr(self.vlm, "save_pretrained"):
            self.vlm.save_pretrained(out_dir / "lora_adapter")
        meta = {
            "vlm_family": self.adapter.family,
            "vlm_class": self.cfg.vlm_class,
            "vlm_name": self.cfg.vlm_name,
            "vlm_commit": self.vlm_commit,
            "use_specialist": self.cfg.use_specialist,
            "use_mask_channel": self.cfg.use_mask_channel,
            "n_forensic_tokens": self.n_forensic_tokens,
            "n_image_tokens": self.adapter.n_image_tokens,
            "specialist_provenance": self.specialist.provenance if self.specialist is not None else {},
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def load_trainable(self, ckpt_dir: Path) -> None:
        ckpt_dir = Path(ckpt_dir)
        meta_path = ckpt_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for key, cur in (("vlm_name", self.cfg.vlm_name), ("vlm_family", self.adapter.family)):
                if meta.get(key) is not None and meta[key] != cur:
                    raise ValueError(f"Checkpoint {ckpt_dir} có {key}={meta[key]!r}, khác model hiện tại {cur!r}")
        if self.projector is not None:
            p_path = ckpt_dir / "projector.pt"
            if not p_path.exists():
                raise FileNotFoundError(f"Thiếu {p_path}")
            self.projector.load_state_dict(torch.load(p_path, map_location="cpu", weights_only=True))
        adapter_dir = ckpt_dir / "lora_adapter"
        if adapter_dir.exists():
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            sf = adapter_dir / "adapter_model.safetensors"
            bn = adapter_dir / "adapter_model.bin"
            if sf.exists():
                sd = load_file(str(sf), device="cpu")
            elif bn.exists():
                sd = torch.load(bn, map_location="cpu", weights_only=True)
            else:
                raise FileNotFoundError(f"Không thấy adapter_model trong {adapter_dir}")
            res = set_peft_model_state_dict(self.vlm, sd)
            unexpected = list(getattr(res, "unexpected_keys", []) or [])
            missing_lora = [k for k in (getattr(res, "missing_keys", []) or []) if "lora_" in k]
            if unexpected or missing_lora:
                raise RuntimeError(
                    f"LoRA checkpoint {adapter_dir} không khớp model hiện tại: {len(unexpected)} unexpected key "
                    f"(vd. {unexpected[:3]}), {len(missing_lora)} LoRA key thiếu (vd. {missing_lora[:3]}); "
                    f"kiểm `lora_targets`/`vlm_name` của run nguồn"
                )


__all__ = [
    "CompFFDMLLM",
    "DIRECT_PROMPT",
    "FORENSIC_PAD_TOKEN",
    "RATIONALE_PROMPTS",
    "load_tokenizer",
    "qwen_patchify",
]
