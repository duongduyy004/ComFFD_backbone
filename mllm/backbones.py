"""Adapter registry cho phép đổi backbone MLLM/LLM hoàn toàn bằng YAML (không sửa code model/train/eval).

Hỗ trợ sẵn 4 họ chính (mở rộng thêm qua `@register_vlm_adapter("<name>")`):
- `qwen_vl`: Qwen3-VL, Qwen3.5 (`pixel_values` phẳng + `image_grid_thw` + `mm_token_type_ids`; patch 16, 256px = 8x8).
- `llava`: LLaVA-1.5 / InternVL HF (`pixel_values` 4D `[B, 3, H, W]` + `image_token_id`).
- `gemma3`: Gemma-3 Multimodal (`pixel_values` 4D + `token_type_ids` + `mm_tokens_per_image`).
- `causal_lm`: Pure Text LLM (`Qwen3-4B`, `Llama-3.2-3B`, `Mistral`, `Gemma-2`...) — không có vision encoder
  riêng, dùng trực tiếp `67` forensic tokens từ `raw_rep_filt` làm đầu vào thị giác duy nhất.

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import contextlib
import copy
import re
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn

from ffd.backbone import CLIP_MEAN, CLIP_STD

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HALF_MEAN = (0.5, 0.5, 0.5)
HALF_STD = (0.5, 0.5, 0.5)

VLM_ADAPTERS: dict[str, type[BaseVLMAdapter]] = {}
# Chuẩn hoá ảnh theo `model_type` (đã kiểm preprocessor_config.json trên Hub ngày 11/12/2026: mean = std = 0.5).
QWEN_NORM: dict[str, tuple[tuple, tuple]] = {
    mt: (HALF_MEAN, HALF_STD) for mt in ("qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe")
}
_VISION_MODULE_NAMES = ("visual", "vision_tower", "vision_model", "multi_modal_projector", "mm_projector")


def register_vlm_adapter(name: str) -> Callable:
    def _wrap(cls: type[BaseVLMAdapter]) -> type[BaseVLMAdapter]:
        VLM_ADAPTERS[name] = cls
        cls.family = name
        return cls
    return _wrap


def unwrap_base(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def hidden_size_of(vlm) -> int:
    cfg = unwrap_base(vlm).config
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    raise ValueError(f"Không tìm thấy hidden_size trong config của {type(unwrap_base(vlm)).__name__}")


def qwen_patchify(x_rgb: torch.Tensor, *, patch_size: int = 14, merge_size: int = 2,
                  temporal_patch_size: int = 2, mean=CLIP_MEAN, std=CLIP_STD) -> tuple[torch.Tensor, torch.Tensor]:
    """Chuyển `x_rgb` [B, 3, H, W] (RGB [0, 1]) sang `(pixel_values, image_grid_thw)` khớp từng bit với
    `Qwen2VLImageProcessor.patchify` (transformers 5.x)."""
    if x_rgb.ndim != 4 or x_rgb.shape[1] != 3:
        raise ValueError(f"x_rgb phải dạng [B, 3, H, W], nhận {tuple(x_rgb.shape)}")
    b, c, h, w = x_rgb.shape
    step = patch_size * merge_size
    if h % step != 0 or w % step != 0:
        raise ValueError(f"H, W ({h}, {w}) phải chia hết cho patch_size*merge_size={step}")
    m = torch.tensor(mean, device=x_rgb.device, dtype=x_rgb.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x_rgb.device, dtype=x_rgb.dtype).view(1, 3, 1, 1)
    img = (x_rgb - m) / s
    gh, gw = h // patch_size, w // patch_size
    patches = img.reshape(b, c, gh // merge_size, merge_size, patch_size, gw // merge_size, merge_size, patch_size)
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
    flat = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
        .reshape(b * gh * gw, c * temporal_patch_size * patch_size * patch_size)
    )
    grid_thw = torch.tensor([[1, gh, gw]] * b, dtype=torch.long, device=x_rgb.device)
    return flat, grid_thw


def _resize_and_norm(x_rgb: torch.Tensor, size: int, mean, std) -> torch.Tensor:
    if x_rgb.shape[-2:] != (size, size):
        mode = "area" if x_rgb.shape[-1] >= size and x_rgb.shape[-2] >= size else "bicubic"
        kw = {"align_corners": False} if mode == "bicubic" else {}
        x_rgb = F.interpolate(x_rgb, size=(size, size), mode=mode, **kw)
    m = torch.tensor(mean, device=x_rgb.device, dtype=x_rgb.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x_rgb.device, dtype=x_rgb.dtype).view(1, 3, 1, 1)
    return (x_rgb - m) / s


def _has_special(tokenizer, tok: str) -> int | None:
    tid = tokenizer.convert_tokens_to_ids(tok)
    if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
        return int(tid)
    return None


def _require_special(tokenizer, style: str, tok: str) -> int:
    """ID của token đặc biệt bắt buộc cho chat template `style`; thiếu -> ValueError rõ ràng (thay vì chèn None)."""
    tid = _has_special(tokenizer, tok)
    if tid is None:
        raise ValueError(
            f"Chat template {style!r} cần token đặc biệt {tok!r} nhưng tokenizer {type(tokenizer).__name__} không có; "
            f"đặt `vlm_chat_template: auto` hoặc template khớp tokenizer"
        )
    return tid


def detect_chat_template(tokenizer, override: str = "auto") -> str:
    if override != "auto":
        return override
    if _has_special(tokenizer, "<|im_start|>") is not None and _has_special(tokenizer, "<|im_end|>") is not None:
        return "qwen"
    if _has_special(tokenizer, "<|start_header_id|>") is not None and _has_special(tokenizer, "<|eot_id|>") is not None:
        return "llama3"
    if _has_special(tokenizer, "<start_of_turn>") is not None and _has_special(tokenizer, "<end_of_turn>") is not None:
        return "gemma"
    return "plain"


def build_prompt_sequence(
    tokenizer,
    *,
    chat_style: str,
    image_token_id: int | None,
    n_image_tokens: int,
    vision_start_id: int | None,
    vision_end_id: int | None,
    forensic_pad_id: int | None,
    n_forensic_tokens: int,
    prompt_text: str,
    target_text: str | None = None,
    assistant_prefix: str = "",
    fusion_mode: str = "concat",
    return_split: bool = False,
) -> tuple[list[int], int] | tuple[list[int], list[int]]:
    """Dựng chuỗi token ID đa họ chat (`qwen`, `llama3`, `gemma`, `vicuna`, `plain`).

    Hỗ trợ 3 kiểu ghép khối thị giác (`fusion_mode`):
    - `"concat"`: `[<vis_start>, N_img * img_tok, <vis_end>]` rồi `[N_spec * fp_tok]`.
    - `"interleave"`: `[fp_start, fp_cls, <vis_start>, (img_0, fp_0), ..., <vis_end>, fp_end]`
      (yêu cầu `n_forensic_tokens == n_image_tokens + 3`).
    - `"residual"`: `[fp_start, fp_cls, <vis_start>, N_img * img_tok, <vis_end>, fp_end]`
      (yêu cầu `n_forensic_tokens == 3`).
    Khi `return_split=True`, trả `(prefix_ids, suffix_ids)` trong đó `prefix_ids` là phần chung tới hết khối ảnh/forensic.
    """
    prefix_ids: list[int] = []
    style = detect_chat_template(tokenizer, chat_style)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    if style == "qwen":
        im_start = _require_special(tokenizer, style, "<|im_start|>")
        _require_special(tokenizer, style, "<|im_end|>")
        prefix_ids.append(im_start)
        prefix_ids.extend(tokenizer.encode("user\n", add_special_tokens=False))
    elif style == "llama3":
        if bos_id is not None:
            prefix_ids.append(int(bos_id))
        prefix_ids.append(_require_special(tokenizer, style, "<|start_header_id|>"))
        prefix_ids.extend(tokenizer.encode("user", add_special_tokens=False))
        prefix_ids.append(_require_special(tokenizer, style, "<|end_header_id|>"))
        prefix_ids.extend(tokenizer.encode("\n\n", add_special_tokens=False))
    elif style == "gemma":
        if bos_id is not None:
            prefix_ids.append(int(bos_id))
        prefix_ids.append(_require_special(tokenizer, style, "<start_of_turn>"))
        prefix_ids.extend(tokenizer.encode("user\n", add_special_tokens=False))
    elif style == "vicuna":
        if bos_id is not None:
            prefix_ids.append(int(bos_id))
        prefix_ids.extend(tokenizer.encode("USER: ", add_special_tokens=False))
    else:
        if bos_id is not None and bos_id != getattr(tokenizer, "pad_token_id", None):
            prefix_ids.append(int(bos_id))

    has_img = image_token_id is not None and n_image_tokens > 0
    has_fp = forensic_pad_id is not None and n_forensic_tokens > 0
    if fusion_mode == "interleave" and has_img and has_fp:
        if n_forensic_tokens != n_image_tokens + 3:
            raise ValueError(
                f"fusion_mode='interleave' cần n_forensic_tokens == n_image_tokens + 3 "
                f"(nhận {n_forensic_tokens} vs {n_image_tokens})"
            )
        fp = int(forensic_pad_id)
        im = int(image_token_id)
        prefix_ids.extend([fp, fp])  # start_emb, proj(cls)
        if vision_start_id is not None and vision_start_id >= 0:
            prefix_ids.append(int(vision_start_id))
        for _ in range(int(n_image_tokens)):
            prefix_ids.append(im)
            prefix_ids.append(fp)
        if vision_end_id is not None and vision_end_id >= 0:
            prefix_ids.append(int(vision_end_id))
        prefix_ids.append(fp)  # end_emb
    elif fusion_mode == "residual" and has_img and has_fp:
        if n_forensic_tokens != 3:
            raise ValueError(f"fusion_mode='residual' cần n_forensic_tokens == 3, nhận {n_forensic_tokens}")
        fp = int(forensic_pad_id)
        prefix_ids.extend([fp, fp])  # start_emb, proj(cls)
        if vision_start_id is not None and vision_start_id >= 0:
            prefix_ids.append(int(vision_start_id))
        prefix_ids.extend([int(image_token_id)] * int(n_image_tokens))
        if vision_end_id is not None and vision_end_id >= 0:
            prefix_ids.append(int(vision_end_id))
        prefix_ids.append(fp)  # end_emb
    else:
        if has_img:
            if vision_start_id is not None and vision_start_id >= 0:
                prefix_ids.append(int(vision_start_id))
            prefix_ids.extend([int(image_token_id)] * int(n_image_tokens))
            if vision_end_id is not None and vision_end_id >= 0:
                prefix_ids.append(int(vision_end_id))
        if has_fp:
            prefix_ids.extend([int(forensic_pad_id)] * int(n_forensic_tokens))

    suffix_ids: list[int] = []
    suffix_ids.extend(tokenizer.encode(prompt_text, add_special_tokens=False))

    # Kết thúc lượt user & mở lượt assistant
    if style == "qwen":
        suffix_ids.append(_require_special(tokenizer, style, "<|im_end|>"))
        suffix_ids.extend(tokenizer.encode("\n", add_special_tokens=False))
        suffix_ids.append(_require_special(tokenizer, style, "<|im_start|>"))
        suffix_ids.extend(tokenizer.encode("assistant\n", add_special_tokens=False))
    elif style == "llama3":
        suffix_ids.append(_require_special(tokenizer, style, "<|eot_id|>"))
        suffix_ids.append(_require_special(tokenizer, style, "<|start_header_id|>"))
        suffix_ids.extend(tokenizer.encode("assistant", add_special_tokens=False))
        suffix_ids.append(_require_special(tokenizer, style, "<|end_header_id|>"))
        suffix_ids.extend(tokenizer.encode("\n\n", add_special_tokens=False))
    elif style == "gemma":
        suffix_ids.append(_require_special(tokenizer, style, "<end_of_turn>"))
        suffix_ids.extend(tokenizer.encode("\n", add_special_tokens=False))
        suffix_ids.append(_require_special(tokenizer, style, "<start_of_turn>"))
        suffix_ids.extend(tokenizer.encode("model\n", add_special_tokens=False))
    elif style == "vicuna":
        suffix_ids.extend(tokenizer.encode("\nASSISTANT: ", add_special_tokens=False))
    else:
        suffix_ids.extend(tokenizer.encode("\nAnswer: ", add_special_tokens=False))

    if assistant_prefix:
        suffix_ids.extend(tokenizer.encode(assistant_prefix, add_special_tokens=False))

    prompt_len = len(prefix_ids) + len(suffix_ids)
    if target_text is not None:
        suffix_ids.extend(tokenizer.encode(target_text, add_special_tokens=False))
        if style == "qwen":
            suffix_ids.append(_require_special(tokenizer, style, "<|im_end|>"))
        elif style == "llama3":
            suffix_ids.append(_require_special(tokenizer, style, "<|eot_id|>"))
        elif style == "gemma":
            suffix_ids.append(_require_special(tokenizer, style, "<end_of_turn>"))
        elif eos_id is not None:
            suffix_ids.append(int(eos_id))
    if return_split:
        return prefix_ids, suffix_ids
    return prefix_ids + suffix_ids, prompt_len


class BaseVLMAdapter(ABC):
    """Giao diện chuẩn hóa mọi họ MLLM/LLM thành một API duy nhất cho `CompFFDMLLM`."""

    family: str = "base"

    def __init__(self, base_vlm: nn.Module, cfg):
        self.base_cfg = unwrap_base(base_vlm).config
        self.cfg = cfg

    @property
    @abstractmethod
    def has_vision(self) -> bool:
        ...

    @property
    def image_token_id(self) -> int | None:
        return None

    @property
    def vision_start_id(self) -> int | None:
        return None

    @property
    def vision_end_id(self) -> int | None:
        return None

    @property
    def n_image_tokens(self) -> int:
        return 0

    def vision_modules(self, vlm: nn.Module) -> list[nn.Module]:
        """Danh sách các module vision cần đóng băng khi `freeze_vlm_vision=True`."""
        base = unwrap_base(vlm)
        inner = getattr(base, "model", base)
        found: list[nn.Module] = []
        seen: set[int] = set()
        for owner in (base, inner):
            for name in _VISION_MODULE_NAMES:
                m = getattr(owner, name, None)
                if isinstance(m, nn.Module) and id(m) not in seen:
                    found.append(m)
                    seen.add(id(m))
        return found

    def is_vision_param_name(self, name: str) -> bool:
        parts = set(name.split("."))
        return bool(parts & set(_VISION_MODULE_NAMES))

    def vision_lora_module_names(self, base_vlm: nn.Module, targets: tuple[str, ...], last_k: int) -> list[str]:
        """Tên các lớp `nn.Linear` thuộc `last_k` block cuối của vision encoder (bỏ qua merger/deepstack_merger)."""
        if not self.has_vision or not targets or last_k <= 0:
            return []
        block_re = re.compile(r"\.(?:blocks|layers)\.(\d+)\.")
        excluded = {"merger", "deepstack_merger_list", "multi_modal_projector", "mm_projector"}
        cands: list[tuple[int, str]] = []
        for name, mod in base_vlm.named_modules():
            if not isinstance(mod, nn.Linear) or not self.is_vision_param_name(name):
                continue
            parts = set(name.split("."))
            if parts & excluded:
                continue
            leaf = name.split(".")[-1]
            if leaf not in targets:
                continue
            m = block_re.search(name)
            if m:
                cands.append((int(m.group(1)), name))
        if not cands:
            return []
        max_idx = max(idx for idx, _ in cands)
        cutoff = max_idx - int(last_k) + 1
        return [name for idx, name in cands if idx >= cutoff]

    def set_vision_train_mode(self, vlm: nn.Module, mode: bool, *, has_vision_lora: bool, last_k: int) -> None:
        """Giữ toàn bộ khối vision đóng băng ở `eval()`; nếu có Vision LoRA chỉ bật `train(mode)` cho `last_k` block cuối."""
        for vm in self.vision_modules(vlm):
            vm.eval()
        if not (has_vision_lora and mode and last_k > 0):
            return
        for vm in self.vision_modules(vlm):
            blocks = getattr(vm, "blocks", None)
            if blocks is None:
                enc = getattr(vm, "encoder", None)
                blocks = getattr(enc, "layers", None) if enc is not None else None
            if blocks is not None and len(blocks) > 0:
                n = len(blocks)
                for b in blocks[max(0, n - int(last_k)):]:
                    b.train(True)

    def encode_vision_features(self, vlm: nn.Module, vis_kw: dict[str, torch.Tensor]) -> dict | None:
        return None

    def apply_residual_to_mm_outputs(self, mm_outputs: dict, spatial_tokens: torch.Tensor) -> dict:
        return mm_outputs

    @contextlib.contextmanager
    def interleaved_rope_context(self, vlm: nn.Module, forensic_pad_id: int | None):
        yield

    def forbidden_gen_token_ids(self, forensic_pad_id: int | None) -> list[list[int]]:
        """Các token placeholder không bao giờ được phép sinh ra trong `generate()`."""
        bad: list[list[int]] = []
        for tid in (self.image_token_id, self.vision_start_id, self.vision_end_id, forensic_pad_id):
            if tid is not None and int(tid) >= 0:
                pair = [int(tid)]
                if pair not in bad:
                    bad.append(pair)
        return bad

    @abstractmethod
    def prepare_vision_inputs(self, x_rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        """Chuyển `x_rgb` [B, 3, 224, 224] RGB [0, 1] thành dict kwargs truyền vào `vlm(...)`."""
        ...

    def prepare_sequence_kwargs(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Kwargs phụ theo `input_ids` (vd. `mm_token_type_ids` cho Qwen-VL, `token_type_ids` cho Gemma-3)."""
        return {}


@register_vlm_adapter("qwen_vl")
class QwenVLAdapter(BaseVLMAdapter):
    """Họ Qwen3-VL / Qwen3.5 (chuẩn hoá ảnh theo `QWEN_NORM`, mặc định lưới 16x16 @ 512px khi không downsample)."""

    def __init__(self, base_vlm: nn.Module, cfg):
        super().__init__(base_vlm, cfg)
        vcfg = self.base_cfg.vision_config
        self.patch_size = int(getattr(vcfg, "patch_size", 14))
        self.merge_size = int(getattr(vcfg, "spatial_merge_size", 2))
        self.temporal_patch = int(getattr(vcfg, "temporal_patch_size", 2))
        step = self.patch_size * self.merge_size
        # Mặc định lưới 16x16 (512px) khi giữ nguyên độ phân giải specialist, hoặc 8x8 (256px) khi downsample.
        default_mult = 8 if getattr(cfg, "projector_downsample", True) else 16
        self.img_size = int(cfg.vlm_image_size or default_mult * step)
        model_type = str(getattr(self.base_cfg, "model_type", "")).lower()
        norm = QWEN_NORM.get(model_type)
        if norm is None and (cfg.vlm_image_mean is None or cfg.vlm_image_std is None):
            raise ValueError(
                f"Chưa biết chuẩn hoá ảnh cho model_type={model_type!r}; đặt rõ `vlm_image_mean` và `vlm_image_std` "
                f"trong YAML (lấy từ preprocessor_config.json của checkpoint) hoặc thêm vào QWEN_NORM"
            )
        self.mean = tuple(cfg.vlm_image_mean or norm[0])
        self.std = tuple(cfg.vlm_image_std or norm[1])
        self._n_img = (self.img_size // step) ** 2

    @property
    def has_vision(self) -> bool:
        return True

    @property
    def image_token_id(self) -> int:
        return int(self.base_cfg.image_token_id)

    @property
    def vision_start_id(self) -> int | None:
        v = getattr(self.base_cfg, "vision_start_token_id", None)
        return None if v is None else int(v)

    @property
    def vision_end_id(self) -> int | None:
        v = getattr(self.base_cfg, "vision_end_token_id", None)
        return None if v is None else int(v)

    @property
    def n_image_tokens(self) -> int:
        return self._n_img

    def prepare_vision_inputs(self, x_rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        if x_rgb.shape[-2:] != (self.img_size, self.img_size):
            # bicubic có overshoot; processor thật resize trên uint8 nên luôn nằm trong [0, 1]
            x_rgb = F.interpolate(x_rgb, size=(self.img_size, self.img_size), mode="bicubic",
                                  align_corners=False).clamp_(0.0, 1.0)
        pv, grid = qwen_patchify(
            x_rgb, patch_size=self.patch_size, merge_size=self.merge_size,
            temporal_patch_size=self.temporal_patch, mean=self.mean, std=self.std,
        )
        return {"pixel_values": pv, "image_grid_thw": grid}

    def prepare_sequence_kwargs(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"mm_token_type_ids": (input_ids == self.image_token_id).to(torch.int32)}

    def encode_vision_features(self, vlm: nn.Module, vis_kw: dict[str, torch.Tensor]) -> dict | None:
        if "pixel_values" not in vis_kw:
            return None
        inner = getattr(unwrap_base(vlm), "model", None)
        if inner is None or not hasattr(inner, "get_image_features"):
            return None
        mm = inner.get_image_features(vis_kw["pixel_values"], vis_kw["image_grid_thw"], return_dict=True)
        return {"image": mm}

    def apply_residual_to_mm_outputs(self, mm_outputs: dict, spatial_tokens: torch.Tensor) -> dict:
        mm_img = copy.copy(mm_outputs["image"])
        po = mm_img.pooler_output
        if isinstance(po, tuple):
            new_po = tuple(
                t + spatial_tokens[i].to(device=t.device, dtype=t.dtype) for i, t in enumerate(po)
            )
        else:
            add = spatial_tokens.reshape(-1, po.shape[-1]) if po.ndim == 2 else spatial_tokens
            new_po = po + add.to(device=po.device, dtype=po.dtype)
        mm_img.pooler_output = new_po
        return {**mm_outputs, "image": mm_img}

    @contextlib.contextmanager
    def interleaved_rope_context(self, vlm: nn.Module, forensic_pad_id: int | None):
        """Gán tọa độ 3D M-RoPE khớp không gian `(h, w)` cho cặp xen kẽ `[img(r,c), fp(r,c)]` và tách theo trục `t`."""
        inner = getattr(unwrap_base(vlm), "model", None)
        if inner is None or not hasattr(inner, "get_rope_index") or forensic_pad_id is None:
            yield
            return
        orig_get_rope = inner.get_rope_index
        img_id = self.image_token_id
        fp_id = int(forensic_pad_id)
        merge = self.merge_size

        def _interleaved_get_rope(input_ids, mm_token_type_ids=None, image_grid_thw=None,
                                  video_grid_thw=None, attention_mask=None, **kwargs):
            if image_grid_thw is None or video_grid_thw is not None:
                return orig_get_rope(
                    input_ids, mm_token_type_ids=mm_token_type_ids,
                    image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask, **kwargs,
                )
            b_sz, seq_len = input_ids.shape
            dev = input_ids.device
            position_ids = torch.zeros((3, b_sz, seq_len), dtype=input_ids.dtype, device=dev)
            deltas = []
            img_iter = iter(image_grid_thw)

            for b in range(b_sz):
                cur_ids = input_ids[b]
                valid_mask = attention_mask[b].bool() if attention_mask is not None else None
                if valid_mask is not None:
                    cur_ids = cur_ids[valid_mask]
                toks = cur_ids.tolist()
                n_toks = len(toks)
                pos_chunks: list[torch.Tensor] = []
                cur_pos = 0
                i = 0
                while i < n_toks:
                    if toks[i] == img_id:
                        grid = next(img_iter)
                        h_g = int(grid[1]) // merge
                        w_g = int(grid[2]) // merge
                        n_cells = h_g * w_g
                        # Kiểm tra xen kẽ [img, fp, img, fp, ...]
                        if (i + 2 * n_cells <= n_toks
                                and all(toks[i + 2 * k] == img_id and toks[i + 2 * k + 1] == fp_id
                                        for k in range(n_cells))):
                            rr = torch.arange(h_g, device=dev).unsqueeze(1).expand(h_g, w_g).reshape(-1)
                            cc = torch.arange(w_g, device=dev).unsqueeze(0).expand(h_g, w_g).reshape(-1)
                            p_img = torch.stack([
                                torch.full_like(rr, cur_pos),
                                cur_pos + rr,
                                cur_pos + cc,
                            ], dim=0)  # [3, n_cells]
                            p_fp = torch.stack([
                                torch.full_like(rr, cur_pos + 1),
                                cur_pos + rr,
                                cur_pos + cc,
                            ], dim=0)  # [3, n_cells]
                            pair_pos = torch.stack([p_img, p_fp], dim=2).reshape(3, 2 * n_cells)
                            pos_chunks.append(pair_pos)
                            cur_pos += max(h_g, w_g)
                            i += 2 * n_cells
                        else:
                            rr = torch.arange(h_g, device=dev).unsqueeze(1).expand(h_g, w_g).reshape(-1)
                            cc = torch.arange(w_g, device=dev).unsqueeze(0).expand(h_g, w_g).reshape(-1)
                            p_img = torch.stack([
                                torch.full_like(rr, cur_pos),
                                cur_pos + rr,
                                cur_pos + cc,
                            ], dim=0)
                            pos_chunks.append(p_img)
                            cur_pos += max(h_g, w_g)
                            i += n_cells
                    else:
                        j = i + 1
                        while j < n_toks and toks[j] != img_id:
                            j += 1
                        tlen = j - i
                        p_txt = torch.arange(cur_pos, cur_pos + tlen, device=dev).view(1, -1).expand(3, -1)
                        pos_chunks.append(p_txt)
                        cur_pos += tlen
                        i = j

                llm_pos = torch.cat(pos_chunks, dim=1) if pos_chunks else torch.zeros((3, 0), dtype=input_ids.dtype, device=dev)
                if valid_mask is not None:
                    position_ids[:, b, valid_mask] = llm_pos.to(position_ids.dtype)
                else:
                    position_ids[:, b] = llm_pos.to(position_ids.dtype)
                max_pos = int(llm_pos.max().item()) if llm_pos.numel() else -1
                deltas.append(max_pos + 1 - n_toks)

            delta_t = torch.tensor(deltas, dtype=torch.long, device=dev).unsqueeze(1)
            return position_ids, delta_t

        inner.get_rope_index = _interleaved_get_rope
        try:
            yield
        finally:
            inner.get_rope_index = orig_get_rope


@register_vlm_adapter("llava")
class LlavaInternVLAdapter(BaseVLMAdapter):
    """Họ LLaVA-1.5 và InternVL HF (`pixel_values` 4D `[B, 3, H, W]`, `image_token_id`)."""

    def __init__(self, base_vlm: nn.Module, cfg):
        super().__init__(base_vlm, cfg)
        vcfg = self.base_cfg.vision_config
        self.patch_size = int(getattr(vcfg, "patch_size", 14))
        cfg_sz = int(getattr(vcfg, "image_size", 224))
        self.img_size = int(cfg.vlm_image_size or cfg_sz)
        model_type = str(getattr(self.base_cfg, "model_type", "")).lower()
        is_internvl = "internvl" in model_type
        self.mean = tuple(cfg.vlm_image_mean or (IMAGENET_MEAN if is_internvl else CLIP_MEAN))
        self.std = tuple(cfg.vlm_image_std or (IMAGENET_STD if is_internvl else CLIP_STD))

        grid = self.img_size // self.patch_size
        n_patches = grid * grid
        if is_internvl:
            ds = float(getattr(self.base_cfg, "downsample_ratio", 0.5))
            self._n_img = int(round(n_patches * (ds ** 2)))
        else:
            strat = str(getattr(self.base_cfg, "vision_feature_select_strategy", "default"))
            self._n_img = n_patches + (1 if strat == "full" else 0)
        if cfg.vlm_num_image_tokens is not None:
            self._n_img = int(cfg.vlm_num_image_tokens)

    @property
    def has_vision(self) -> bool:
        return True

    @property
    def image_token_id(self) -> int:
        return int(self.base_cfg.image_token_id)

    @property
    def n_image_tokens(self) -> int:
        return self._n_img

    def prepare_vision_inputs(self, x_rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        pv = _resize_and_norm(x_rgb, self.img_size, self.mean, self.std)
        return {"pixel_values": pv}


@register_vlm_adapter("gemma3")
class Gemma3Adapter(BaseVLMAdapter):
    """Họ Gemma-3 Multimodal (`pixel_values` 4D + `token_type_ids` + `mm_tokens_per_image`)."""

    def __init__(self, base_vlm: nn.Module, cfg):
        super().__init__(base_vlm, cfg)
        vcfg = self.base_cfg.vision_config
        self.img_size = int(cfg.vlm_image_size or getattr(vcfg, "image_size", 896))
        self.mean = tuple(cfg.vlm_image_mean or HALF_MEAN)
        self.std = tuple(cfg.vlm_image_std or HALF_STD)
        self._n_img = int(cfg.vlm_num_image_tokens or getattr(self.base_cfg, "mm_tokens_per_image", 256))

    @property
    def has_vision(self) -> bool:
        return True

    @property
    def image_token_id(self) -> int:
        return int(getattr(self.base_cfg, "image_token_index", getattr(self.base_cfg, "image_token_id")))

    @property
    def vision_start_id(self) -> int | None:
        v = getattr(self.base_cfg, "boi_token_index", getattr(self.base_cfg, "boi_token_id", None))
        return None if v is None else int(v)

    @property
    def vision_end_id(self) -> int | None:
        v = getattr(self.base_cfg, "eoi_token_index", getattr(self.base_cfg, "eoi_token_id", None))
        return None if v is None else int(v)

    @property
    def n_image_tokens(self) -> int:
        return self._n_img

    def prepare_vision_inputs(self, x_rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        pv = _resize_and_norm(x_rgb, self.img_size, self.mean, self.std)
        return {"pixel_values": pv}

    def prepare_sequence_kwargs(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"token_type_ids": (input_ids == self.image_token_id).long()}


@register_vlm_adapter("causal_lm")
class CausalLMAdapter(BaseVLMAdapter):
    """Pure Text LLM (`Qwen3-4B`, `Llama-3.2`, `Mistral`, `Gemma-2`...) — không có vision encoder riêng,
    nhận duy nhất `67` forensic tokens từ `raw_rep_filt`."""

    @property
    def has_vision(self) -> bool:
        return False

    def prepare_vision_inputs(self, x_rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        return {}


_TEXT_ONLY_CAUSAL_OF_VLM = ("qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text")


def infer_vlm_family(base_vlm: nn.Module, requested: str = "auto") -> str:
    """Suy ra họ adapter từ config/class của model khi `vlm_family == "auto"`."""
    if requested != "auto":
        if requested not in VLM_ADAPTERS:
            raise ValueError(f"vlm_family phải thuộc {['auto'] + sorted(VLM_ADAPTERS)}, nhận {requested!r}")
        return requested
    base = unwrap_base(base_vlm)
    cfg = base.config
    mtype = str(getattr(cfg, "model_type", "")).lower()
    cname = type(base).__name__.lower()
    if cname.endswith("forcausallm"):
        # Qwen3_5ForCausalLM nạp từ checkpoint VLM: config vẫn mang vision_config nhưng model chỉ có LLM.
        # VLM remote-code khác đặt tên *ForCausalLM (vd. Phi3VForCausalLM) thì KHÔNG được âm thầm coi là text-only.
        if hasattr(cfg, "vision_config") and mtype not in _TEXT_ONLY_CAUSAL_OF_VLM:
            raise ValueError(
                f"{type(base).__name__} (model_type={mtype!r}) có vision_config: không tự đoán được là text-only hay "
                f"VLM; hãy đặt rõ `vlm_family` trong YAML thuộc {sorted(VLM_ADAPTERS)}"
            )
        return "causal_lm"
    if any(k in mtype or k in cname for k in ("qwen3_vl", "qwen3_5", "qwen3vl")):
        return "qwen_vl"
    if "gemma3" in mtype and hasattr(cfg, "vision_config"):
        return "gemma3"
    if any(k in mtype or k in cname for k in ("llava", "internvl")) and hasattr(cfg, "vision_config"):
        return "llava"
    if not hasattr(cfg, "vision_config"):
        return "causal_lm"
    raise ValueError(
        f"Không tự nhận diện được vlm_family cho model_type={mtype!r} ({type(base).__name__}); "
        f"hãy đặt rõ `vlm_family` trong YAML thuộc {sorted(VLM_ADAPTERS)} hoặc đăng ký qua @register_vlm_adapter."
    )


def resolve_vlm_class(vlm_class: str):
    """Lấy class `transformers.<vlm_class>` theo tên trong config."""
    import transformers

    cls = getattr(transformers, vlm_class, None)
    if cls is None or not hasattr(cls, "from_pretrained"):
        raise ValueError(f"vlm_class {vlm_class!r} không phải lớp model hợp lệ trong transformers")
    return cls


def load_vlm_backbone(cfg, *, vlm_config=None, device=None) -> tuple[nn.Module, str]:
    """Nạp backbone MLLM/LLM bất kỳ theo `cfg.vlm_class` và `cfg.vlm_name` (hoặc `vlm_config` cho test CPU)."""
    cls = resolve_vlm_class(cfg.vlm_class)
    if vlm_config is not None:
        if hasattr(cls, "from_config"):
            return cls.from_config(vlm_config), "local"
        return cls(vlm_config), "local"

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    kw: dict = {"revision": cfg.vlm_revision, "trust_remote_code": bool(cfg.trust_remote_code)}
    if cfg.quant_4bit:
        if dev.type != "cuda":
            raise RuntimeError("quant_4bit=True yêu cầu CUDA")
        try:
            from transformers import BitsAndBytesConfig
            import bitsandbytes  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "quant_4bit=True cần gói `bitsandbytes`. Trên Windows/Python 3.14 nếu chưa có wheel, "
                "đặt `quant_4bit: false` để chạy pure bf16."
            ) from e
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kw["device_map"] = {"": dev.index or 0}
    else:
        kw["dtype"] = torch.bfloat16 if dev.type == "cuda" else torch.float32

    model = cls.from_pretrained(cfg.vlm_name, **kw)
    if not cfg.quant_4bit:
        model = model.to(dev)

    from ffd.backbone import resolve_commit
    commit = resolve_commit(cfg.vlm_name, cfg.vlm_revision)
    return model, commit


def build_vlm_adapter(base_vlm: nn.Module, cfg) -> BaseVLMAdapter:
    fam = infer_vlm_family(base_vlm, cfg.vlm_family)
    return VLM_ADAPTERS[fam](base_vlm, cfg)
