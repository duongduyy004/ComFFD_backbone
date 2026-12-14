"""Gói tích hợp MLLM/LLM đa backbone (Qwen-VL, LLaVA, InternVL, Gemma-3, CausalLM + Frozen Specialist raw_rep_filt).

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
import os as _os
from pathlib import Path as _Path

# Checkpoint HF (model, tokenizer) tải về <detector>/hf_cache thay vì ~/.cache trên ổ C.
# Phải đặt trước khi transformers/huggingface_hub được import (chúng đọc HF_HOME lúc import).
# Muốn dùng chỗ khác: đặt biến môi trường HF_HOME trước khi chạy.
_os.environ.setdefault("HF_HOME", str(_Path(__file__).resolve().parents[1] / "hf_cache"))

from .backbones import BaseVLMAdapter, VLM_ADAPTERS, build_vlm_adapter, qwen_patchify, register_vlm_adapter
from .config import MLLMConfig, load_mllm_config, mllm_config_hash
from .model import CompFFDMLLM, load_tokenizer
from .projector import ForensicProjector
from .specialist import FrozenSpecialist

__all__ = [
    "MLLMConfig",
    "load_mllm_config",
    "mllm_config_hash",
    "BaseVLMAdapter",
    "VLM_ADAPTERS",
    "register_vlm_adapter",
    "build_vlm_adapter",
    "FrozenSpecialist",
    "ForensicProjector",
    "CompFFDMLLM",
    "load_tokenizer",
    "qwen_patchify",
]
