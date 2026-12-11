"""Gói tích hợp MLLM/LLM đa backbone (Qwen-VL, LLaVA, InternVL, Gemma-3, CausalLM + Frozen Specialist raw_rep_filt).

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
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
