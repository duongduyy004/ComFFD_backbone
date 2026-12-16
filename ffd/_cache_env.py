"""Đặt mặc định cache Hugging Face vào thư mục `detector/` (không ghi vào ổ C).

`HF_HOME` -> `<detector>/hf_cache` (trọng số + tokenizer: Qwen-VL, CLIP ViT-L/14, ...). Cache `torch.compile`
(inductor/triton) giữ vị trí mặc định của PyTorch.

Chỉ dùng `setdefault`: biến môi trường người dùng đã đặt sẵn luôn được tôn trọng. Phải gọi TRƯỚC khi import
`transformers` / `huggingface_hub` (chúng đọc `HF_HOME` lúc import).
"""
from __future__ import annotations

import os
from pathlib import Path

DETECTOR_ROOT = Path(__file__).resolve().parents[1]


def set_local_cache_dirs() -> None:
    os.environ.setdefault("HF_HOME", str(DETECTOR_ROOT / "hf_cache"))
