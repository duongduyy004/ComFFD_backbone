"""Package ffd: detector deepfake (CLIP ViT-L/14, ảnh 224 + LoRA; Arm 0-5 của CompFFD/ablation_arms_design.md).

Trạng thái: chưa chạy thử.
"""

from ._cache_env import set_local_cache_dirs as _set_local_cache_dirs

# Trọng số HF (CLIP, Qwen-VL) ghi vào <detector>/hf_cache, không vào ~/.cache trên ổ C.
_set_local_cache_dirs()
