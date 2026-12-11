"""Cấu hình `MLLMConfig`, nạp YAML, băm config cho pipeline tích hợp LLM (`detector/mllm`).

Đổi backbone MLLM/LLM hoàn toàn bằng YAML (không sửa code):
- `vlm_family`: `"auto"` (tự nhận diện) | `"qwen_vl"` | `"llava"` | `"gemma3"` | `"causal_lm"`
- `vlm_class`: tên class trong `transformers` (vd. `"AutoModelForImageTextToText"`,
  `"Qwen3VLForConditionalGeneration"`, `"LlavaForConditionalGeneration"`, `"InternVLForConditionalGeneration"`,
  `"Gemma3ForConditionalGeneration"`, `"AutoModelForCausalLM"`).
- `vlm_name`, `vlm_revision`, `vlm_image_size`, `vlm_image_mean`, `vlm_image_std`, `vlm_chat_template`, `vlm_direct_prefix`.

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

_PATH_FIELDS = ("data_root", "specialist_run", "ckpt_root", "init_from")
_TUPLE_FIELDS = ("lora_targets", "vlm_image_mean", "vlm_image_std")
_HASH_SKIP = ("data_root", "specialist_run", "ckpt_root", "init_from", "num_workers",
              "grad_checkpointing", "run_name", "eval_batch_size", "rationale_batch_size")
GRPO_MODES = ("counterfactual", "outcome_only")
VLM_FAMILIES = ("auto", "qwen_vl", "llava", "gemma3", "causal_lm")
CHAT_TEMPLATES = ("auto", "qwen", "llama3", "gemma", "vicuna", "plain")


@dataclass(frozen=True)
class MLLMConfig:
    data_root: Path
    specialist_run: Path  # thư mục run của raw_rep_filt (chứa best.pt & run_info.json)
    ckpt_root: Path = Path("checkpoints/mllm")
    run_name: str = "qwen3vl_4b_s1"
    seed: int = 0

    # ---- Backbone MLLM / LLM (đổi hoàn toàn bằng YAML) ----
    vlm_family: str = "auto"                        # auto | qwen_vl | llava | gemma3 | causal_lm
    vlm_class: str = "AutoModelForImageTextToText"  # class trong transformers (pure text LLM: AutoModelForCausalLM)
    vlm_name: str = "Qwen/Qwen3-VL-4B-Instruct"
    vlm_revision: str | None = None
    vlm_image_size: int | None = None               # None = tự suy theo họ model (256 Qwen3-VL/3.5 = lưới 8x8, 336 LLaVA, 896 Gemma3)
    vlm_image_mean: tuple | None = None             # None = mặc định theo họ model
    vlm_image_std: tuple | None = None
    vlm_num_image_tokens: int | None = None         # None = tự suy từ vision_config
    vlm_chat_template: str = "auto"                 # auto | qwen | llama3 | gemma | vicuna | plain
    vlm_direct_prefix: str = ""                     # chuỗi chèn sau header assistant CHỈ ở Direct mode (Qwen3.5: "<think>\n\n</think>\n\n" để tắt thinking)
    answer_yes: str = "Yes"                         # từ đơn-token cho lớp Fake
    answer_no: str = "No"                           # từ đơn-token cho lớp Real
    trust_remote_code: bool = False

    quant_4bit: bool = False  # False = pure bf16 (không cần bitsandbytes trên Windows/Py3.14)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    freeze_vlm_vision: bool = True
    grad_checkpointing: bool = True

    # ---- Specialist & Projector ----
    use_specialist: bool = True       # False cho ablation MLLM thuần không có raw_rep_filt (không dùng với causal_lm)
    use_mask_channel: bool = False    # False cho raw_rep_filt (Gate 0); True nếu dùng specialist có MaskHead

    # ---- Dữ liệu (kế thừa Arm 1: balanced 2:1:1, rep_label=0.9, StrongAug) ----
    frames_per_video: int = 6         # số frame/video/epoch (quay vòng giữa các epoch)
    rep_label: float = 0.9
    strong_aug: bool = True
    p_jpeg: float = 0.5
    jpeg_q: int = 95
    num_workers: int = 4
    val_max_frames: int | None = 4096  # None = toàn bộ FF++ val mỗi epoch; eval cuối luôn dùng 100%

    # ---- Stage 1: Specialist-Generalist Alignment ----
    batch_size: int = 2               # micro-batch GPU (2 x grad_accum=16 -> batch hiệu dụng 32)
    grad_accum: int = 16
    lr_proj: float = 1.0e-4
    lr_lora: float = 5.0e-5
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    s1_epochs: int = 3
    s1_vocab_ce_weight: float = 0.1
    s1_format_warmup_steps: int = 250  # số bước optimizer cuối Stage 1 pha thêm Format/Region warm-up
    s1_format_loss_weight: float = 0.5
    patience: int = 2

    # ---- Stage 2: Counterfactual Anti-Hallucination GRPO ----
    init_from: Path | None = None     # thư mục checkpoint Stage 1 (chứa best/projector.pt & best/lora_adapter)
    grpo_mode: str = "counterfactual"  # "counterfactual" (Ours) | "outcome_only" (baseline 2605.31192)
    grpo_steps: int = 600             # số bước cập nhật optimizer
    grpo_grad_accum: int = 4          # số cặp/lô nhỏ tích lũy mỗi bước GRPO
    grpo_group_size: int = 4          # G = 4 rollout / ảnh
    grpo_temperature: float = 1.0
    grpo_max_new_tokens: int = 120
    grpo_lr_proj: float = 2.0e-5
    grpo_lr_lora: float = 1.0e-5
    grpo_kl_coef: float = 0.02
    grpo_direct_anchor: float = 0.2   # trọng số BCE Direct Mode chống quên AUC
    grpo_reward_beta: float = 0.05    # hệ số phân cấp format -> task (như α << 1 của 2605.31192)
    reward_w_acc: float = 1.0
    reward_w_part: float = 1.0
    reward_w_cf: float = 0.5
    reward_halluc_alpha: float = 1.5  # phạt bất đối xứng khi bịa dấu vết trên vùng thật ¬R
    grpo_eval_every: int = 150

    # ---- Suy luận / đánh giá ----
    eval_batch_size: int = 16
    rationale_batch_size: int = 8


def load_mllm_config(path, overrides: dict | None = None) -> MLLMConfig:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    d.update(overrides or {})
    names = {f.name for f in dataclasses.fields(MLLMConfig)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"Khóa MLLMConfig không hợp lệ: {sorted(unknown)}")
    for k in _PATH_FIELDS:
        if d.get(k) is not None:
            d[k] = Path(d[k])
    for k in _TUPLE_FIELDS:
        if d.get(k) is not None:
            d[k] = tuple(d[k])
    try:
        cfg = MLLMConfig(**d)
    except TypeError as e:
        raise ValueError(f"Thiếu khóa bắt buộc trong MLLMConfig: {e}") from e
    if cfg.vlm_family not in VLM_FAMILIES:
        raise ValueError(f"vlm_family phải thuộc {VLM_FAMILIES}, nhận {cfg.vlm_family!r}")
    if cfg.vlm_chat_template not in CHAT_TEMPLATES:
        raise ValueError(f"vlm_chat_template phải thuộc {CHAT_TEMPLATES}, nhận {cfg.vlm_chat_template!r}")
    if cfg.vlm_family == "causal_lm" and not cfg.use_specialist:
        raise ValueError("vlm_family='causal_lm' (pure text LLM) bắt buộc phải có use_specialist=true")
    for k in ("vlm_image_mean", "vlm_image_std"):
        v = getattr(cfg, k)
        if v is not None and (len(v) != 3 or (k == "vlm_image_std" and min(v) <= 0)):
            raise ValueError(f"{k} phải có 3 giá trị RGB{', đều > 0' if k == 'vlm_image_std' else ''}, nhận {v}")
    if cfg.grpo_mode not in GRPO_MODES:
        raise ValueError(f"grpo_mode phải thuộc {GRPO_MODES}, nhận {cfg.grpo_mode!r}")
    if not 0.0 < cfg.rep_label <= 1.0:
        raise ValueError(f"rep_label phải nằm trong (0, 1], nhận {cfg.rep_label}")
    if cfg.batch_size < 1 or cfg.grad_accum < 1:
        raise ValueError("batch_size và grad_accum phải >= 1")
    if cfg.grpo_group_size < 2:
        raise ValueError(f"grpo_group_size phải >= 2 để chuẩn hóa nhóm, nhận {cfg.grpo_group_size}")
    if cfg.frames_per_video < 1:
        raise ValueError(f"frames_per_video phải >= 1, nhận {cfg.frames_per_video}")
    if cfg.reward_halluc_alpha < 0:
        raise ValueError(f"reward_halluc_alpha phải >= 0, nhận {cfg.reward_halluc_alpha}")
    return cfg


def mllm_config_hash(cfg: MLLMConfig) -> str:
    d = {k: v for k, v in dataclasses.asdict(cfg).items() if k not in _HASH_SKIP}
    s = json.dumps(d, sort_keys=True, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]
