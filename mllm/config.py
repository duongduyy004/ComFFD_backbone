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
_TUPLE_FIELDS = (
    "lora_targets",
    "vlm_image_mean",
    "vlm_image_std",
    "vision_lora_targets",
    "specialist_tap_layers",
    "s1_part_weight_clip",
)
_HASH_SKIP = ("data_root", "specialist_run", "ckpt_root", "init_from", "num_workers",
              "grad_checkpointing", "run_name", "eval_batch_size", "rationale_batch_size",
              "s1_prefix_kv_train", "s1_query_batch", "s1_compile", "s1_compile_backend", "s1_compile_mode")
GRPO_MODES = ("counterfactual", "outcome_only")
WARMUP_TEMPLATES = ("diverse", "legacy")
VLM_FAMILIES = ("auto", "qwen_vl", "llava", "gemma3", "causal_lm")
CHAT_TEMPLATES = ("auto", "qwen", "llama3", "gemma", "vicuna", "plain")
FUSION_MODES = ("interleave", "residual", "concat")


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
    vlm_image_size: int | None = None               # None = tự suy theo họ model (512 Qwen3-VL/3.5 = lưới 16x16, 256 khi downsample, 336 LLaVA, 896 Gemma3)
    vlm_image_mean: tuple | None = None             # None = mặc định theo họ model
    vlm_image_std: tuple | None = None
    vlm_num_image_tokens: int | None = None         # None = tự suy từ vision_config
    vlm_chat_template: str = "auto"                 # auto | qwen | llama3 | gemma | vicuna | plain
    vlm_direct_prefix: str = ""                     # chuỗi chèn sau header assistant CHỈ ở Direct mode (Qwen3.5: "<think>\n\n</think>\n\n" để tắt thinking)
    vlm_native_resize: bool = True                  # True = resize 1 lần từ crop gốc sang vlm_image_size (không phóng từ 224)
    answer_yes: str = "Yes"                         # từ đơn-token cho lớp Fake
    answer_no: str = "No"                           # từ đơn-token cho lớp Real
    trust_remote_code: bool = False

    quant_4bit: bool = False  # False = pure bf16 (không cần bitsandbytes trên Windows/Py3.14)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    vision_lora_targets: tuple = ()                 # vd. ("qkv", "proj") cho khối cuối ViT của Qwen3-VL
    vision_lora_last_k: int = 8                     # chỉ gắn LoRA lên K block cuối của visual.blocks (giữ merger đóng băng)
    lr_vision_lora: float = 2.0e-5
    freeze_vlm_vision: bool = True
    grad_checkpointing: bool = True

    # ---- Specialist & Projector & Fusion ----
    use_specialist: bool = True       # False cho ablation MLLM thuần không có raw_rep_filt (không dùng với causal_lm)
    use_mask_channel: bool = False    # False cho raw_rep_filt (Gate 0); True nếu dùng specialist có MaskHead
    specialist_tap_layers: tuple = () # vd. (12, 18, 24) để gộp đa tầng CLIP ViT-L/14; rỗng = chỉ patch_last
    fusion_mode: str = "interleave"   # interleave (PA-F1) | residual (PA-F2) | concat
    projector_downsample: bool = False  # False = giữ nguyên 16x16 (256 spatial tokens); True = nén 2x2 xuống 8x8
    projector_pos_2d: bool = False
    projector_warmup_steps: int = 150   # pha 1w đầu Stage 1: chỉ mở ForensicProjector, đóng băng LoRA

    # ---- Dữ liệu (kế thừa Arm 1: balanced 2:1:1, rep_label=0.9, StrongAug) ----
    frames_per_video: int = 12        # số frame/video/epoch (quay vòng giữa các epoch)
    rep_label: float = 0.9
    strong_aug: bool = True
    p_jpeg: float = 0.5
    jpeg_q: int = 95
    num_workers: int = 4
    val_max_frames: int | None = 4096  # None = toàn bộ FF++ val mỗi epoch; eval cuối luôn dùng 100%

    # ---- Stage 1: Specialist-Generalist Alignment & Direct Part-Probing ----
    batch_size: int = 2               # micro-batch GPU
    grad_accum: int = 16
    lr_proj: float = 1.0e-4
    lr_lora: float = 5.0e-5
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    s1_epochs: int = 3
    s1_vocab_ce_weight: float = 0.1
    use_part_probing: bool = True     # PA-O1: 1 global + 4 part queries (eyes, nose, mouth, skin)
    s1_part_loss_weight: float = 0.5
    s1_mil_loss_weight: float = 0.2
    s1_prefix_kv_train: bool = True   # train part-probing: prefill prefix 1 lần, K/V tách leaf (gradient trùng khi lora_dropout=0, cùng kỳ vọng khi >0; chỉ qwen3_vl, tắt khi grad_checkpointing)
    s1_query_batch: int = 1           # số truy vấn (global + 4 part) gộp 1 lượt forward khi prefix KV; 5 = nhanh nhất, tốn VRAM nhất
    s1_compile: bool = False          # torch.compile từng tầng decoder LLM, chỉ bật trong bước train Stage 1 (thử nghiệm)
    s1_compile_backend: str = "inductor"  # inductor (cần triton trên GPU) | aot_eager | eager (kiểm thử CPU)
    s1_compile_mode: str | None = None    # None | "max-autotune-no-cudagraphs" (chỉ inductor)
    s1_part_weight_clip: tuple = (0.25, 4.0)
    s1_format_warmup_steps: int = 0   # 0 = bỏ Pha 1b text khỏi Stage 1 (v2)
    s1_format_loss_weight: float = 0.5
    # Mẫu câu đích warm-up: "diverse" (nhiều cách diễn đạt, thứ tự vùng ngẫu nhiên, KHÔNG nêu tên method FF++) |
    # "legacy" (1 câu cố định/method — chỉ để tái lập; làm sập entropy trước GRPO).
    s1_warmup_template: str = "diverse"
    patience: int = 2

    # ---- Stage 2: Dual-LoRA ("explain") Diverse Warm-up + Counterfactual GRPO ----
    dual_adapter: bool = True         # PA-E1: "det" đóng băng sau Stage 1; "explain" (LLM-only) train ở Stage 2
    s2_warmup_steps: int = 250        # Stage 2a: SFT diverse warm-up trên adapter "explain"
    s2_warmup_lr_lora: float = 5.0e-5
    part_conditioned_rationale: bool = True  # chèn điểm đo thật từ "det" vào prompt của "explain"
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
    grpo_direct_anchor: float = 0.2   # chỉ dùng khi dual_adapter=False; dual_adapter=True đóng băng "det"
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
    # Không có specialist (hoặc LLM thuần text) thì chỉ concat có nghĩa: YAML không ghi fusion_mode -> mặc định concat
    # thay vì mặc định interleave rồi báo lỗi. Ghi rõ interleave/residual vẫn bị từ chối bên dưới.
    if "fusion_mode" not in d and (not d.get("use_specialist", True) or d.get("vlm_family") == "causal_lm"):
        d["fusion_mode"] = "concat"
    try:
        cfg = MLLMConfig(**d)
    except TypeError as e:
        raise ValueError(f"Thiếu khóa bắt buộc trong MLLMConfig: {e}") from e
    if cfg.vlm_family not in VLM_FAMILIES:
        raise ValueError(f"vlm_family phải thuộc {VLM_FAMILIES}, nhận {cfg.vlm_family!r}")
    if cfg.vlm_chat_template not in CHAT_TEMPLATES:
        raise ValueError(f"vlm_chat_template phải thuộc {CHAT_TEMPLATES}, nhận {cfg.vlm_chat_template!r}")
    if cfg.fusion_mode not in FUSION_MODES:
        raise ValueError(f"fusion_mode phải thuộc {FUSION_MODES}, nhận {cfg.fusion_mode!r}")
    if cfg.vlm_family == "causal_lm":
        if not cfg.use_specialist:
            raise ValueError("vlm_family='causal_lm' (pure text LLM) bắt buộc phải có use_specialist=true")
        if cfg.fusion_mode != "concat":
            raise ValueError("vlm_family='causal_lm' chỉ hỗ trợ fusion_mode='concat'")
    if not cfg.use_specialist and cfg.fusion_mode in ("interleave", "residual"):
        raise ValueError(f"use_specialist=False không thể dùng fusion_mode={cfg.fusion_mode!r}")
    if cfg.vision_lora_last_k < 0:
        raise ValueError(f"vision_lora_last_k phải >= 0, nhận {cfg.vision_lora_last_k}")
    if cfg.lr_vision_lora <= 0:
        raise ValueError(f"lr_vision_lora phải > 0, nhận {cfg.lr_vision_lora}")
    if cfg.s2_warmup_lr_lora <= 0:
        raise ValueError(f"s2_warmup_lr_lora phải > 0, nhận {cfg.s2_warmup_lr_lora}")
    if cfg.projector_warmup_steps < 0 or cfg.s2_warmup_steps < 0:
        raise ValueError("projector_warmup_steps và s2_warmup_steps phải >= 0")
    if cfg.s1_part_loss_weight < 0 or cfg.s1_mil_loss_weight < 0:
        raise ValueError("s1_part_loss_weight và s1_mil_loss_weight phải >= 0")
    if len(cfg.s1_part_weight_clip) != 2 or not (0.0 < cfg.s1_part_weight_clip[0] <= cfg.s1_part_weight_clip[1]):
        raise ValueError(f"s1_part_weight_clip phải là (lo, hi) với 0 < lo <= hi, nhận {cfg.s1_part_weight_clip}")
    for k in ("vlm_image_mean", "vlm_image_std"):
        v = getattr(cfg, k)
        if v is not None and (len(v) != 3 or (k == "vlm_image_std" and min(v) <= 0)):
            raise ValueError(f"{k} phải có 3 giá trị RGB{', đều > 0' if k == 'vlm_image_std' else ''}, nhận {v}")
    if cfg.s1_warmup_template not in WARMUP_TEMPLATES:
        raise ValueError(f"s1_warmup_template phải thuộc {WARMUP_TEMPLATES}, nhận {cfg.s1_warmup_template!r}")
    if cfg.grpo_mode not in GRPO_MODES:
        raise ValueError(f"grpo_mode phải thuộc {GRPO_MODES}, nhận {cfg.grpo_mode!r}")
    if not 0.0 < cfg.rep_label <= 1.0:
        raise ValueError(f"rep_label phải nằm trong (0, 1], nhận {cfg.rep_label}")
    if cfg.s1_compile and cfg.grad_checkpointing:
        raise ValueError("s1_compile chưa hỗ trợ cùng grad_checkpointing")
    if not 1 <= cfg.s1_query_batch <= 5:
        raise ValueError("s1_query_batch phải thuộc [1, 5]")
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
