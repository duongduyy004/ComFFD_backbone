"""Trunk vision đóng băng + phần học (LoRA qua peft, hoặc LN-tuning); trả CLS và patch token nhiều tầng.
Backbone chọn hoàn toàn bằng config.

`peft`: "lora" = LoRA trên `lora_targets` (như cũ). "ln" = LN-tuning: mọi trọng số đóng băng trừ weight/bias của
các `nn.LayerNorm` trong vision encoder (pre/post layernorm và hai LN mỗi tầng), như Yermakov và cs.
(arXiv 2503.19683, mục 3.4: "LN-Tuning ... unfreezes linear norm layers"). `self.attn_impl` ghi cách tính attention
thực tế (sdpa/eager), để đo tốc độ.

Khóa config quyết định backbone (xem `backbones/<backbone>/<peft>/config.yaml`):
- `model_class`: tên class trong `transformers` (vd `CLIPVisionModel`, `Dinov2Model`, `ViTModel`).
- `model_name`, `model_revision`: checkpoint HF và commit ghim.
- `image_mean`, `image_std`: chuẩn hóa ảnh của backbone (RGB, thang [0, 1]). Chuẩn hóa nằm trong trunk
  (`Normalize`), transform chỉ trả ảnh RGB [0, 1].
- `lora_targets`: tên module attention của backbone (CLIP và DINOv2 trong transformers 5.x: `q_proj`/`v_proj`;
  kiểm bằng `model.named_modules()` khi thêm backbone mới).
Điều kiện với backbone: output có `hidden_states` (token 0 = CLS) và `pooler_output`; config có
`num_hidden_layers`, `hidden_size`. SigLIP (không có CLS token) không thỏa.

`vision_config` cho phép test dựng model nhỏ ngẫu nhiên (không tải trọng số).
`self.commit` = commit HF đã resolve (`resolve_commit`), hoặc "local" khi dựng từ vision_config.
Trạng thái: chưa chạy thử trên GPU.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def resolve_commit(model_name, revision=None):
    """Commit HF đã resolve, lấy từ đường dẫn cache `.../snapshots/<commit>/config.json`.

    transformers >= 5 không còn giữ `config._commit_hash` (luôn None). Thư mục local -> "local:<path>".
    Không resolve được -> ValueError (không để None lọt vào run_info, vì eval so None == None sẽ qua).
    """
    from pathlib import Path

    if Path(model_name).is_dir():
        return f"local:{Path(model_name).resolve()}"
    from huggingface_hub import hf_hub_download

    p = Path(hf_hub_download(model_name, "config.json", revision=revision))
    if p.parent.parent.name != "snapshots":
        raise ValueError(f"không resolve được commit HF của {model_name!r} (đường dẫn cache lạ: {p})")
    return p.parent.name


def model_cls(model_class: str):
    """Class `transformers.<model_class>`; tên sai -> ValueError."""
    import transformers

    cls = getattr(transformers, model_class, None)
    if cls is None or not hasattr(cls, "from_pretrained"):
        raise ValueError(f"model_class {model_class!r} không phải model trong transformers")
    return cls


def load_vision_model(model_class, model_name, model_revision=None, vision_config=None):
    """(model, commit). vision_config (test) -> model ngẫu nhiên từ config đó, commit "local"."""
    cls = model_cls(model_class)
    if vision_config is not None:
        return cls(vision_config), "local"
    return cls.from_pretrained(model_name, revision=model_revision), resolve_commit(model_name, model_revision)


class Normalize(nn.Module):
    """(x - mean) / std theo kênh, x là RGB [0, 1]. Buffer không lưu vào state_dict (lấy lại từ config)."""

    def __init__(self, mean, std):
        super().__init__()
        self.mean_t, self.std_t = tuple(float(v) for v in mean), tuple(float(v) for v in std)
        self.register_buffer("mean", torch.tensor(self.mean_t).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(self.std_t).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        return (x - self.mean) / self.std


def cast_frozen_bf16(model: nn.Module) -> int:
    """Chuyển trọng số Linear/Conv2d đóng băng (requires_grad=False) sang bfloat16 (dùng trên CUDA kèm autocast bf16).

    Dưới torch.autocast('cuda', bfloat16), các lớp này vốn bị ép sang bf16 ở mọi bước forward/backward; ép sẵn một lần
    bỏ hàng trăm lần copy/cast mỗi bước và tiết kiệm ~600 MB VRAM (ViT-L) mà không đổi phép toán.
    LayerNorm, embedding và mọi tham số requires_grad=True (LoRA, head, mask_head) giữ nguyên fp32."""
    n = 0
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            for p in m.parameters(recurse=False):
                if not p.requires_grad and p.is_floating_point() and p.dtype == torch.float32:
                    p.data = p.data.to(torch.bfloat16)
                    n += 1
    return n


class LoraTrunk(nn.Module):
    def __init__(self, model_name, lora_r, lora_alpha, lora_dropout, lora_targets, tap_layers,
                 grad_checkpointing, vision_config=None, model_revision=None, model_class="CLIPVisionModel",
                 image_mean=CLIP_MEAN, image_std=CLIP_STD, peft="lora"):
        super().__init__()
        from peft import LoraConfig, get_peft_model

        vit, self.commit = load_vision_model(model_class, model_name, model_revision, vision_config)
        self.norm = Normalize(image_mean, image_std)
        self.dim = vit.config.hidden_size
        self.grid = vit.config.image_size // vit.config.patch_size  # cạnh lưới patch (ViT-L/14 @224: 16)
        self.num_layers = vit.config.num_hidden_layers
        self.tap_layers = tuple(tap_layers)
        bad = [l for l in self.tap_layers if not 1 <= l <= self.num_layers]
        if bad:
            raise ValueError(f"tap_layers ngoài [1, {self.num_layers}]: {bad}")
        for p in vit.parameters():
            p.requires_grad_(False)
        if grad_checkpointing:
            vit.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            vit.enable_input_require_grads()
        self.peft = peft
        self.attn_impl = str(getattr(vit.config, "_attn_implementation", None))
        if peft == "lora":
            lcfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                              target_modules=list(lora_targets), bias="none")
            self.base = get_peft_model(vit, lcfg)
        elif peft == "ln" or peft == "lora+ln":
            if peft == "lora+ln":  # Arm 4: LoRA như "lora", rồi mở thêm mọi nn.LayerNorm (lr riêng, xem train.build_param_groups)
                lcfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                  target_modules=list(lora_targets), bias="none")
                vit = get_peft_model(vit, lcfg)
            n_ln = 0
            for m in vit.modules():
                if isinstance(m, nn.LayerNorm):
                    for p in m.parameters():
                        p.requires_grad_(True)
                    n_ln += 1
            if n_ln == 0:
                raise ValueError(f"peft='ln' nhưng {model_class} không có nn.LayerNorm")
            self.base = vit
        else:
            raise ValueError(f"peft phải là 'lora', 'ln' hoặc 'lora+ln', nhận {peft!r}")

    def ln_param_names(self) -> set:
        """Tên (tương đối với trunk) các tham số LayerNorm đang được train (rỗng khi peft='lora')."""
        if self.peft not in ("ln", "lora+ln"):
            return set()
        out = set()
        for mn, m in self.named_modules():
            if isinstance(m, nn.LayerNorm):
                out |= {f"{mn}.{pn}" for pn, p in m.named_parameters() if p.requires_grad}
        return out

    def forward(self, x):
        want = bool(self.tap_layers)
        o = self.base(pixel_values=self.norm(x), output_hidden_states=want)
        patch = {l: o.hidden_states[l][:, 1:] for l in self.tap_layers} if want else {}
        # patch_last: token patch tầng cuối (không CLS), cho đầu mask phụ (Arm 3)
        return {"cls": o.pooler_output, "patch": patch, "patch_last": o.last_hidden_state[:, 1:]}

    def _last_layer_and_post(self):
        """(lớp encoder cuối, post_layernorm) của vision model; dùng được cho model bọc peft lẫn model trơn."""
        m = self.base.get_base_model() if hasattr(self.base, "get_base_model") else self.base
        return m.encoder.layers[-1], m.post_layernorm

    def _apply_stress(self, h: torch.Tensor, stress_mask: torch.Tensor, k: float, generator) -> torch.Tensor:
        """Thay top ceil(k·N) patch của các hàng stress_mask bằng nhiễu chuẩn cùng std với hàng đó.
        Tránh đồng bộ GPU->CPU bằng cách đếm chỉ số trên CPU khi stress_mask nằm trên CPU."""
        if stress_mask.device.type == "cpu":
            rows_cpu = stress_mask.nonzero().flatten()
            n_rows = int(rows_cpu.numel())
            if not n_rows:
                return h
            rows = rows_cpu.to(h.device, non_blocking=True)
        else:
            rows = stress_mask.nonzero().flatten()
            n_rows = int(rows.numel())
            if not n_rows:
                return h
        h = h.clone()  # tránh ghi tại chỗ lên nút trung gian autograd
        n = h.shape[1] - 1
        m = math.ceil(k * n)
        with torch.no_grad():
            cos = F.cosine_similarity(h[rows, 1:], h[rows, :1], dim=-1)  # [R, N]
            top = cos.topk(m, dim=1).indices + 1  # chỉ số token (bỏ CLS)
            std = h[rows, 1:].float().std(dim=(1, 2))  # độ lệch chuẩn vô hướng theo hàng
            z = torch.randn(n_rows, m, h.shape[-1], generator=generator, device=generator.device)
            noise = z.to(device=h.device, dtype=h.dtype) * std.to(h.dtype)[:, None, None]
        h[rows[:, None], top] = noise
        return h

    def forward_stress(self, x, stress_mask, k: float, generator):
        """Selective Patch Stress (Arm 4): ở hàng có stress_mask, thay top ceil(k·N) patch (cos với CLS cao nhất, tính
        trên đầu vào của lớp cuối) bằng nhiễu chuẩn có độ lệch chuẩn bằng std token patch của hàng đó, rồi chạy
        lớp cuối và post_layernorm MỘT LẦN (không chạy trùng lớp cuối và không lưu toàn bộ hidden_states khi không cần)."""
        want = bool(self.tap_layers)
        m = self.base.get_base_model() if hasattr(self.base, "get_base_model") else self.base
        if hasattr(m, "embeddings") and hasattr(m, "encoder") and hasattr(m.encoder, "layers") and hasattr(m, "post_layernorm"):
            h = m.embeddings(self.norm(x))
            pre_ln = getattr(m, "pre_layrnorm", None)
            if pre_ln is not None:
                h = pre_ln(h)
            tap_set = set(self.tap_layers) if want else ()
            patch = {}
            layers = m.encoder.layers
            for idx, layer in enumerate(layers[:-1], 1):
                h = layer(h, None)
                if isinstance(h, tuple):
                    h = h[0]
                if want and idx in tap_set:
                    patch[idx] = h[:, 1:]
            h = self._apply_stress(h, stress_mask, k, generator)
            out = layers[-1](h, None)
            out = out[0] if isinstance(out, tuple) else out
            if want and self.num_layers in tap_set:
                patch[self.num_layers] = out[:, 1:]
            return {"cls": m.post_layernorm(out[:, 0]), "patch": patch, "patch_last": out[:, 1:]}

        # Fallback cho họ backbone không theo cấu trúc CLIPVisionModel
        o = self.base(pixel_values=self.norm(x), output_hidden_states=True)
        h = self._apply_stress(o.hidden_states[-2], stress_mask, k, generator)
        last, post = self._last_layer_and_post()
        out = last(h, None)
        out = out[0] if isinstance(out, tuple) else out
        L = self.num_layers
        patch = {l: (o.hidden_states[l] if l < L else out)[:, 1:] for l in self.tap_layers} if want else {}
        return {"cls": post(out[:, 0]), "patch": patch, "patch_last": out[:, 1:]}


class NormalizedVision(nn.Module):
    """Backbone đóng băng (không LoRA) nhận ảnh RGB [0, 1]; dùng cho cache đặc trưng (`ffd.features`)."""

    def __init__(self, vit, image_mean, image_std):
        super().__init__()
        self.vit, self.norm = vit, Normalize(image_mean, image_std)
        self.config = vit.config

    def forward(self, pixel_values, **kw):
        return self.vit(pixel_values=self.norm(pixel_values), **kw)
