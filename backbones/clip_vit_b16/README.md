# Backbone CLIP ViT-B/16

Chỉ còn `lora/` (LoRA r16/alpha16 trên `q_proj`, `v_proj`, ba arm `raw`, `raw_rep`, `raw_rep_filt`). Config LN-tuning `ln/` đã gỡ ngày
09/12/2026 cùng peft `ln`. Tham số train giống ba arm của ViT-L/14 (`../clip_vit_l14/`).

## Model

- `openai/clip-vit-base-patch16`, class `CLIPVisionModel`: khoảng 86M tham số, 12 tầng, dim 768, patch 16 (196 token ở 224).
- Chuẩn hóa CLIP.

## Lệnh (PowerShell, từ thư mục `detector/`, đã activate `.venv`)

Sửa `data_root` trong YAML của arm theo máy (hoặc thêm `--set data_root=...`).

```powershell
python -m ffd.cli smoke --config backbones/clip_vit_b16/lora/raw_rep_filt.yaml --steps 50
python -m ffd.cli train --config backbones/clip_vit_b16/lora/raw.yaml
python -m ffd.cli train --config backbones/clip_vit_b16/lora/raw_rep.yaml
python -m ffd.cli train --config backbones/clip_vit_b16/lora/raw_rep_filt.yaml
```

## Ghi chú

- Không chọn ViT-B/32: patch 32 quá thô cho artifact cục bộ.
- `lr` 1e-4 giữ từ ViT-L, chưa chỉnh lại; muốn kiểm thì chỉ so trên FF++ val.
- Kết quả ViT-B không so trực tiếp với ViT-L.
