# Backbone CLIP ViT-L/14

| thư mục | `peft` | ghi chú |
|---|---|---|
| `lora/` | `lora` | LoRA r16/alpha16 trên `q_proj`, `v_proj`; chọn best theo AUC val |

## Model

- `openai/clip-vit-large-patch14`, class `CLIPVisionModel`: ~304M tham số, 24 tầng, dim 1024, patch 14 (256 token ở 224).
- Chuẩn hóa CLIP. `model_revision` ghim ở commit `32bd6428...` (tra API HF 05/12/2026).

## Lệnh (PowerShell, từ thư mục `detector/`, đã activate `.venv`)

```powershell
$cfg = "backbones/clip_vit_l14/lora/config.yaml"
python -m ffd.cli smoke --config $cfg --steps 50                      # giây/bước, VRAM, model_commit
python -m ffd.cli train --config $cfg --set arm=raw_rep               # chỉ arm raw_rep
python -m ffd.cli train --config $cfg --set arm=raw                   # đối chứng raw (cần cho videoboot/realfp)
python -m ffd.videoboot --config $cfg --base raw --arms raw_rep
python -m ffd.realfp --config $cfg --a raw --b raw_rep
```

Hoặc `python -m ffd.cli main --config $cfg` để chạy cả hai arm + videoboot + realfp + summary.

## Ghi chú

- Arm `raw_rep_filt` đã gỡ ở v2 (02/12/2026): `raw_rep` = raw + mọi rep, không lọc.
- Chưa chạy thử trên GPU. Ghi giây/bước, VRAM đỉnh sau smoke.
- Kết quả ViT-L v2 không so trực tiếp với ViT-B/16 (khác patch, độ sâu) hay v1 (dữ liệu PNG 224).
