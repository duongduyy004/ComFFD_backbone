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

### Các arm (`strong_aug: true`, `sampler: balanced`) trong `lora/`

| # | `run_name` / YAML | `arm` | Điểm khác biệt |
|---|---|---|---|
| 1 | `lora/raw.yaml` | `raw` | Đối chứng raw + balanced 16/16 + StrongAug |
| 2 | `lora/raw_rep.yaml` | `raw_rep` | raw + mọi rep chưa lọc + balanced 16/8/8 + `rep_label: 0.9` + StrongAug |
| 3 | `lora/raw_rep_filt.yaml` | `raw_rep_filt` | Arm 1: raw + rep đã lọc + balanced 16/8/8 + `rep_label: 0.9` + StrongAug |
| 4 | `lora/raw_rep_filt_blend.yaml` | `raw_rep_filt` | Arm 2: + `aug_manifest: manifest_aug_blend` |
| 5 | `lora/raw_rep_filt_mask.yaml` | `raw_rep_filt` | Arm 3: + `mask_loss: true`, `lambda_seg: 0.3` |
| 6 | `lora/raw_rep_filt_stress.yaml` | `raw_rep_filt` | Arm 4: + `peft: lora+ln`, `lr_ln: 2.0e-5`, `p_stress: 0.5`, `stress_k: 0.35` |

Lệnh `ffd.cli train` **tự động chạy `eval`** (`val`, `ffpp_test`, `celebdf`) ngay sau khi train xong (thêm `--no-eval` nếu chỉ muốn train). Chạy từng arm:

```powershell
# 1. raw (balanced 16/16 + StrongAug)
python -m ffd.cli train --config backbones/clip_vit_l14/lora/raw.yaml

# 2. raw_rep (raw + mọi rep chưa lọc + balanced 16/8/8 + StrongAug)
python -m ffd.cli train --config backbones/clip_vit_l14/lora/raw_rep.yaml

# 3. raw_rep_filt (Arm 1: raw + rep đã lọc + balanced 16/8/8 + StrongAug)
python -m ffd.cli train --config backbones/clip_vit_l14/lora/raw_rep_filt.yaml

# 4. raw_rep_filt_blend (Arm 2: cần chạy preprocessing/build_rep_blend.py --write trước)
python -m ffd.cli train --config backbones/clip_vit_l14/lora/raw_rep_filt_blend.yaml

# 5. raw_rep_filt_mask (Arm 3: + auxiliary patch mask loss)
python -m ffd.cli train --config backbones/clip_vit_l14/lora/raw_rep_filt_mask.yaml

# 6. raw_rep_filt_stress (Arm 4: + LoRA+LN + Selective Patch Stress)
python -m ffd.cli train --config backbones/clip_vit_l14/lora/raw_rep_filt_stress.yaml
```

Chạy `eval` lẻ (khi chạy `train --no-eval` hoặc cần chấm lại; thêm `--force` nếu đã có `result.json`):

```powershell
python -m ffd.cli eval --run backbones/clip_vit_l14/lora/checkpoints/raw
python -m ffd.cli eval --run backbones/clip_vit_l14/lora/checkpoints/raw_rep
python -m ffd.cli eval --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_filt
python -m ffd.cli eval --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_filt_blend
python -m ffd.cli eval --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_filt_mask
python -m ffd.cli eval --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_filt_stress
```

Arm 5 (`calib`, không cần GPU — chạy sau khi train/eval xong) và so sánh mức video:

```powershell
python -m ffd.cli calib --run backbones/clip_vit_l14/lora/checkpoints/raw
python -m ffd.cli calib --run backbones/clip_vit_l14/lora/checkpoints/raw_rep
python -m ffd.cli calib --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_filt
python -m ffd.cli calib --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_filt_blend
python -m ffd.cli calib --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_filt_mask
python -m ffd.cli calib --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_filt_stress

python -m ffd.videoboot --ckpt-root backbones/clip_vit_l14/lora/checkpoints --base raw --arms raw_rep raw_rep_filt raw_rep_filt_blend raw_rep_filt_mask raw_rep_filt_stress
```

## Ghi chú

- Arm `raw_rep_filt` đã gỡ ở v2 (02/12/2026): `raw_rep` = raw + mọi rep, không lọc.
- Chưa chạy thử trên GPU. Ghi giây/bước, VRAM đỉnh sau smoke.
- Kết quả ViT-L v2 không so trực tiếp với ViT-B/16 (khác patch, độ sâu) hay v1 (dữ liệu PNG 224).
