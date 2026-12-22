# Backbone CLIP ViT-L/14 (Arm 0–5)

## Model

- `openai/clip-vit-large-patch14`, class `CLIPVisionModel`: ~304M tham số, 24 tầng, dim 1024, patch 14 (256 token ở
  224).
- Chuẩn hóa CLIP. `model_revision` ghim ở commit `32bd6428...` (tra API HF 05/12/2026).

## Config trong `lora/`

| Arm | YAML | Điểm khác biệt |
|---|---|---|
| đối chứng | `raw.yaml` | chỉ raw train + balanced 16/16 + StrongAug |
| đối chứng | `raw_rep.yaml` | raw + mọi rep chưa lọc + balanced 16/8/8 + `rep_label: 0.9` + StrongAug |
| 0 | `config.yaml` | raw + rep đã lọc, sampler `epoch`, nhãn cứng, không StrongAug |
| 1 | `raw_rep_filt.yaml` | balanced 16/8/8 + `rep_label: 0.9` + StrongAug |
| 1+Mask | `raw_rep_filt_mask_noblend.yaml` | Arm 1 + `mask_loss: true`, `lambda_seg: 0.3` (giữ `aug_manifest: manifest_aug`, bỏ qua Arm 2) |
| 2 | `raw_rep_filt_blend.yaml` | + `aug_manifest: manifest_aug_blend` (dữ liệu `aug_blend/` của v2 đã có sẵn; sinh lại thì lấy `build_rep_blend.py` từ tag `preprocessing_v2_monolith`) |
| 3 | `raw_rep_filt_mask.yaml` | + `mask_loss: true`, `lambda_seg: 0.3` |
| 4 | `raw_rep_filt_stress.yaml` | + `peft: lora+ln`, `lr_ln: 2.0e-5`, `p_stress: 0.5`, `stress_k: 0.35` |
| 5 | (không có YAML) | `ffd.cli calib` trên run của arm bất kỳ |

## Lệnh (PowerShell, từ thư mục `detector/`, đã activate `.venv`)

```powershell
$cfg = "backbones/clip_vit_l14/lora/raw_rep_filt_stress.yaml"
python -m ffd.cli smoke    --config $cfg --steps 50       # giây/bước, VRAM, model_commit
python -m ffd.cli gpucheck --config $cfg                  # trước khi chạy thật
python -m ffd.cli train    --config $cfg                  # tự eval sau khi train xong
python -m ffd.cli calib    --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_filt_stress   # Arm 5
```

`eval` lẻ (khi đã chạy `train --no-eval` hoặc cần chấm lại; thêm `--force` nếu đã có `result.json`):

```powershell
python -m ffd.cli eval --run backbones/clip_vit_l14/lora/checkpoints/<run_name>
```

## Ghi chú

- Kết quả ViT-L v2 không so trực tiếp với ViT-B/16 (khác patch, độ sâu) hay với v1 (dữ liệu PNG 224).
