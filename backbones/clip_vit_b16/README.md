# Backbone CLIP ViT-B/16 (mặc định)

Mỗi kiểu fine-tune một thư mục con, có `config.yaml` đầy đủ và `checkpoints/` riêng (khóa `ckpt_root`; nội dung
không đưa lên git):

| thư mục | `peft` | khác biệt |
|---|---|---|
| `lora/` | `lora` | LoRA r16/alpha16 trên `q_proj`, `v_proj`; chọn best theo AUC val. Hash `5a15b889d0bf` = run B16 v2 |
| `ln/` | `ln` | LN-tuning (chỉ mở LayerNorm), `feat_norm: true`, `select_metric: bce` |

Run B16 v2 cũ (trước 03/12/2026) nằm ở `checkpoints/` cạnh file này.

## Model

- `openai/clip-vit-base-patch16`, class `CLIPVisionModel`: khoảng 86M tham số, 12 tầng, dim 768, patch 16 (196 token ở 224).
- Chuẩn hóa CLIP.

## Lệnh (PowerShell, từ thư mục `detector/`, đã activate `.venv`)

Sửa `data_root` trong `config.yaml` của thư mục fine-tune theo máy (hoặc thêm `--set data_root=...` vào mỗi lệnh).

```powershell
python -m ffd.cli smoke --config backbones/clip_vit_b16/lora/config.yaml --steps 50   # giây/bước, VRAM, model_commit
python -m ffd.cli main  --config backbones/clip_vit_b16/lora/config.yaml              # raw, raw_rep + videoboot + realfp + summary
python -m ffd.cli main  --config backbones/clip_vit_b16/ln/config.yaml                # như trên, LN-tuning
```

Kết quả tổng hợp ở `<lora|ln>/checkpoints/summary.md`.

## Số đo

Chưa đo (chưa chạy smoke). Ghi giây/bước, VRAM đỉnh và `model_commit` vào đây sau smoke.

## Ghi chú

- Mặc định từ 27/11, đổi từ ViT-L/14 cho nhẹ hơn. Không chọn ViT-B/32: patch 32 quá thô cho artifact cục bộ.
- `lr` 1e-4 giữ từ ViT-L, chưa chỉnh lại. Muốn kiểm lr thì chỉ so trên FF++ val (xem
  `CompFFD/ke_hoach_run_v2_2026-11-26.md`, mục 6).
- `max_epochs` 15, `num_workers` 4 trên máy GPU hiện tại (run v2 dùng 8; không vào hash).
- Kết quả ViT-B không so trực tiếp với kết quả ViT-L của v1.
