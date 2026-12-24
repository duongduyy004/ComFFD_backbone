# `detector/mllm` — CompFFD-MLLM v2 (Qwen3-VL / Qwen3.5 + `raw_rep_s321`)

Gói song song với `detector/ffd/`, tích hợp **`raw_rep_s321/best.pt`** (`CLIP ViT-L/14 + LoRA`) với **`Qwen3-VL-4B-Instruct`** (chính) / **`Qwen3.5-4B`** (phụ) qua kiến trúc v2:

1. **Đầu vào & Nhánh Generalist (`512×512`):**
   - Mỗi nhánh resize thẳng 1 lần từ crop gốc: Qwen về `512×512` (`vlm_native_resize: true`, lưới **`16×16 = 256` tokens** khớp 1-1 với `raw_rep_s321 @ 224`), specialist về `224×224`; không ảnh nào đi qua kích thước trung gian. Lúc train hai nhánh dùng chung một bộ tham số `StrongAug + flip`: nhánh 224 trùng từng bit với `train_transform` của ffd; nhánh 512 nhân σ/kernel blur theo tỉ lệ `512/224`, nhiễu cùng σ mỗi pixel, cùng tỉ lệ down-up, cùng QF JPEG.
   - Mở LoRA trên **`K = 8` block cuối** (`blocks.16..23`, `qkv, proj`, `lr = 2e-5`); 16 block đầu & `merger` đóng băng.
   - Tùy chọn `specialist_tap_layers: [12, 18, 24]` để gộp đa tầng CLIP ViT-L/14 bằng LayerNorm + Softmax học được.
2. **Fusion (`PA-F1` Interleaving / `PA-F2` Residual):**
   - `ForensicProjector` giữ nguyên lưới `16×16` (bỏ `Conv2d k=2,s=2`), xuất `3` token toàn cục `[start, cls, end]` + `256` spatial tokens.
   - `fusion_mode: interleave` (`PA-F1`, `515` tokens): xen kẽ từng cặp `[img(r,c), fp(r,c)]` với hook 3D M-RoPE khóa `(h, w)` và tách trục `t`.
   - `fusion_mode: residual` (`PA-F2`, `259` tokens, file `qwen3vl_4b_s1_residual.yaml`): cộng `LayerScale` lên 256 embedding lưới Qwen nếu `interleave` chạm trần VRAM 16 GB.
3. **Đầu ra & Huấn luyện Dual-LoRA:**
   - **Stage 1 (`"det"` + Projector + Vision LoRA):** Warm-up Projector `150` bước (`projector_warmup_steps`), sau đó train đồng bộ FS-SFT Direct Global + Direct Part-Probing (`1` global + `4` part queries `eyes, nose, mouth, skin`, cân bằng dương/âm nội bộ `rep`, MIL max-part trên `raw fake`) với `frames_per_video: 12`. Bỏ hẳn Pha 1b text khỏi Stage 1 (`s1_format_warmup_steps: 0`).
   - **Stage 2 (`"explain"`, LLM-only; đóng băng 100% `"det"` + Projector + Vision):** Stage 2a SFT `diverse` warm-up (`250` bước) với prompt Part-Conditioned (chèn xác suất thật từ `"det"`), sau đó Stage 2b Counterfactual GRPO (`PA-R2`).

---

## 1. Cài thêm gói (trong `detector/.venv`)

```powershell
cd detector
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-mllm.txt
python -m pip install -e . --no-deps
```

---

## 2. Chạy trên RTX 5060 Ti 16 GB (từ thư mục `detector/`)

### Bước 1: Smoke test (đo `peak_vram_s1` và `peak_vram_s2` trước khi train)
```powershell
python -m mllm.cli smoke --config configs/mllm/qwen3vl_4b_s1.yaml --steps 5
```
- Nếu `peak_vram_s2 >= 14.5 GB` hoặc OOM ở `512px + interleave`, chuyển sang bản dự phòng **259 tokens (`PA-F2` Residual)** bằng 1 lệnh:
```powershell
python -m mllm.cli smoke --config configs/mllm/qwen3vl_4b_s1_residual.yaml --steps 5
```

### Bước 2: Huấn luyện Stage 1 (`"det"` — Detection + Direct Part-Probing)
```powershell
python -m mllm.cli train-s1 --config configs/mllm/qwen3vl_4b_s1.yaml
```
Kết quả lưu tại `checkpoints/mllm/qwen3vl_4b_s1_raw_rep_s321/`:
- `best/projector.pt` + `best/lora_adapter/det/`,
- `scores_{val,ffpp_test,celebdf}.parquet` (gồm `logit`, `logit_max_part`, `logit_{eyes,nose,mouth,skin}`),
- `result_mllm.md` & `result_mllm.json`.

### Bước 3: Chấm kèm `rep_test` cho Stage 1 (Nhóm C1 Direct Part-Probing)
```powershell
python -m mllm.cli eval --run checkpoints/mllm/qwen3vl_4b_s1_raw_rep_s321 --datasets val,ffpp_test,celebdf --rep-test
```

### Bước 4: Huấn luyện Stage 2 (`"explain"` — 2a Diverse Warm-up + 2b Counterfactual GRPO)
```powershell
python -m mllm.cli train-s2 --config configs/mllm/qwen3vl_4b_s2_cf.yaml
```
Theo dõi đứng hình trong `train_log.csv`: xem `frac_zero_adv` / `frac_zero_adv_rep`, `uniq_text_frac`, và `val_part_bacc` / `val_n_distinct_rep_text`. Vì `"det"` đã đóng băng, `AUC` và `Part-bACC` của nhánh detection không đổi qua Stage 2.

### Bước 5: Đánh giá đầy đủ & Suy luận
```powershell
python -m mllm.cli eval --run checkpoints/mllm/qwen3vl_4b_s2_cf_raw_rep_s321 --datasets val,ffpp_test,celebdf --rep-test
python -m mllm.cli infer --run checkpoints/mllm/qwen3vl_4b_s2_cf_raw_rep_s321 --image <duong_dan_anh.jpg>
```

---

## Probe H0: token specialist có thông tin vùng không? (branch `feat/llm-integration`)
```powershell
python -m mllm.probe_h0 --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_s321 --data-root C:\duy_output\preprocessing_v2
python -m mllm.probe_h0 --run backbones/clip_vit_l14/lora/checkpoints/raw_s321 --data-root C:\duy_output\preprocessing_v2
```
- Cần `ffpp/manifest_aug_val.parquet` sinh bằng `preprocessing/ffpp_rep_eval.py` (có cột `in_cprf`). Chỉ đọc FF++ train/val.
- `--filter-mode`: `none` (mặc định, số chính), `stratified` (train lấy đều theo vùng × method), `cprf` (bộ lọc cũ). Train và val luôn cùng bộ lọc.
- Ghi `checkpoints/probe_h0/<tên run>_<filter-mode>/{result_h0.md, result_h0.json, scores_h0.parquet}`. Quy tắc kết luận nằm ở `verdict` trong `probe_h0.py`.

---

## Đầu vùng (Pha 2): vùng nào bị thay và ở đâu
```powershell
# chạy thử
python -m mllm.region_head train --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_s321 --data-root C:\duy_output\preprocessing_v2 --max-train 640 --max-val 200 --epochs 1 --out checkpoints/region_head/smoke_loc
# chạy thật
python -m mllm.region_head train --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_s321 --data-root C:\duy_output\preprocessing_v2
# chỉ sau khi đã chốt trên val
python -m mllm.region_head eval --head checkpoints/region_head/raw_rep_s321_fake16_loc6 --split test --data-root C:\duy_output\preprocessing_v2
```
- Cần `ffpp/e0/` sinh bằng `preprocessing/ffpp_labels_e0.py`, gồm phần `--splits train_fake`. Specialist đóng băng; chỉ train đầu vùng và một đầu đối chứng (học trên ảnh real nên chỉ biết vị trí).
- `lora_loc`: mỗi đầu có LoRA riêng (rank 8, lr 1e-4) ở 6 tầng cuối của CLIP; token tầng 24 được tính lại, điểm của specialist không đổi. `--loc-layers 0` = token đóng băng như hai lần train đầu.
- Chỉ nêu vùng khi specialist báo fake (ngưỡng fit trên val, tối đa 7% ảnh real bị báo nhầm); mốc "luôn mouth" chịu cùng điều kiện.
- Mỗi batch: 32 rep + 32 real + 16 fake gốc FF++ train (đều theo method). `--fake-per-batch 0` = chỉ rep và real, như lần train đầu.
- Ghi `checkpoints/region_head/<tên run>_fake<K>_loc<L>/`: `head.pt` (hai đầu, `lora_loc`, ngưỡng vùng và ngưỡng specialist fit trên val, mask trung bình từng method), `result_<split>.{md,json}`, `scores_{rep,fake}_<split>.parquet`, `train_log.csv`. Đã có `head.pt` thì từ chối, trừ khi thêm `--force`.
- Số chính: Part-AUC trong từng method trên nhãn E0. Cổng nằm ở `gate` trong `region_head.py`; `eval --split test` chỉ báo cáo, không fit gì.

---

## 3. Chạy Unit Test trên CPU (không cần GPU/mạng)
```powershell
python -m pytest tests/test_mllm.py -v
python -m pytest tests -q
```
