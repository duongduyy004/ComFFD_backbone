# `detector/mllm` — Tích hợp Qwen3-VL / Qwen3.5 vào `raw_rep_filt` (CompFFD-Reason)

Gói song song với `detector/ffd/`, giữ nguyên đóng băng **`raw_rep_filt/best.pt`** (`CLIP ViT-L/14 + LoRA`) làm Forensic Specialist và nối vào **`Qwen3-VL-4B-Instruct`** (backbone chính; dự phòng `Qwen3-VL-2B-Instruct`) hoặc **`Qwen3.5-4B`** (backbone phụ, cùng vision encoder, LLM lai linear/full attention) qua `ForensicProjector` (`67` tokens = `start + cls + 8×8 spatial + end`, khớp 1-1 với lưới `8×8` của Qwen3 ở `256×256`). Qwen2.5 đã bỏ (YAML cũ ở `CompFFD/_archive/configs_mllm_qwen25/`).

## 1. Cài thêm gói (trong `detector/.venv`)

```powershell
cd detector
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-mllm.txt
python -m pip install -e . --no-deps
```

> **Windows + Python 3.14 + CUDA 13.0:** Cấu hình mặc định đặt `quant_4bit: false` (chạy pure `bf16`, không cần `bitsandbytes`; VRAM thật của Qwen3-VL-4B/Qwen3.5-4B: đo bằng `smoke`). Nếu máy đã cài được `bitsandbytes`, có thể thêm `--set quant_4bit=true` để giảm thêm VRAM.

## 2. Chạy thử trên RTX 5060 Ti 16 GB (từ thư mục `detector/`)

### Bước 1: Smoke test (tải model, đo Peak VRAM & tốc độ trước khi train)
```powershell
python -m mllm.cli smoke --config configs/mllm/qwen3vl_4b_s1.yaml --steps 5
```
Dòng `peak_vram_s2` đo một bước GRPO Stage 2 đầy đủ (M=3 ảnh × G rollout, độ dài tối đa, có backward). Nếu sát hoặc vượt VRAM thì giảm `grpo_group_size` hoặc `grpo_max_new_tokens` trước khi train.

### Bước 2: Huấn luyện Stage 1 (Specialist–Generalist Alignment + Format Warm-up)
```powershell
python -m mllm.cli train-s1 --config configs/mllm/qwen3vl_4b_s1.yaml
```
Kết quả lưu tại `checkpoints/mllm/qwen3vl_4b_s1/`:
- `best/projector.pt` + `best/lora_adapter/` (~100–200 MB),
- `scores_{val,ffpp_test,celebdf}.parquet` (dùng lại được trực tiếp với `python -m ffd.cli calib --run ...`),
- `result_mllm.md` & `result_mllm.json` (đủ 3 nhóm metrics: `AUC_frame/video`, `AP`, `ECE`, `FPR@TPR95`, `bACC@t_val`, `Macro-F1@t_val`, `SPEC@t_val`).

### Bước 3: Sinh bộ kiểm chứng phản thực `rep_val` & `rep_test` (chạy trong `preprocessing/.venv`)
```powershell
cd ..\preprocessing
.\.venv\Scripts\Activate.ps1
python build_rep_eval.py C:\duy_output\preprocessing_v2 --split val  --max-tids 40
python build_rep_eval.py C:\duy_output\preprocessing_v2 --split test --max-tids 140
```
Cần thư mục video FF++ gốc (đọc lại video để cắt fake theo hộp crop của real, như `rep_filt` train). Nếu đường dẫn trong `params.json` đã đổi, thêm `--data-root <thư mục FF++> --splits-dir <thư mục split>`. Bộ `manifest_aug_{val,test}` sinh trước 10/12/2026 phải sinh lại.

`rep_test` là bộ chẩn đoán giải thích (dùng ảnh ghép cặp + annotation vùng trên split test) — ngoại lệ có chủ đích với nguyên tắc 3, không dùng để chọn ngưỡng/checkpoint và không phải test detection.

### Bước 4: Huấn luyện Stage 2 — Counterfactual Anti-Hallucination GRPO (và đối chứng Outcome-only)
```powershell
cd ..\detector
.\.venv\Scripts\Activate.ps1
# Ours: Counterfactual Anti-Hallucination GRPO
python -m mllm.cli train-s2 --config configs/mllm/qwen3vl_4b_s2_cf.yaml

# Ablation baseline (2605.31192): Outcome-only GRPO
python -m mllm.cli train-s2 --config configs/mllm/qwen3vl_4b_s2_outcome.yaml
```

### Bước 5: Chấm điểm đầy đủ (kèm Rationale Mode trên `rep_test` & tập OOD mở rộng)
```powershell
python -m mllm.cli eval --run checkpoints/mllm/qwen3vl_4b_s2_cf --datasets val,ffpp_test,celebdf --rep-test
```

### Suy luận 1 ảnh crop (Direct Mode + Rationale Mode)
```powershell
python -m mllm.cli infer --run checkpoints/mllm/qwen3vl_4b_s2_cf --image <duong_dan_anh.jpg>
```

## 3. Đổi backbone LLM/MLLM linh hoạt hoàn toàn bằng YAML (không sửa code)

Toàn bộ khác biệt giữa các họ MLLM/LLM nằm trong adapter registry `mllm/backbones.py` (`@register_vlm_adapter`). Đổi backbone chỉ cần chọn/sửa các khóa `vlm_family`, `vlm_class`, `vlm_name`, `vlm_chat_template` trong YAML (hoặc `--set` qua CLI):

| Họ (`vlm_family`) | `vlm_class` mẫu | Config mẫu trong `configs/mllm/` | Ghi chú phần cứng |
| :--- | :--- | :--- | :--- |
| `qwen_vl` | `AutoModelForImageTextToText` | `qwen3vl_4b_*.yaml`, `qwen35_4b_*.yaml` | Qwen3-VL, Qwen3.5; ảnh `256×256` → lưới `8×8`; Qwen3.5 cần LoRA thêm `in_proj_qkv, in_proj_z, out_proj` (có cảnh báo nếu LoRA phủ < 90% layer) |
| `llava` | `LlavaForConditionalGeneration`, `InternVLForConditionalGeneration` | `internvl3_2b_s1.yaml`, `llava15_7b_s1.yaml` | `InternVL3-2B` chạy gọn trên 16 GB; `LLaVA-1.5-7B` cần 24–48 GB |
| `gemma3` | `Gemma3ForConditionalGeneration` | `gemma3_4b_s1.yaml` | Multimodal Gemma-3 (chạy `batch_size: 1`, `grad_accum: 32` trên 16 GB) |
| `causal_lm` | `AutoModelForCausalLM` | `qwen3_4b_textonly_s1.yaml` | **Pure Text LLM** (`Qwen3-4B-Instruct-2507`, `Llama-3.2`, `Mistral`, `Gemma-2`) — chỉ nhận `67` forensic tokens từ `raw_rep_filt` (rất nhẹ & làm ablation so với MLLM) |

Ví dụ đổi sang **Qwen3-VL-2B** (nếu 4B vượt VRAM) hay **Llama-3.2-3B** ngay từ dòng lệnh mà không tạo file mới:
```powershell
python -m mllm.cli smoke --config configs/mllm/qwen3vl_4b_s1.yaml --set vlm_name=Qwen/Qwen3-VL-2B-Instruct --set run_name=qwen3vl_2b_s1
python -m mllm.cli smoke --config configs/mllm/qwen3_4b_textonly_s1.yaml --set vlm_name=meta-llama/Llama-3.2-3B-Instruct --set vlm_chat_template=llama3
```

## 4. Họ Qwen (Qwen3-VL chính, Qwen3.5 phụ) — sự thật đã kiểm

Kiểm ngày 11/12/2026 bằng `tests/test_qwen_real_assets.py` (`COMPFFD_NET=1`) và `config.json` trên Hub.

| Checkpoint | `model_type` | LLM | Vision | mean/std, patch | `<|im_end|>` / `<think>` (special?) | len(tokenizer) / vocab |
|---|---|---|---|---|---|---|
| `Qwen/Qwen3-VL-4B-Instruct` | `qwen3_vl` | 36 layer full-attn, H=2560, tie emb | depth 24, deepstack [5, 11, 17] | 0.5/0.5, 16×2 | 151645 / 151667 (không) | 151669 / 151936 |
| `Qwen/Qwen3-VL-2B-Instruct` | `qwen3_vl` | 28 layer, H=2048, tie emb | depth 24, deepstack [5, 11, 17] | 0.5/0.5, 16×2 | 151645 / 151667 (không) | 151669 / 151936 |
| `Qwen/Qwen3.5-4B` (bản instruct; `-Base` là repo riêng) | `qwen3_5` | 24 linear-attn + 8 full-attn, H=2560, tie emb | depth 24, không deepstack | 0.5/0.5, 16×2 | 248046 / 248068 (không) | 248077 / 248320 |
| `Qwen/Qwen3-4B-Instruct-2507` (text-only) | — | — | — | — | 151645 / 151667 (không) | 151669 / — |

Hệ quả: ảnh 256px → lưới 8×8 = 64 token; `<think>` không bị `skip_special_tokens` xoá; vocab còn hàng trống nên thêm
`<|forensic_pad|>` không cần resize embedding.

### Cổng chọn backbone chính (chạy trên GPU, trước khi train)

Model và tokenizer HF được tải vào `detector/hf_cache/`, vì `import mllm` đặt sẵn `HF_HOME`. Nếu bạn tự đặt biến
môi trường `HF_HOME` thì giá trị đó được giữ nguyên. Lưu ý: nếu đã đặt `HF_HUB_CACHE` thì biến này được ưu tiên
hơn `HF_HOME`.

```powershell
# 1) Kernel cho Qwen3.5: chỉ cần fla (chunk_gated_delta_rule - phần nặng). causal-conv1d KHÔNG cần: không có wheel
#    Windows, build cần nvcc; transformers tự dùng F.conv1d (depthwise, kernel 4) thay thế, chi phí nhỏ.
.venv\Scripts\python -m pip install flash-linear-attention
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.venv\Scripts\python -c "from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print('fla OK')"
# 2) Smoke cả hai backbone
py -m mllm.cli smoke --config configs/mllm/qwen3vl_4b_s1.yaml --steps 5
py -m mllm.cli smoke --config configs/mllm/qwen35_4b_s1.yaml --steps 5
```

Ghi `peak_vram_s1`, `peak_vram_s2`, `kl` (≈ 0), giây/step, `sample_fmt_ok`, và cảnh báo fallback kernel.
- Qwen3-VL-4B có `peak_vram_s2 ≥ 14.5 GB`: giảm `grpo_group_size` → `grpo_max_new_tokens`; vẫn vượt thì dùng 2B
  (`--set vlm_name=Qwen/Qwen3-VL-2B-Instruct --set run_name=qwen3vl_2b_s1`).
- Mặc định backbone chính = Qwen3-VL. Chỉ đổi sang Qwen3.5 khi **đồng thời**: `fla` import được, `peak_vram_s2 < 14.5 GB`,
  giây/step ≤ 1.5× Qwen3-VL.
- Lưu ý: ở Qwen3.5, forensic token phải đi qua 24 layer linear-attention (nén trạng thái); chỉ 8 layer full-attention
  đọc trực tiếp được. Unit test với mô hình tí hon khởi tạo ngẫu nhiên cho thấy tín hiệu forensic tới token cuối gần
  như bằng 0 qua các layer linear-attention — đó là hành vi lúc khởi tạo, chưa nói gì về model đã pretrain.

| Backbone | peak_vram_s1 | peak_vram_s2 | s/step S1 | rollout | kernel | fmt_ok zero-shot |
|---|---|---|---|---|---|---|
| Qwen3-VL-4B | (chưa đo) | | | | — | |
| Qwen3.5-4B | (chưa đo) | | | | | |

## 5. Chạy Unit Test trên CPU (không cần GPU/mạng)
```powershell
python -m pytest tests/test_mllm.py -v
```
