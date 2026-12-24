# ffd: detector CLIP + LoRA cho ablation Arm 0–5 (CompFFD)

Code train/eval cho các arm trong `../ablation_arms_design.md`. Mọi arm train trên cùng tập `raw_rep_filt`: ảnh raw
FF++ train cộng ảnh tăng cường `rep` (nhãn 1) đã lọc, chỉ giữ rep có `r >= 0.75` và `mask_frac_final >=` median của
mọi rep (`ffd/data/augfilter.py`). Hằng số lọc ghi vào `run_info.json` (`arm_constants`); run cũ có hằng số khác thì
không resume. Arm 1–4 khác nhau ở các khóa config; Arm 5 là hậu xử lý (`calib`). Hai đối chứng cùng `sampler: balanced`
và `strong_aug: true`: `raw` (chỉ raw train, batch 16 real/16 fake) và `raw_rep` (raw + mọi rep không lọc, batch
16/8/8, `rep_label: 0.9`). Đánh giá trên FF++ val, FF++ test, Celeb-DF.

Đã gỡ ngày 09/12/2026 (vẫn còn trong lịch sử git, commit `0d0de57`):
- lệnh `main` (R0/R1 + videoboot + realfp + summary); arm `raw`, `raw_rep` vẫn giữ làm đối chứng;
- `diagnose`, `lora-scale`, cache đặc trưng + probe (`ffd.features`, `ffd.probe`);
- peft `ln` thuần, `feat_norm`, `select_metric: bce`, config ViT-B `ln/`.

Config hoặc `run_info.json` cũ còn `feat_norm: false`, `select_metric: auc` vẫn đọc được (hai khóa này bị bỏ qua,
`config_hash` không đổi). Giá trị khác thì báo lỗi.

Seam đã bỏ từ 02/12/2026. Manifest sinh trước ngày đó còn dòng `kind = seam`: `ffd.data.ffpp.aug_frames` bỏ các dòng
này, nên chúng không bao giờ vào train.

Trạng thái: code chạy test CPU (CLIP tí hon, dữ liệu tổng hợp MINH HỌA). Code tốc độ (08/12/2026) chưa chạy thử trên
GPU, phải chạy `gpucheck` trước khi train tiếp.

## Cài đặt

Venv riêng cho detector (PowerShell, trong thư mục `detector/`):

```powershell
py -3.14 -m venv .venv                            # máy GPU: Python 3.14; máy local: py -3.15
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements-gpu.txt     # máy GPU; máy local không GPU: requirements-cpu.txt
python -c "import torch, transformers, cv2; print(torch.__version__, torch.cuda.is_available())"
```

- `requirements-gpu.txt` (torch cu130, Python 3.14) và `requirements-cpu.txt` (torch CPU, Python 3.15, chỉ chạy test)
  đã ghi phiên bản torch; `requirements.txt` là phần chung, không cài trực tiếp.
- Không cài torchvision. Detector độc lập với preprocessing: chỉ đọc dữ liệu trên đĩa.
- Mỗi terminal mới: activate lại rồi gọi `python -m ffd.cli ...` (không dùng `py`).

## Config

```
backbones/
  clip_vit_l14/          openai/clip-vit-large-patch14
    lora/
      config.yaml                             config gốc (backbone + train + máy)
      raw.yaml, raw_rep.yaml, raw_rep_filt.yaml   3 arm chính (balanced + StrongAug), xem bảng dưới
      checkpoints/                            ckpt_root (nội dung không lên git)
  clip_vit_b16/lora/     ViT-B/16: raw.yaml, raw_rep.yaml, raw_rep_filt.yaml (cùng tham số train với ViT-L/14)
```

Lệnh chạy từ thư mục `detector/`; `ckpt_root` tương đối với `detector/`. Sửa `data_root` trong config = `out_root` của
preprocessing (thư mục chứa `ffpp/` và `celebdf/`), hoặc thêm `--set data_root=...`. Mọi khóa đổi được tạm thời bằng
`--set k=v`; khóa lạ báo lỗi.

| Arm | YAML (`backbones/clip_vit_l14/lora/`) | Cấu hình chính |
|---|---|---|
| `raw` | `raw.yaml` | `arm: raw`, `sampler: balanced` (16 Real / 16 Fake), `strong_aug: true` |
| `raw_rep` | `raw_rep.yaml` | `arm: raw_rep`, `sampler: balanced` (16/8/8), `rep_label: 0.9`, `strong_aug: true` |
| `raw_rep_filt` | `raw_rep_filt.yaml` | `arm: raw_rep_filt` (lọc `r >= 0.75`, `mask_frac_final >= median`), `sampler: balanced` (16/8/8), `rep_label: 0.9`, `strong_aug: true` |
| `calib` | (không có YAML) | Hậu xử lý: T và τ* (Youden J) fit trên FF++ val, video = top-30% frame |

`tests/test_config.py` khóa `config_hash` của ba YAML này. Kiểm dữ liệu trước khi train:
`python -m ffd.check_data --data-root C:\duy_output\preprocessing_v2`. Run mới phải đặt `--set run_name=...`:
**không `train --force` với run_name `raw`, `raw_rep`, `raw_rep_filt`**, lệnh đó xóa kết quả chính.

Tham số train chung: `lr: 1.0e-4`, `max_epochs: 15`, `patience: 3`, `batch_size: 32`, LoRA r16/alpha16 trên `q_proj`,
`v_proj`, `warmup_frac: 0.05`, `p_jpeg: 0.5` (bị bỏ qua khi `strong_aug: true`). Best epoch theo AUC frame FF++ val
(hòa trong 1e-4 thì lấy BCE val thấp hơn).

Ngoài `config_hash` (không đổi phép toán, hoặc chỉ lệch ở mức làm tròn): `data_root`, `ckpt_root`, `run_name`,
`num_workers`, `grad_checkpointing`, `compile`, `eval_batch_size`. Khóa mới mà để ở giá trị mặc định cũng không vào hash,
nên run cũ vẫn resume được. Mọi khóa còn lại vào hash: đổi chúng thì `--resume` báo lỗi.

Tốc độ (08/12/2026): `compile: true` dùng torch.compile cho trunk (cần triton); `eval_batch_size` là batch khi chấm
val, `null` thì dùng `batch_size`. Đo trước bằng `python -m ffd.cli bench --config <yaml>`.

### Test

```powershell
python -m pytest -q                                                                     # CPU, MINH HỌA
$env:FFD_REAL_CONFIG = "<yaml>"; python -m pytest -q --run-gpu tests/test_smoke_gpu.py  # máy GPU, dữ liệu thật
```

## Thứ tự chạy

PowerShell, thư mục `detector/`, đã activate `.venv`; `$cfg` = YAML của arm.

1. **smoke** (GPU, backbone thật): vài bước train, in giây/bước, VRAM đỉnh, `model_commit`; chép 16 ảnh `rep` vào
   `<ckpt_root>/smoke/samples/` để duyệt bằng mắt. `model_revision` trong config phải trùng `model_commit`.
   ```powershell
   python -m ffd.cli smoke --config $cfg --steps 50
   ```
2. **gpucheck** (GPU; chạy lại sau mỗi lần đổi torch/transformers/peft hoặc code tốc độ). Lệnh so code hiện tại với
   hành vi trước 08/12/2026 (commit `4f10793`):
   - Phần A, backbone thật, ảnh ngẫu nhiên: cast bf16, `forward_stress`, `mask_loss`, quỹ đạo 20 bước, logit eval.
   - Phần B, CLIP tí hon trên data tổng hợp: train + eval end-to-end trên CUDA, cộng phép thử NaN.

   PASS khi sai khác ≤ max(3 × nền nhiễu GPU, atol). Có FAIL thì mã thoát 1; xem
   `<ckpt_root>/gpucheck/gpucheck.{json,txt}`. Chạy với YAML của Arm 3 và Arm 4 để đi qua nhánh mask và stress. Thêm
   `--compile` nếu định bật `compile: true`.
   ```powershell
   python -m ffd.cli gpucheck --config $cfg [--compile]
   if ($LASTEXITCODE -ne 0) { throw "gpucheck FAIL: không chạy thật" }
   ```
3. **train** từng arm. Lệnh tự chạy `eval` sau khi train xong; thêm `--no-eval` nếu chỉ muốn train.
   ```powershell
   python -m ffd.cli train --config backbones/clip_vit_l14/lora/raw.yaml [--resume | --force] [--no-eval]
   python -m ffd.cli train --config backbones/clip_vit_l14/lora/raw_rep.yaml [--resume | --force] [--no-eval]
   python -m ffd.cli train --config backbones/clip_vit_l14/lora/raw_rep_filt.yaml [--resume | --force] [--no-eval]
   python -m ffd.cli eval  --run backbones/clip_vit_l14/lora/checkpoints/<run_name> [--datasets val,ffpp_test,celebdf] [--force] [--data-root <data_root trên máy này>]
   ```
5. **calib** (Arm 5, không cần GPU). Cần `scores_val.parquet`, ghi `result_calib.json`. T và τ* chỉ fit trên FF++ val;
   FF++ test và Celeb-DF chỉ được áp, không bao giờ dùng để fit.
   ```powershell
   python -m ffd.cli calib --run backbones/clip_vit_l14/lora/checkpoints/<run_name>
   ```

6. **Cross-dataset** (DFD, UADFV, WildDeepfake; dữ liệu do `preprocessing/{dfd,uadfv,wilddeepfake}.py` sinh). Chọn bộ cần chấm ở
   dòng `test` của `configs/cross_test.yaml` (một hoặc nhiều bộ), rồi chạy:
   ```powershell
   python -m ffd.cross_test --config configs/cross_test.yaml
   ```
   Kết quả ở `cross-test/<bộ>/<run>/{result.json,result.md,scores.parquet}`, không ghi gì vào thư mục checkpoint. Bộ nào đủ 9 run
   `<arm>_s{42,321,2026}` thì có `cross-test/<bộ>/report.md`; `cross-test/summary.md` gộp các bộ và áp tiêu chí ghi sẵn trong
   `ffd/cross_report.py` (không sửa tiêu chí sau khi xem kết quả). Run đã chấm được bỏ qua, chấm lại thì thêm `--force`.
   Trên Colab dùng `notebooks/colab_eval_cross.ipynb`.

Mỗi epoch in một dòng (stderr). Sau eval in bảng `dataset, n_frames, ACC, AUC, PREC, RECALL, F1, AUC_video`.
`--no-progress` (mọi lệnh, đặt sau tên lệnh) tắt thanh tiến trình. `eval` mà đã có `result.json` thì phải thêm `--force`.

## Thư mục run `<ckpt_root>/<run_name>`

- `run_info.json`: config đầy đủ, `config_hash`, `model_commit`, phiên bản thư viện, GPU, sha256 dữ liệu,
  `compile`, `eval_batch_size`; `aug_stats` (arm `raw_rep`, `raw_rep_filt`), `arm_constants` (`raw_rep_filt`).
- `train_log.csv`: mỗi epoch một dòng. Cột: `epoch, step, train_loss, lr, val_auc_frame, val_bce, val_acc,
  val_precision, val_recall, val_f1, frac_real, frac_rep, frac_jpeg, seconds, data_seconds, val_seconds`. Chỉ số val
  dùng ngưỡng logit >= 0, chỉ để theo dõi. `frac_jpeg` để trống khi `strong_aug`.
- `last.pt` (để resume), `best.pt` (epoch tốt nhất).
- `done.flag`: `epochs_run`, `best_epoch`, `stopped_early`, `total_steps`.
- `scores_<dataset>.parquet` (logit từng frame), `result.json`, `result.md`, `result_calib.json` (Arm 5).

`result.json`:
- `arm`, `config` (model, commit, lr, LoRA, `peft`, các khóa Arm 1–4, sha256 dữ liệu), `best_epoch`, `epochs_run`,
  `stopped_early`, `total_steps`, `aug_stats` (trừ arm `raw`).
- Mỗi dataset (`val`, `ffpp_test`, `celebdf`): `auc` (frame, lớp dương = fake), `auc_ci95` (bootstrap 2000, seed 0),
  `acc`, `f1`, `recall`, `precision`, `confusion_matrix` (ngưỡng xác suất 0.5), `n_frames`, `n_videos`,
  `n_videos_dropped`, `auc_video`. `ffpp_test` thêm `auc_per_method`. Thiếu Celeb-DF thì `{"skipped": ...}`.

## Ghi chú exploratory

Mỗi arm chạy 1 run (seed 0), không pre-register. Đây là quyết định có chủ ý của chủ đề tài (ngoại lệ với nguyên tắc
4, 5 của project), nên kết quả chỉ dùng để định hướng, không dùng làm claim. Chống leakage: epoch tốt nhất, T và τ*
chỉ chọn trên FF++ val; FF++ test và Celeb-DF chỉ được đọc khi eval `best.pt`. **Không chỉnh gì sau khi xem test.**
