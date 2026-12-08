"""Đo tốc độ train/val của backbone thật trên GPU, so eager với torch.compile, để chọn `compile` và `eval_batch_size`.

Ảnh vào là tensor ngẫu nhiên cố định trên GPU (không đọc dữ liệu: log train ViT-L cho thấy DataLoader không phải nút
cổ chai, `data_seconds` ~2 s/epoch so với ~2560 s). Bước train giống `train.train` ở phần forward + loss head +
backward + clip grad + AdamW (bf16 autocast); không có Patch Stress hay loss mask.

Mỗi biến thể dựng model mới cùng seed, chạy `warmup` bước (compile biên dịch ở đây), rồi đo `steps` bước có đồng bộ
CUDA. Đúng đắn: logit bước đầu và loss sau warmup của compile được so với eager (cùng đầu vào, cùng khởi tạo).
Val: ảnh/giây khi chấm (eval, no_grad) ở các batch size đề xuất; OOM thì ghi null.
Ghi `<ckpt_root>/bench/bench.json` (+ `profile_eager.txt` nếu --profile).
Trạng thái: chưa chạy thử trên GPU.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch

from .backbone import cast_frozen_bf16
from .config import TrainConfig
from .heads.binary import _ORIG_BINARY_LOSS
from .io_utils import write_json_atomic
from .model import Detector
from .train import _autocast, build_param_groups, compile_trunk, enable_cuda_fast_paths


def _make_model(cfg: TrainConfig, device, compiled: bool):
    enable_cuda_fast_paths(device)
    torch.manual_seed(cfg.seed)
    model = Detector(cfg).to(device)
    if torch.device(device).type == "cuda":
        cast_frozen_bf16(model)
    if compiled:
        compile_trunk(model, device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(build_param_groups(model, cfg), lr=cfg.lr, weight_decay=cfg.weight_decay,
                            fused=(torch.device(device).type == "cuda"))
    return model, params, opt


def _step(model, params, opt, x, y, device):
    with _autocast(device):
        pred = model(x)
        loss = model.head.compute_loss(pred, {"L0": y}) if type(model.head).loss is _ORIG_BINARY_LOSS else model.head.loss(pred, {"L0": y})[0]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss.detach()


def _train_variant(cfg, device, compiled, x, y, warmup, steps, profile_path=None) -> dict:
    model, params, opt = _make_model(cfg, device, compiled)
    model.train()
    with torch.no_grad(), _autocast(device):
        logit0 = model(x)["logit"].float().cpu()  # train mode, trước bước tối ưu đầu (compile biên dịch ở đây)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(warmup):
        loss = _step(model, params, opt, x, y, device)
    torch.cuda.synchronize()
    warm_s = time.perf_counter() - t
    loss_after_warmup = float(loss)
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    for _ in range(steps):
        _step(model, params, opt, x, y, device)
    torch.cuda.synchronize()
    sec = (time.perf_counter() - t) / steps
    if profile_path is not None:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                _step(model, params, opt, x, y, device)
            torch.cuda.synchronize()
        Path(profile_path).write_text(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30),
                                      encoding="utf-8")
    out = {"sec_per_step": sec, "img_per_s": x.shape[0] / sec, "warmup_seconds": warm_s,
           "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30, "loss_after_warmup": loss_after_warmup}
    return out, logit0, model


@torch.inference_mode()
def _eval_throughput(model, device, bs: int, n_batches: int) -> float | None:
    model.eval()
    try:
        x = torch.rand(bs, 3, 224, 224, generator=torch.Generator().manual_seed(1)).to(device)
        for _ in range(2):  # warmup (+ biên dịch đồ thị eval nếu compile)
            with _autocast(device):
                model(x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = []
        for _ in range(n_batches):
            with _autocast(device):
                out.append(model(x)["logit"].detach().float())
        torch.cat(out).cpu()
        torch.cuda.synchronize()
        return bs * n_batches / (time.perf_counter() - t)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None
    finally:
        model.train()


def bench(cfg: TrainConfig, steps: int = 30, warmup: int = 5, variants=("eager", "compile"),
          eval_sizes=None, profile: bool = False) -> Path:
    if steps < 1 or warmup < 1:
        raise ValueError(f"steps, warmup phải >= 1, nhận {steps}, {warmup}")
    if not torch.cuda.is_available():
        raise RuntimeError("bench cần CUDA (backbone thật).")
    device = torch.device("cuda")
    out_dir = Path(cfg.ckpt_root) / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    bs = cfg.batch_size
    g = torch.Generator().manual_seed(0)
    x = torch.rand(bs, 3, 224, 224, generator=g).to(device)
    y = (torch.rand(bs, generator=g) < 0.5).float().to(device)
    eval_sizes = sorted(set(eval_sizes or (bs, 2 * bs, 4 * bs)))

    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "model_name": cfg.model_name,
           "peft": cfg.peft, "batch_size": bs, "steps": steps, "warmup": warmup, "variants": {}}
    ref_logit, ref_loss = None, None
    for v in variants:
        prof = out_dir / f"profile_{v}.txt" if profile else None
        try:
            r, logit0, model = _train_variant(cfg, device, v == "compile", x, y, warmup, steps, prof)
        except RuntimeError as e:  # thiếu triton, lỗi biên dịch: ghi lại, đo tiếp biến thể khác
            res["variants"][v] = {"error": str(e)[:500]}
            torch.cuda.empty_cache()
            continue
        if ref_logit is None:
            ref_logit, ref_loss = logit0, r["loss_after_warmup"]
        else:
            r["max_abs_diff_logit0_vs_first"] = float((logit0 - ref_logit).abs().max())
            r["abs_diff_loss_after_warmup_vs_first"] = abs(r["loss_after_warmup"] - ref_loss)
        r["eval_img_per_s"] = {str(b): _eval_throughput(model, device, b, n_batches=10) for b in eval_sizes}
        res["variants"][v] = r
        del model
        torch.cuda.empty_cache()
    ok = {k: v for k, v in res["variants"].items() if "sec_per_step" in v}
    if "eager" in ok:
        for k, v in ok.items():
            v["speedup_vs_eager"] = ok["eager"]["sec_per_step"] / v["sec_per_step"]
    p = out_dir / "bench.json"
    write_json_atomic(res, p)
    return p
