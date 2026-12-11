"""Stage 1: Specialist–Generalist Alignment (`raw_rep_filt` đóng băng + `ForensicProjector` + Qwen3-VL/Qwen3.5 LoRA).

Gồm 2 pha liền mạch trong cùng vòng train:
- Pha 1a (Direct Binary Alignment): BCE(z_Yes - z_No, y_soft) + `s1_vocab_ce_weight` * CE_vocab,
  với batch cân bằng `real : fake : rep = 2 : 1 : 1` và `rep_label = 0.9` (kế thừa Arm 1).
  Early stopping theo val AUC; checkpoint tốt nhất lưu ở `best_1a/`.
- Pha 1b (`s1_format_warmup_steps` bước optimizer, chạy SAU pha 1a, khởi tạo từ `best_1a/`): loss pha 1a + Format/
  Region Warm-up SFT **chỉ trên mẫu có ground-truth vùng chính xác** (`label == 0` hoặc `source == "rep"`) để dạy cú
  pháp 3 thẻ `<think><regions><answer>` mà không bịa vùng cho FF++ fake gốc. Kết quả lưu ở `best/` (Stage 2 và eval
  nạp thư mục này), nên checkpoint dùng tiếp luôn đã qua warm-up.
  (Trước 10/12/2026 warm-up nằm trong 250 bước cuối của pha 1a và `best/` chọn theo AUC có thể rơi vào epoch chưa
  warm-up -> Stage 2 gần như mọi rollout sai format.)

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật.
"""
from __future__ import annotations

import contextlib
import csv
import dataclasses
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ffd import progress, stats
from ffd.data.ffpp import data_hashes, frames
from ffd.guards import allow_read
from ffd.io_utils import write_json_atomic
from .config import MLLMConfig, mllm_config_hash
from .data import BalancedVideoBatchSampler, Stage1Dataset, build_warmup_target
from .eval_mllm import ece_score, score_frames_direct, threshold_extended
from .model import CompFFDMLLM, RATIONALE_PROMPTS, load_tokenizer

LOG_COLS = ["epoch", "opt_step", "train_loss", "direct_bce", "format_ce", "lr_proj", "lr_lora",
            "val_auc_frame", "val_bce", "val_ece", "val_bacc", "seconds"]


def _autocast(device):
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _bce_np(logit: np.ndarray, y: np.ndarray) -> float:
    z, y = logit.astype(np.float64), y.astype(np.float64)
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def _strided_val(val_df: pd.DataFrame, max_frames: int | None) -> pd.DataFrame:
    if max_frames is None or len(val_df) <= max_frames:
        return val_df
    # Giữ cân bằng mọi video bằng cắt đều theo bước
    step = max(1, len(val_df) // int(max_frames))
    sub = val_df.iloc[::step].reset_index(drop=True)
    if sub["label"].nunique() < 2:
        return val_df
    return sub


def _append_csv(path: Path, row: dict, cols: list[str]) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="", extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


_RUN_FILE_GLOBS = ("train_log.csv", "done.flag", "run_info.json", "result_mllm.md", "result_mllm.json",
                   "scores_*.parquet", "rationales_*.jsonl")
_RUN_DIRS = ("best", "best_1a", "last", "last_1a")


def _run_artifacts(run_dir: Path) -> list[Path]:
    out: list[Path] = []
    for pat in _RUN_FILE_GLOBS:
        out += sorted(run_dir.glob(pat))
    out += [run_dir / d for d in _RUN_DIRS if (run_dir / d).exists()]
    return out


def prepare_mllm_run_dir(run_dir: Path, *, force: bool, stage_name: str) -> Path:
    """Chuẩn bị thư mục run MLLM.

    - Đã có `done.flag` mà không `force` -> FileExistsError.
    - Có artifact của run dở (crash giữa chừng) mà không `force` -> FileExistsError (không nối tiếp log bẩn).
    - `force=True` -> xóa mọi artifact đã biết (log, flag, checkpoint, scores, result) trước khi chạy lại, để run
      mới hỏng giữa chừng không để lại `best/` hay `done.flag` của run cũ. File lạ khác được giữ nguyên."""
    run_dir = Path(run_dir)
    arts = _run_artifacts(run_dir) if run_dir.exists() else []
    if arts and not force:
        if (run_dir / "done.flag").exists():
            raise FileExistsError(f"Run {stage_name} đã hoàn tất: {run_dir}; dùng --force để chạy lại")
        raise FileExistsError(
            f"Thư mục run {stage_name} có artifact của run dở ({', '.join(a.name for a in arts[:5])}...): {run_dir}; "
            f"dùng --force để xóa và chạy lại"
        )
    for a in arts:
        if a.is_dir():
            shutil.rmtree(a)
        else:
            a.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_run_info(run_dir: Path, cfg: MLLMConfig, model: CompFFDMLLM, aug_stats: dict) -> None:
    n_train = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    info = {
        "stage": "stage1_alignment",
        "config": json.loads(json.dumps(dataclasses.asdict(cfg), default=str)),
        "config_hash": mllm_config_hash(cfg),
        "run_name": cfg.run_name,
        "vlm_family": model.adapter.family,
        "vlm_commit": model.vlm_commit,
        "specialist_provenance": model.specialist.provenance if model.specialist is not None else {},
        "n_trainable": n_train,
        "aug_stats": aug_stats,
        "data_hashes": data_hashes(cfg.data_root, "manifest_aug"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    write_json_atomic(info, run_dir / "run_info.json")


def train_stage1(
    cfg: MLLMConfig,
    *,
    force: bool = False,
    allow_cpu: bool = False,
    device=None,
    model: CompFFDMLLM | None = None,
    max_opt_steps: int | None = None,
) -> Path:
    """Chạy Stage 1 Alignment; trả thư mục run `<ckpt_root>/<run_name>`."""
    has_cuda = torch.cuda.is_available()
    if not has_cuda and not allow_cpu:
        raise RuntimeError("train_stage1 cần CUDA (đặt allow_cpu=True chỉ để chạy unit test).")
    dev = torch.device(device or ("cuda" if has_cuda else "cpu"))

    run_dir = prepare_mllm_run_dir(Path(cfg.ckpt_root) / cfg.run_name, force=force, stage_name="Stage 1")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    if model is None:
        tok = load_tokenizer(cfg)
        model = CompFFDMLLM(cfg, tokenizer=tok, device=dev)

    ds = Stage1Dataset(
        cfg.data_root, seed=cfg.seed, rep_label=cfg.rep_label, strong_aug=cfg.strong_aug,
        p_jpeg=cfg.p_jpeg, jpeg_q=cfg.jpeg_q, use_rep=True,
    )
    sampler = BalancedVideoBatchSampler(ds.items, cfg.batch_size, cfg.frames_per_video, cfg.seed)

    allow_read("train", "ffpp_val")
    val_df = _strided_val(frames(cfg.data_root, "ffpp", "val"), cfg.val_max_frames)

    _write_run_info(run_dir, cfg, model, ds.aug_stats)

    steps_per_epoch = max(1, math.ceil(len(sampler) / cfg.grad_accum))
    total_opt_steps = cfg.s1_epochs * steps_per_epoch
    if max_opt_steps is not None:
        total_opt_steps = min(total_opt_steps, int(max_opt_steps))

    def _sched_for(n_steps: int):
        from transformers import get_cosine_schedule_with_warmup

        # Nhóm tham số mới cho mỗi pha (không dùng lại dict đã bị scheduler pha trước sửa `lr`)
        opt_ = torch.optim.AdamW(
            model.trainable_param_groups(cfg.lr_proj, cfg.lr_lora, cfg.weight_decay), fused=False)
        sch_ = get_cosine_schedule_with_warmup(opt_, int(cfg.warmup_frac * n_steps), max(1, n_steps))
        return opt_, sch_

    param_groups = model.trainable_param_groups(cfg.lr_proj, cfg.lr_lora, cfg.weight_decay)
    trainable_params = [p for g in param_groups for p in g["params"]]

    loader_kw = {
        "num_workers": int(cfg.num_workers),
        "pin_memory": (dev.type == "cuda"),
    }

    def _micro_step(batch, step_for_prompt: int, with_format: bool, scale: float):
        """Forward + backward một micro-batch. Phần Direct (BCE + CE vocab) và phần Format/Region SFT backward RIÊNG
        để không giữ đồng thời 2 đồ thị activation (gradient cộng dồn giống hệt backward của tổng)."""
        x = batch["image"].to(dev, non_blocking=True)
        y_soft = batch["target"].to(device=dev, dtype=torch.float32, non_blocking=True)
        y_hard = batch["label"].to(device=dev, dtype=torch.long, non_blocking=True)
        with _autocast(dev):
            out = model.forward_direct_logit(x)
            bce = F.binary_cross_entropy_with_logits(out["logit"], y_soft)
            vocab_tgt = torch.where(y_hard == 1, model.yes_id, model.no_id)
            ce_vocab = F.cross_entropy(out["last_logits"], vocab_tgt)
            loss_d = bce + float(cfg.s1_vocab_ce_weight) * ce_vocab
        if not torch.isfinite(loss_d):
            raise FloatingPointError("Stage 1 loss Direct không hữu hạn")
        (loss_d * scale).backward()
        loss_val, bce_val, fmt_val = float(loss_d.detach().item()), float(bce.detach().item()), 0.0
        del out, loss_d

        if with_format:
            keep_idx = [
                i for i, (lb, src) in enumerate(zip(batch["label"].tolist(), batch["source"]))
                if int(lb) == 0 or src == "rep"
            ]
            if keep_idx:
                x_sub = x[keep_idx]
                p_sub = [RATIONALE_PROMPTS[(step_for_prompt + i) % len(RATIONALE_PROMPTS)]
                         for i in range(len(keep_idx))]
                t_sub = [
                    build_warmup_target(
                        int(batch["label"][k]), batch["source"][k], batch["regions"][k],
                        batch["method"][k], float(batch["de_vis"][k]),
                    )
                    for k in keep_idx
                ]
                with _autocast(dev):
                    fmt_loss = model.forward_sft_loss(x_sub, p_sub, t_sub)
                if not torch.isfinite(fmt_loss):
                    raise FloatingPointError("Stage 1 loss Format không hữu hạn")
                (float(cfg.s1_format_loss_weight) * fmt_loss * scale).backward()
                fmt_val = float(fmt_loss.detach().item())
                loss_val += float(cfg.s1_format_loss_weight) * fmt_val
        return loss_val, bce_val, fmt_val

    def _run_pass(epoch_tag: int, desc: str, opt, sched, step0: int, step_limit: int | None, with_format: bool):
        """Một lượt qua loader (một epoch của sampler). Dừng sớm khi đạt `step_limit` bước optimizer."""
        ds.set_epoch(epoch_tag)
        sampler.set_epoch(epoch_tag)
        loader = torch.utils.data.DataLoader(ds, batch_sampler=sampler, **loader_kw)
        n_mb = len(sampler)
        model.train()
        opt.zero_grad(set_to_none=True)
        acc = {"loss": 0.0, "bce": 0.0, "fmt": 0.0, "n": 0}
        accum_cnt, step = 0, step0
        pb = progress.bar(loader, total=n_mb, desc=desc, unit="mb")
        for bi, batch in enumerate(pb):
            # Cửa sổ tích lũy cuối epoch có thể ngắn hơn grad_accum: chia theo kích thước thực của cửa sổ
            win_start = (bi // cfg.grad_accum) * cfg.grad_accum
            win_size = min(cfg.grad_accum, n_mb - win_start)
            try:
                loss_v, bce_v, fmt_v = _micro_step(batch, step, with_format, 1.0 / win_size)
            except FloatingPointError as e:
                pb.close()
                raise FloatingPointError(f"{e} ({desc}) micro-batch {bi}") from e
            acc["loss"] += loss_v
            acc["bce"] += bce_v
            acc["fmt"] += fmt_v
            acc["n"] += 1
            accum_cnt += 1
            is_last_mb = (bi == n_mb - 1)
            if accum_cnt >= cfg.grad_accum or is_last_mb:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                accum_cnt = 0
                pb.set_postfix(loss=f"{acc['loss'] / acc['n']:.4f}", step=step, refresh=False)
                if step_limit is not None and step >= step_limit:
                    break
        pb.close()
        return step, acc

    def _validate():
        val_logits = score_frames_direct(model, val_df, cfg.eval_batch_size, dev, cfg.num_workers, desc="s1 val")
        vy = val_df["label"].to_numpy(int)
        return {
            "val_auc_frame": float(stats.auc(vy, val_logits)) if len(np.unique(vy)) == 2 else 0.5,
            "val_bce": _bce_np(val_logits, vy),
            "val_ece": ece_score(vy, 1.0 / (1.0 + np.exp(-np.clip(val_logits, -40, 40)))),
            "val_bacc": threshold_extended(vy, val_logits, thresh=0.0)["bacc"],
        }

    def _log(epoch_label, step, acc, v, t0, lrs):
        _append_csv(run_dir / "train_log.csv", {
            "epoch": epoch_label, "opt_step": step,
            "train_loss": acc["loss"] / max(1, acc["n"]), "direct_bce": acc["bce"] / max(1, acc["n"]),
            "format_ce": acc["fmt"] / max(1, acc["n"]),
            "lr_proj": lrs[0], "lr_lora": lrs[-1],
            **v, "seconds": time.perf_counter() - t0,
        }, LOG_COLS)

    # ---------------- Pha 1a: Direct Binary Alignment (early stopping theo val AUC) ----------------
    opt, sched = _sched_for(total_opt_steps)
    best: dict | None = None
    bad_epochs = 0
    opt_step = 0
    done_early = False

    for epoch in range(1, cfg.s1_epochs + 1):
        if bad_epochs >= cfg.patience or (max_opt_steps is not None and opt_step >= max_opt_steps):
            break
        t0 = time.perf_counter()
        opt_step, acc = _run_pass(epoch, f"s1a {cfg.run_name} e{epoch}/{cfg.s1_epochs}", opt, sched,
                                  opt_step, max_opt_steps, with_format=False)
        v = _validate()
        val_auc = v["val_auc_frame"]
        improved = best is None or (val_auc > best["val_auc_frame"] + 1e-4)
        better = improved or (best is not None and abs(val_auc - best["val_auc_frame"]) <= 1e-4
                              and v["val_bce"] < best["val_bce"])
        if better:
            best = {"epoch": epoch, "opt_step": opt_step, **v}
            model.save_trainable(run_dir / "best_1a")
        bad_epochs = 0 if improved else bad_epochs + 1
        model.save_trainable(run_dir / "last_1a")
        _log(epoch, opt_step, acc, v, t0, sched.get_last_lr())
        print(
            f"[s1a {cfg.run_name}] epoch {epoch} step {opt_step}: loss {acc['loss'] / max(1, acc['n']):.4f} | "
            f"val AUC {val_auc:.4f} BCE {v['val_bce']:.4f} ECE {v['val_ece']:.4f} bACC {v['val_bacc']:.4f} | "
            f"bad {bad_epochs}/{cfg.patience}",
            file=sys.stderr, flush=True,
        )
        if bad_epochs >= cfg.patience:
            done_early = True

    # ---------------- Pha 1b: Format/Region warm-up, khởi tạo từ best_1a ----------------
    if best is not None:
        model.load_trainable(run_dir / "best_1a")
    n_1b = int(cfg.s1_format_warmup_steps)
    best_1b: dict | None = None
    if n_1b > 0:
        t0 = time.perf_counter()
        opt, sched = _sched_for(n_1b)
        step_1b, pass_i = 0, 0
        acc_tot = {"loss": 0.0, "bce": 0.0, "fmt": 0.0, "n": 0}
        while step_1b < n_1b:
            pass_i += 1
            step_1b, acc = _run_pass(cfg.s1_epochs + pass_i, f"s1b {cfg.run_name} pass{pass_i}", opt, sched,
                                     step_1b, n_1b, with_format=True)
            for k in acc_tot:
                acc_tot[k] += acc[k]
        v = _validate()
        best_1b = {"opt_steps": step_1b, **v}
        _log("1b", opt_step + step_1b, acc_tot, v, t0, sched.get_last_lr())
        print(
            f"[s1b {cfg.run_name}] {step_1b} step: format_ce {acc_tot['fmt'] / max(1, acc_tot['n']):.4f} | "
            f"val AUC {v['val_auc_frame']:.4f} (1a best {best['val_auc_frame'] if best else float('nan'):.4f})",
            file=sys.stderr, flush=True,
        )
    model.save_trainable(run_dir / "best")
    model.save_trainable(run_dir / "last")

    write_json_atomic({
        "stage": "stage1_alignment",
        "opt_steps": opt_step,
        "best_1a": best,
        "phase_1b": best_1b,
        "best_dir": "best (= best_1a + pha 1b format warm-up)",
        "stopped_early": done_early,
    }, run_dir / "done.flag")
    return run_dir
