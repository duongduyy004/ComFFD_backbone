"""Stage 1: Specialist–Generalist Alignment + Direct Multi-Part Probing (`detector/mllm`).

Quy trình v2:
- Pha 1w (`projector_warmup_steps`, mặc định 150 bước đầu): đóng băng mọi LoRA, chỉ warm-up `ForensicProjector`
  để tránh gradient khởi tạo ngẫu nhiên làm nhiễu nhánh LoRA.
- Pha 1 (`s1_epochs` epoch, `frames_per_video = 12`): mở đồng bộ `ForensicProjector` (`lr_proj`) + LLM LoRA
  `"det"` (`lr_lora`) + Vision LoRA `K` block cuối (`lr_vision_lora`).
  Loss = Global BCE (+ `s1_vocab_ce_weight` * CE_vocab)
       + `s1_part_loss_weight` * Weighted Part BCE cân bằng dương/âm nội bộ `rep` trên `{real, rep}`
       + `s1_mil_loss_weight` * MIL Max-Part BCE trên `raw fake` FF++.
- Dùng `backward_direct_parts_detached` (detached leaves tại `H_spec` và `mm_encoder_outputs`) để peak VRAM chỉ
  bằng 1 truy vấn mà gradient vẫn chính xác 100%.
- Bỏ hẳn Pha 1b text khỏi Stage 1 (`s1_format_warmup_steps = 0`); sau Stage 1, adapter `"det"` + `Projector` +
  `Vision LoRA` được đóng băng ở Stage 2 để bảo toàn Detection AUC & Part-bACC.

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
from .data import (
    BalancedVideoBatchSampler,
    CounterfactualPairDataset,
    Stage1Dataset,
    build_warmup_target,
    compute_intra_rep_part_weights,
)
from .eval_mllm import ece_score, evaluate_part_probing, score_frames_direct, threshold_extended
from .model import CompFFDMLLM, RATIONALE_PROMPTS, load_tokenizer

LOG_COLS = [
    "epoch", "opt_step", "train_loss", "direct_bce", "part_bce", "mil_bce", "format_ce",
    "lr_proj", "lr_lora", "lr_vis_lora",
    "val_auc_frame", "val_auc_max_part", "val_bce", "val_ece", "val_bacc",
    "val_part_auc_rep", "val_part_bacc_rep", "seconds",
]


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


_RUN_FILE_GLOBS = ("train_log.csv", "done.flag", "run_info.json", "result_mllm*.md", "result_mllm*.json",
                   "scores_*.parquet", "rationales_*.jsonl")
_RUN_DIRS = ("best", "best_1a", "last", "last_1a", "after_2a")


def _run_artifacts(run_dir: Path) -> list[Path]:
    out: list[Path] = []
    for pat in _RUN_FILE_GLOBS:
        out += sorted(run_dir.glob(pat))
    out += [run_dir / d for d in _RUN_DIRS if (run_dir / d).exists()]
    return out


def prepare_mllm_run_dir(run_dir: Path, *, force: bool, stage_name: str) -> Path:
    """Chuẩn bị thư mục run MLLM; chặn nối tiếp run dở/đã xong trừ khi `force=True`."""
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


def _write_run_info(
    run_dir: Path,
    cfg: MLLMConfig,
    model: CompFFDMLLM,
    aug_stats: dict,
    w_pos: torch.Tensor,
    w_neg: torch.Tensor,
    w_real: float,
) -> None:
    n_train = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    info = {
        "stage": "stage1_alignment_v2",
        "config": json.loads(json.dumps(dataclasses.asdict(cfg), default=str)),
        "config_hash": mllm_config_hash(cfg),
        "run_name": cfg.run_name,
        "vlm_family": model.adapter.family,
        "vlm_commit": model.vlm_commit,
        "fusion_mode": model.fusion_mode,
        "vlm_image_size": getattr(model.adapter, "img_size", None),
        "has_vision_lora": model.has_vision_lora,
        "specialist_provenance": model.specialist.provenance if model.specialist is not None else {},
        "intra_rep_part_weights": {
            "w_pos": [round(float(v), 4) for v in w_pos.tolist()],
            "w_neg": [round(float(v), 4) for v in w_neg.tolist()],
            "w_real": round(float(w_real), 4),
        },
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
    """Chạy Stage 1 v2 (Projector warm-up + Joint FS-SFT Direct & Part-Probing); trả thư mục run."""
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
    model.set_active_adapter("det")

    vlm_sz = (
        getattr(model.adapter, "img_size", None)
        if (cfg.vlm_native_resize and model.adapter.has_vision)
        else None
    )
    ds = Stage1Dataset(
        cfg.data_root, seed=cfg.seed, rep_label=cfg.rep_label, strong_aug=cfg.strong_aug,
        p_jpeg=cfg.p_jpeg, jpeg_q=cfg.jpeg_q, use_rep=True, vlm_image_size=vlm_sz,
    )
    sampler = BalancedVideoBatchSampler(ds.items, cfg.batch_size, cfg.frames_per_video, cfg.seed)
    q = sampler.quota
    mil_frac = float(q.get("fake", 0.25))
    part_frac = max(1.0 - mil_frac, 1e-6)
    real_share = float(q.get("real", 0.5)) / max(float(q.get("real", 0.5)) + float(q.get("rep", 0.0)), 1e-6)
    w_pos, w_neg, w_real = compute_intra_rep_part_weights(ds.items, cfg.s1_part_weight_clip, real_share=real_share)
    w_pos_d = w_pos.to(dev)
    w_neg_d = w_neg.to(dev)

    allow_read("train", "ffpp_val")
    val_df = _strided_val(frames(cfg.data_root, "ffpp", "val"), cfg.val_max_frames)

    val_pair_ds = None
    if (Path(cfg.data_root) / "ffpp" / "manifest_aug_val.parquet").exists():
        val_pair_ds = CounterfactualPairDataset(
            cfg.data_root, seed=cfg.seed, stage="eval", guard_stage="train", raw_split="val",
            aug_manifest="manifest_aug_val", filter_rep=False, vlm_image_size=vlm_sz,
        )

    _write_run_info(run_dir, cfg, model, ds.aug_stats, w_pos, w_neg, w_real)

    steps_per_epoch = max(1, math.ceil(len(sampler) / cfg.grad_accum))
    total_opt_steps = cfg.s1_epochs * steps_per_epoch
    if max_opt_steps is not None:
        total_opt_steps = min(total_opt_steps, int(max_opt_steps))

    def _sched_for(n_steps: int, *, projector_only: bool = False):
        from transformers import get_cosine_schedule_with_warmup

        groups = model.trainable_param_groups(
            cfg.lr_proj, cfg.lr_lora, cfg.weight_decay,
            lr_vision_lora=cfg.lr_vision_lora, projector_only=projector_only,
        )
        opt_ = torch.optim.AdamW(groups, fused=False)
        sch_ = get_cosine_schedule_with_warmup(opt_, int(cfg.warmup_frac * n_steps), max(1, n_steps))
        params_ = [p for g in groups for p in g["params"]]
        return opt_, sch_, params_

    loader_kw = {
        "num_workers": int(cfg.num_workers),
        "pin_memory": (dev.type == "cuda"),
    }

    def _micro_step(batch, step_for_prompt: int, with_format: bool, scale: float, mb_idx: int = 0):
        x = batch["image"].to(dev, non_blocking=True)
        x_vlm = batch["vlm_image"].to(dev, non_blocking=True) if "vlm_image" in batch else None
        y_soft = batch["target"].to(device=dev, dtype=torch.float32, non_blocking=True)
        y_hard = batch["label"].to(device=dev, dtype=torch.long, non_blocking=True)
        part_t = batch["part_targets"].to(device=dev, dtype=torch.float32, non_blocking=True)
        has_pgt = batch["has_part_gt"].to(device=dev, dtype=torch.bool, non_blocking=True)
        is_rep = (
            batch["is_rep"].to(device=dev, dtype=torch.bool, non_blocking=True)
            if "is_rep" in batch
            else torch.tensor([s == "rep" for s in batch["source"]], device=dev, dtype=torch.bool)
        )

        if cfg.use_part_probing:
            with _autocast(dev):
                res = model.backward_direct_parts_detached(
                    x, y_soft, y_hard, part_t, has_pgt, w_pos_d, w_neg_d,
                    is_rep=is_rep, w_real=w_real, part_frac=part_frac, mil_frac=mil_frac,
                    x_vlm=x_vlm, loss_scale=scale,
                    host_has_part_gt=batch["has_part_gt"], host_y_hard=batch["label"], defer_sync=True,
                )
            fin_window.append(res["finite"])
            loss_val = res["loss"]
            bce_val = res["direct_bce"]
            part_val = res["part_bce"]
            mil_val = res["mil_bce"]
            n_part, n_mil = res["n_part"], res["n_mil"]
        else:
            with _autocast(dev):
                out = model.forward_direct_logit(x, x_vlm=x_vlm)
                bce = F.binary_cross_entropy_with_logits(out["logit"], y_soft)
                vocab_tgt = torch.where(y_hard == 1, model.yes_id, model.no_id)
                ce_vocab = F.cross_entropy(out["last_logits"], vocab_tgt)
                loss_d = bce + float(cfg.s1_vocab_ce_weight) * ce_vocab
            if not torch.isfinite(loss_d):
                raise FloatingPointError("Stage 1 loss Direct không hữu hạn")
            (loss_d * scale).backward()
            loss_val, bce_val, part_val, mil_val = float(loss_d.detach().item()), float(bce.detach().item()), 0.0, 0.0
            n_part, n_mil = 0, 0
            del out, loss_d

        fmt_val = 0.0
        if with_format:
            keep_idx = [
                i for i, (lb, src) in enumerate(zip(batch["label"].tolist(), batch["source"]))
                if int(lb) == 0 or src == "rep"
            ]
            if keep_idx:
                x_sub = x[keep_idx]
                xv_sub = x_vlm[keep_idx] if x_vlm is not None else None
                p_sub = [RATIONALE_PROMPTS[(step_for_prompt + i) % len(RATIONALE_PROMPTS)]
                         for i in range(len(keep_idx))]
                t_sub = [
                    build_warmup_target(
                        int(batch["label"][k]), batch["source"][k], batch["regions"][k],
                        batch["method"][k], float(batch["de_vis"][k]),
                        template=cfg.s1_warmup_template,
                        variant=(int(cfg.seed) * 1_000_003 + int(mb_idx)) * 1009 + int(k),
                    )
                    for k in keep_idx
                ]
                with _autocast(dev):
                    fmt_loss = model.forward_sft_loss(x_sub, p_sub, t_sub, x_vlm=xv_sub)
                if not torch.isfinite(fmt_loss):
                    raise FloatingPointError("Stage 1 loss Format không hữu hạn")
                (float(cfg.s1_format_loss_weight) * fmt_loss * scale).backward()
                fmt_val = float(fmt_loss.detach().item())
                loss_val += float(cfg.s1_format_loss_weight) * fmt_val
        return loss_val, bce_val, part_val, mil_val, fmt_val, n_part, n_mil

    fin_window: list[torch.Tensor] = []  # cờ hữu hạn (tensor GPU) của các micro-batch trong cửa sổ tích lũy

    def _run_pass(epoch_tag: int, desc: str, opt, sched, tparams, step0: int, step_limit: int | None, with_format: bool):
        ds.set_epoch(epoch_tag)
        sampler.set_epoch(epoch_tag)
        loader = torch.utils.data.DataLoader(ds, batch_sampler=sampler, **loader_kw)
        n_mb = len(sampler)
        model.train()
        opt.zero_grad(set_to_none=True)
        acc = {"loss": 0.0, "bce": 0.0, "part": 0.0, "mil": 0.0, "fmt": 0.0, "n": 0, "part_n": 0, "mil_n": 0}
        accum_cnt, step = 0, step0
        pb = progress.bar(loader, total=n_mb, desc=desc, unit="mb")
        for bi, batch in enumerate(pb):
            win_start = (bi // cfg.grad_accum) * cfg.grad_accum
            win_size = min(cfg.grad_accum, n_mb - win_start)
            try:
                lv, bv, pv, mv, fv, npart, nmil = _micro_step(batch, step, with_format, 1.0 / win_size,
                                                              mb_idx=epoch_tag * 1_000_000 + bi)
            except FloatingPointError as e:
                pb.close()
                raise FloatingPointError(f"{e} ({desc}) micro-batch {bi}") from e
            acc["loss"] += lv
            acc["bce"] += bv
            acc["part"] += pv * npart   # BCE trung bình thật, trọng số theo số mẫu có mặt
            acc["mil"] += mv * nmil
            acc["part_n"] += npart
            acc["mil_n"] += nmil
            acc["fmt"] += fv
            acc["n"] += 1
            accum_cnt += 1
            is_last_mb = (bi == n_mb - 1)
            if accum_cnt >= cfg.grad_accum or is_last_mb:
                # Kiểm hữu hạn gộp 1 lần/bước (thay vì sync từng truy vấn); vẫn chặn trước opt.step()
                if fin_window:
                    ok = bool(torch.stack(fin_window).all())
                    fin_window.clear()
                    if not ok:
                        pb.close()
                        raise FloatingPointError(
                            f"Stage 1 loss không hữu hạn ({desc}) trong micro-batch {win_start}..{bi}"
                        )
                torch.nn.utils.clip_grad_norm_(tparams, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                accum_cnt = 0
                pb.set_postfix(loss=f"{acc['loss'] / acc['n']:.4f}", step=step, refresh=False)
                if step_limit is not None and step >= step_limit:
                    break
        pb.close()
        fin_window.clear()
        acc = {k: (float(v) if torch.is_tensor(v) else v) for k, v in acc.items()}
        return step, acc

    def _validate() -> dict:
        sc = score_frames_direct(
            model, val_df, cfg.eval_batch_size, dev, cfg.num_workers,
            desc="s1 val", return_parts=cfg.use_part_probing,
        )
        vy = val_df["label"].to_numpy(int)
        if isinstance(sc, dict):
            val_logits = sc["logit"]
            val_max_part = sc["logit_max_part"]
            auc_mp = float(stats.auc(vy, val_max_part)) if len(np.unique(vy)) == 2 else 0.5
        else:
            val_logits = sc
            auc_mp = float("nan")
        out = {
            "val_auc_frame": float(stats.auc(vy, val_logits)) if len(np.unique(vy)) == 2 else 0.5,
            "val_auc_max_part": auc_mp,
            "val_bce": _bce_np(val_logits, vy),
            "val_ece": ece_score(vy, 1.0 / (1.0 + np.exp(-np.clip(val_logits, -40, 40)))),
            "val_bacc": threshold_extended(vy, val_logits, thresh=0.0)["bacc"],
            "val_part_auc_rep": "",
            "val_part_bacc_rep": "",
        }
        if cfg.use_part_probing and val_pair_ds is not None:
            ps, _ = evaluate_part_probing(
                model, val_pair_ds, batch_size=cfg.eval_batch_size, max_pairs=128,
                device=dev, desc="s1 val part",
            )
            out["val_part_auc_rep"] = ps.get("part_auc_rep_macro", "")
            out["val_part_bacc_rep"] = ps.get("part_bacc_rep_macro", "")
        return out

    def _log(epoch_label, step, acc, v, t0, opt_):
        # Tra LR theo tên group (`trainable_param_groups`), không theo vị trí: group nào vắng mặt thì ghi 0.
        lr_by = {g.get("name"): float(g["lr"]) for g in opt_.param_groups}
        lr_proj = lr_by.get("proj", 0.0)
        lr_vis = lr_by.get("vis_lora", 0.0)
        lr_llm = lr_by.get("llm_lora", 0.0)
        _append_csv(run_dir / "train_log.csv", {
            "epoch": epoch_label, "opt_step": step,
            "train_loss": acc["loss"] / max(1, acc["n"]),
            "direct_bce": acc["bce"] / max(1, acc["n"]),
            "part_bce": acc["part"] / max(1, acc["part_n"]),
            "mil_bce": acc["mil"] / max(1, acc["mil_n"]),
            "format_ce": acc["fmt"] / max(1, acc["n"]),
            "lr_proj": lr_proj, "lr_lora": lr_llm, "lr_vis_lora": lr_vis,
            **v, "seconds": time.perf_counter() - t0,
        }, LOG_COLS)

    # ---------------- Pha 1w: Projector Warm-up (đóng băng LoRA) ----------------
    n_pw = int(cfg.projector_warmup_steps)
    opt_step = 0
    if n_pw > 0 and model.projector is not None:
        t0 = time.perf_counter()
        for n, p in model.vlm.named_parameters():
            p.requires_grad_(False)
        opt_w, sched_w, tp_w = _sched_for(n_pw, projector_only=True)
        step_w, pass_w = 0, 0
        acc_w_tot = {"loss": 0.0, "bce": 0.0, "part": 0.0, "mil": 0.0, "fmt": 0.0, "n": 0, "part_n": 0, "mil_n": 0}
        while step_w < n_pw:
            pass_w += 1
            step_w, acc_w = _run_pass(pass_w, f"s1w {cfg.run_name} pass{pass_w}", opt_w, sched_w, tp_w,
                                      step_w, n_pw, with_format=False)
            for k in acc_w_tot:
                acc_w_tot[k] += acc_w[k]
        opt_step += step_w
        model.set_active_adapter("det")  # mở lại LoRA "det"
        v_w = _validate()
        _log("1w", opt_step, acc_w_tot, v_w, t0, opt_w)
        print(
            f"[s1w {cfg.run_name}] {step_w} step: loss {acc_w_tot['loss'] / max(1, acc_w_tot['n']):.4f} | "
            f"val AUC {v_w['val_auc_frame']:.4f}",
            file=sys.stderr, flush=True,
        )

    # ---------------- Pha 1: Joint FS-SFT Direct + Part-Probing ----------------
    model.set_active_adapter("det")
    s1_adapters = ["det"] if cfg.dual_adapter else None
    opt, sched, trainable_params = _sched_for(total_opt_steps, projector_only=False)
    best: dict | None = None
    bad_epochs = 0
    joint_steps = 0
    done_early = False

    for epoch in range(1, cfg.s1_epochs + 1):
        if bad_epochs >= cfg.patience or (max_opt_steps is not None and joint_steps >= max_opt_steps):
            break
        t0 = time.perf_counter()
        joint_steps, acc = _run_pass(
            epoch + 100, f"s1 {cfg.run_name} e{epoch}/{cfg.s1_epochs}",
            opt, sched, trainable_params, joint_steps, max_opt_steps, with_format=False,
        )
        v = _validate()
        val_auc = v["val_auc_frame"]
        improved = best is None or (val_auc > best["val_auc_frame"] + 1e-4)
        better = improved or (best is not None and abs(val_auc - best["val_auc_frame"]) <= 1e-4
                              and v["val_bce"] < best["val_bce"])
        if better:
            best = {"epoch": epoch, "opt_step": opt_step + joint_steps, **v}
            model.save_trainable(run_dir / "best_1a", selected_adapters=s1_adapters)
            model.save_trainable(run_dir / "best", selected_adapters=s1_adapters)
        bad_epochs = 0 if improved else bad_epochs + 1
        model.save_trainable(run_dir / "last_1a", selected_adapters=s1_adapters)
        model.save_trainable(run_dir / "last", selected_adapters=s1_adapters)
        _log(epoch, opt_step + joint_steps, acc, v, t0, opt)
        p_auc_s = f" part_auc={v['val_part_auc_rep']:.4f}" if isinstance(v["val_part_auc_rep"], float) else ""
        p_bacc_s = f" part_bacc={v['val_part_bacc_rep']:.4f}" if isinstance(v["val_part_bacc_rep"], float) else ""
        print(
            f"[s1 {cfg.run_name}] epoch {epoch} step {opt_step + joint_steps}: "
            f"loss {acc['loss'] / max(1, acc['n']):.4f} | val AUC {val_auc:.4f} (mp {v['val_auc_max_part']:.4f}) "
            f"BCE {v['val_bce']:.4f} ECE {v['val_ece']:.4f}{p_auc_s}{p_bacc_s} | bad {bad_epochs}/{cfg.patience}",
            file=sys.stderr, flush=True,
        )
        if bad_epochs >= cfg.patience:
            done_early = True

    opt_step += joint_steps

    # Tuỳ chọn legacy nếu đặt s1_format_warmup_steps > 0
    if best is not None:
        model.load_trainable(run_dir / "best_1a")
    n_1b = int(cfg.s1_format_warmup_steps)
    best_1b: dict | None = None
    if n_1b > 0:
        t0 = time.perf_counter()
        opt_1b, sched_1b, tp_1b = _sched_for(n_1b, projector_only=False)
        step_1b, pass_i = 0, 0
        acc_tot = {"loss": 0.0, "bce": 0.0, "part": 0.0, "mil": 0.0, "fmt": 0.0, "n": 0, "part_n": 0, "mil_n": 0}
        while step_1b < n_1b:
            pass_i += 1
            step_1b, acc = _run_pass(cfg.s1_epochs + 200 + pass_i, f"s1b {cfg.run_name} pass{pass_i}",
                                     opt_1b, sched_1b, tp_1b, step_1b, n_1b, with_format=True)
            for k in acc_tot:
                acc_tot[k] += acc[k]
        v = _validate()
        best_1b = {"opt_steps": step_1b, **v}
        _log("1b", opt_step + step_1b, acc_tot, v, t0, opt_1b)
        model.save_trainable(run_dir / "best", selected_adapters=s1_adapters)
        model.save_trainable(run_dir / "last", selected_adapters=s1_adapters)

    write_json_atomic({
        "stage": "stage1_alignment_v2",
        "opt_steps": opt_step,
        "projector_warmup_steps": n_pw,
        "best_1a": best,
        "phase_1b": best_1b,
        "best_dir": "best (= best_1a)" if n_1b == 0 else "best (= best_1a + 1b)",
        "stopped_early": done_early,
    }, run_dir / "done.flag")
    return run_dir
