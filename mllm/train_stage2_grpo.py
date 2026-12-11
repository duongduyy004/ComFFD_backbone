"""Stage 2: Counterfactual Anti-Hallucination GRPO (`detector/mllm`).

Hỗ trợ 2 chế độ qua `cfg.grpo_mode`:
- `"counterfactual"` (Ours): dùng đầy đủ thưởng phân cấp `r_fmt * (1 + beta * (w_acc*r_acc + w_part*r_part + w_cf*r_cf))`
  trên bộ ba đồng khung hình `(I_real, I_rep(R), I_fake)` với phạt bất đối xứng `halluc_alpha` cho vùng thật `¬R`.
- `"outcome_only"` (baseline `2605.31192`): chỉ dùng `r_fmt` và `r_acc`.

Kỹ thuật tiết kiệm VRAM & giữ AUC:
1. `π_old = sg(π_θ)` (không lưu bản sao old_policy).
2. `π_ref` = snapshot Stage 1 (LoRA + projector đóng băng, `model.snapshot_reference()`), hoán đổi trọng số LoRA tạm
   thời khi tính (vài chục MB phụ). Trước 10/12/2026 dùng `disable_adapter()` -> π_ref là LLM gốc chưa từng thấy
   forensic token, KL kéo mô hình rời khỏi Stage 1.
3. `grpo_direct_anchor * BCE(z_direct, y_soft)` chống quên Direct-Mode AUC trong quá trình RL.
4. Backward theo TỪNG ẢNH (G chuỗi/lần) rồi mới tới Direct anchor; logits chỉ giữ phần sinh ra (`logits_to_keep`).

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

import contextlib
import csv
import dataclasses
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ffd import progress, stats
from ffd.data.ffpp import data_hashes, frames
from ffd.guards import allow_read
from ffd.io_utils import write_json_atomic
from .config import MLLMConfig, mllm_config_hash
from .data import CounterfactualPairDataset
from .eval_mllm import ece_score, evaluate_counterfactual_rationales, score_frames_direct
from .model import CompFFDMLLM, RATIONALE_PROMPTS, load_tokenizer
from .rewards import counterfactual_pair_bonus, group_advantages, parse_gt_regions, parse_response, score_single_rollout
from .train_stage1 import _strided_val, prepare_mllm_run_dir

LOG_COLS = ["opt_step", "grpo_loss", "kl_loss", "direct_bce", "mean_reward", "fmt_rate",
            "mean_r_acc", "mean_r_part", "mean_r_cf", "val_auc_direct", "val_ece",
            "val_region_f1", "val_ur_hr", "val_cff", "seconds"]


def _autocast(device):
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _append_csv(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS, restval="", extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def _grpo_triplet_step(model: CompFFDMLLM, item: dict, cfg: MLLMConfig, dev: torch.device,
                       prompt: str, *, loss_scale: float = 1.0) -> dict:
    """Chạy 1 bộ ba `(I_real, I_rep(R), I_fake)` qua rollout G mẫu, tính loss GRPO + KL + Direct anchor và GỌI
    `.backward()` ngay bên trong (từng ảnh một để giảm VRAM đỉnh), với hệ số `loss_scale` (vd 1/grad_accum).
    Gradient bằng đúng gradient của `loss_scale * (mean_{M*G}(pg + kl_coef*kl) + anchor*bce)`."""
    imgs = [item["real_image"], item["rep_image"]]
    labels = [0, 1]
    targets_soft = [0.0, float(cfg.rep_label)]
    sources = ["raw", "rep"]
    gt_regs = [frozenset(), parse_gt_regions(item["regions"])]
    if "fake_image" in item:
        imgs.append(item["fake_image"])
        labels.append(1)
        targets_soft.append(1.0)
        sources.append("raw")
        gt_regs.append(frozenset())

    x = torch.stack(imgs).to(dev, non_blocking=True)  # [M, 3, 224, 224], M ∈ {2, 3}
    m = len(imgs)
    g = int(cfg.grpo_group_size)

    # 1. Rollout không gradient (G câu trả lời / ảnh)
    with _autocast(dev):
        roll = model.generate_rationale(
            x, [prompt] * m, num_return_sequences=g, do_sample=True,
            temperature=cfg.grpo_temperature, max_new_tokens=cfg.grpo_max_new_tokens,
        )

    texts = roll["texts"]                # dài M*G
    probs = roll["answer_probs"]         # dài M*G
    parsed_all = [parse_response(t) for t in texts]

    # 2. Tính bonus cặp phản thực giữa rollout k của I_real (nhóm 0) và rollout k của I_rep (nhóm 1)
    cf_bonuses = [0.0] * (m * g)
    if cfg.grpo_mode == "counterfactual":
        for k in range(g):
            b_real, b_rep = counterfactual_pair_bonus(parsed_all[k], parsed_all[g + k], gt_regs[1])
            cf_bonuses[k] = b_real
            cf_bonuses[g + k] = b_rep

    # 3. Chấm điểm từng rollout
    rew_vals, fmt_vals, acc_vals, part_vals, cf_vals = [], [], [], [], []
    for idx in range(m * g):
        mi = idx // g
        sc = score_single_rollout(
            texts[idx],
            label=labels[mi],
            source=sources[mi],
            gt_regions=gt_regs[mi],
            answer_prob=probs[idx],
            mode=cfg.grpo_mode,
            beta=cfg.grpo_reward_beta,
            w_acc=cfg.reward_w_acc,
            w_part=cfg.reward_w_part,
            halluc_alpha=cfg.reward_halluc_alpha,
            r_cf=cf_bonuses[idx],
            w_cf=cfg.reward_w_cf,
        )
        rew_vals.append(sc["reward"])
        fmt_vals.append(sc["r_fmt"])
        acc_vals.append(sc["r_acc"])
        part_vals.append(sc["r_part"])
        cf_vals.append(sc["r_cf"])

    rewards_t = torch.tensor(rew_vals, device=dev, dtype=torch.float32).view(m, g)
    adv = group_advantages(rewards_t).reshape(m * g, 1)  # [M*G, 1]

    # 4. Policy/reference logprobs + backward theo từng ảnh (G chuỗi/lần)
    gen_mask_all = roll["gen_mask"].to(dev).float()  # [M*G, L_gen]
    pg_sum, kl_sum = 0.0, 0.0
    for mi in range(m):
        rows = slice(mi * g, (mi + 1) * g)
        gen_mask = gen_mask_all[rows]
        tok_denom = gen_mask.sum(dim=1).clamp_min(1.0)
        full_ids = roll["full_ids"][rows]
        full_mask = roll["full_mask"][rows]
        x_i = x[mi:mi + 1]
        with _autocast(dev):
            logp_ref = model.sequence_logprobs(x_i, full_ids, full_mask, roll["prompt_len"],
                                               group_size=g, reference=True)
            logp = model.sequence_logprobs(x_i, full_ids, full_mask, roll["prompt_len"], group_size=g)

        # Stop-gradient policy ratio (π_old = sg(π_θ)) + ước lượng KL không âm Schulman k3
        a_i = adv[rows]
        ratio = torch.exp(logp - logp.detach())
        pg_i = ((-a_i * ratio * gen_mask).sum(dim=1) / tok_denom).sum() / (m * g)
        log_diff = (logp_ref - logp).clamp(-20.0, 20.0)
        kl_per_tok = torch.exp(log_diff) - log_diff - 1.0
        kl_i = ((kl_per_tok * gen_mask).sum(dim=1) / tok_denom).sum() / (m * g)
        loss_i = pg_i + float(cfg.grpo_kl_coef) * kl_i
        if not torch.isfinite(loss_i):
            raise FloatingPointError("GRPO loss (policy/KL) không hữu hạn")
        (loss_i * float(loss_scale)).backward()
        pg_sum += float(pg_i.detach().item())
        kl_sum += float(kl_i.detach().item())
    pg_loss_v, kl_loss_v = pg_sum, kl_sum
    total_v = pg_loss_v + float(cfg.grpo_kl_coef) * kl_loss_v

    # 5. Direct-Mode BCE Anchor chống quên AUC (backward riêng)
    direct_bce_val = 0.0
    if cfg.grpo_direct_anchor > 0.0:
        with _autocast(dev):
            d_out = model.forward_direct_logit(x)
            y_soft_t = torch.tensor(targets_soft, device=dev, dtype=torch.float32)
            d_bce = F.binary_cross_entropy_with_logits(d_out["logit"], y_soft_t)
        if not torch.isfinite(d_bce):
            raise FloatingPointError("Direct anchor BCE không hữu hạn")
        (float(cfg.grpo_direct_anchor) * d_bce * float(loss_scale)).backward()
        direct_bce_val = float(d_bce.detach().item())
        total_v += float(cfg.grpo_direct_anchor) * direct_bce_val

    return {
        "loss": total_v,
        "pg_loss": pg_loss_v,
        "kl_loss": kl_loss_v,
        "direct_bce": direct_bce_val,
        "mean_reward": float(np.mean(rew_vals)),
        "fmt_rate": float(np.mean(fmt_vals)),
        "mean_r_acc": float(np.mean(acc_vals)),
        "mean_r_part": float(np.mean(part_vals)),
        "mean_r_cf": float(np.mean(cf_vals)),
    }


def train_stage2_grpo(
    cfg: MLLMConfig,
    *,
    force: bool = False,
    allow_cpu: bool = False,
    device=None,
    model: CompFFDMLLM | None = None,
) -> Path:
    """Chạy Stage 2 Counterfactual Anti-Hallucination GRPO (hoặc Outcome-only GRPO). Trả thư mục run."""
    has_cuda = torch.cuda.is_available()
    if not has_cuda and not allow_cpu:
        raise RuntimeError("train_stage2_grpo cần CUDA (đặt allow_cpu=True chỉ để chạy unit test).")
    dev = torch.device(device or ("cuda" if has_cuda else "cpu"))

    run_dir = Path(cfg.ckpt_root) / cfg.run_name
    if cfg.init_from is not None and Path(cfg.init_from).resolve() == run_dir.resolve():
        raise ValueError("init_from không được trùng thư mục run Stage 2 (--force sẽ xóa checkpoint khởi tạo)")
    run_dir = prepare_mllm_run_dir(run_dir, force=force, stage_name="Stage 2")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    if model is None:
        tok = load_tokenizer(cfg)
        model = CompFFDMLLM(cfg, tokenizer=tok, device=dev)
        if cfg.init_from is not None:
            init_ckpt = Path(cfg.init_from) / "best" if (Path(cfg.init_from) / "best").exists() else Path(cfg.init_from)
            model.load_trainable(init_ckpt)
    # π_ref = chính sách khởi tạo của Stage 2 (checkpoint Stage 1 nếu có init_from)
    if model._ref_lora is None:
        model.snapshot_reference()

    pair_ds = CounterfactualPairDataset(
        cfg.data_root, seed=cfg.seed, strong_aug=cfg.strong_aug, p_jpeg=cfg.p_jpeg, jpeg_q=cfg.jpeg_q,
        stage="train", raw_split="train", aug_manifest="manifest_aug", filter_rep=True,
    )

    allow_read("train", "ffpp_val")
    val_df = _strided_val(frames(cfg.data_root, "ffpp", "val"), cfg.val_max_frames)

    # Tùy chọn: nếu đã sinh `manifest_aug_val.parquet` thì đo luôn UR-HR/Region-F1 trên val
    val_pair_ds = None
    if (Path(cfg.data_root) / "ffpp" / "manifest_aug_val.parquet").exists():
        val_pair_ds = CounterfactualPairDataset(
            cfg.data_root, seed=cfg.seed, stage="eval", guard_stage="train", raw_split="val",
            aug_manifest="manifest_aug_val", filter_rep=False,
        )

    info = {
        "stage": f"stage2_grpo_{cfg.grpo_mode}",
        "config": json.loads(json.dumps(dataclasses.asdict(cfg), default=str)),
        "config_hash": mllm_config_hash(cfg),
        "run_name": cfg.run_name,
        "init_from": str(cfg.init_from) if cfg.init_from is not None else None,
        "vlm_family": model.adapter.family,
        "vlm_commit": model.vlm_commit,
        "specialist_provenance": model.specialist.provenance if model.specialist is not None else {},
        "n_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "n_train_pairs": len(pair_ds),
        "data_hashes": data_hashes(cfg.data_root, "manifest_aug"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    write_json_atomic(info, run_dir / "run_info.json")

    param_groups = model.trainable_param_groups(cfg.grpo_lr_proj, cfg.grpo_lr_lora, cfg.weight_decay)
    trainable_params = [p for g in param_groups for p in g["params"]]
    opt = torch.optim.AdamW(param_groups, fused=False)
    from transformers import get_cosine_schedule_with_warmup

    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_frac * cfg.grpo_steps), max(1, cfg.grpo_steps))

    rng = np.random.default_rng(cfg.seed + 2026)
    perm = rng.permutation(len(pair_ds)).tolist()
    cursor = 0
    best_score = -1e9
    best_meta: dict | None = None

    def _next_item() -> dict:
        nonlocal perm, cursor
        if cursor >= len(perm):
            pair_ds.set_epoch(pair_ds.epoch + 1)
            perm = rng.permutation(len(pair_ds)).tolist()
            cursor = 0
        it = pair_ds[perm[cursor]]
        cursor += 1
        return it

    model.train()
    pb = progress.bar(range(1, cfg.grpo_steps + 1), total=cfg.grpo_steps,
                      desc=f"s2 {cfg.grpo_mode} {cfg.run_name}", unit="step")
    for step in pb:
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        agg = {k: 0.0 for k in ("pg_loss", "kl_loss", "direct_bce", "mean_reward", "fmt_rate",
                                "mean_r_acc", "mean_r_part", "mean_r_cf")}
        for ak in range(cfg.grpo_grad_accum):
            item = _next_item()
            prompt = RATIONALE_PROMPTS[(step * cfg.grpo_grad_accum + ak) % len(RATIONALE_PROMPTS)]
            try:
                res = _grpo_triplet_step(model, item, cfg, dev, prompt, loss_scale=1.0 / cfg.grpo_grad_accum)
            except FloatingPointError as e:
                raise FloatingPointError(f"{e} tại step {step}") from e
            for k in agg:
                agg[k] += res[k] / cfg.grpo_grad_accum

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        do_eval = (step % cfg.grpo_eval_every == 0) or (step == cfg.grpo_steps)
        val_auc, val_ece, val_f1, val_ur, val_cff = "", "", "", "", ""
        if do_eval:
            vl = score_frames_direct(model, val_df, cfg.eval_batch_size, dev, cfg.num_workers, desc="s2 val")
            vy = val_df["label"].to_numpy(int)
            va = float(stats.auc(vy, vl)) if len(np.unique(vy)) == 2 else 0.5
            ve = ece_score(vy, 1.0 / (1.0 + np.exp(-np.clip(vl, -40, 40))))
            val_auc, val_ece = va, ve
            score = va
            if val_pair_ds is not None:
                rs, _ = evaluate_counterfactual_rationales(
                    model, val_pair_ds, batch_size=cfg.rationale_batch_size, max_pairs=64,
                    max_new_tokens=cfg.grpo_max_new_tokens, device=dev, desc="s2 rep_val rationale",
                )
                val_f1, val_ur, val_cff = rs["region_f1"], rs["ur_hr_rep"], rs["cff"]
                if cfg.grpo_mode == "counterfactual":
                    score = va + 0.1 * rs["cff"] - 0.1 * rs["ur_hr_rep"]
            if score > best_score:
                best_score = score
                best_meta = {"opt_step": step, "val_auc_direct": va, "val_ece": ve,
                             "val_region_f1": val_f1, "val_ur_hr": val_ur, "val_cff": val_cff}
                model.save_trainable(run_dir / "best")
            model.save_trainable(run_dir / "last")
            model.train()

        _append_csv(run_dir / "train_log.csv", {
            "opt_step": step,
            "grpo_loss": agg["pg_loss"], "kl_loss": agg["kl_loss"], "direct_bce": agg["direct_bce"],
            "mean_reward": agg["mean_reward"], "fmt_rate": agg["fmt_rate"],
            "mean_r_acc": agg["mean_r_acc"], "mean_r_part": agg["mean_r_part"], "mean_r_cf": agg["mean_r_cf"],
            "val_auc_direct": val_auc, "val_ece": val_ece,
            "val_region_f1": val_f1, "val_ur_hr": val_ur, "val_cff": val_cff,
            "seconds": time.perf_counter() - t0,
        })
        pb.set_postfix(r=f"{agg['mean_reward']:.3f}", fmt=f"{agg['fmt_rate']:.2f}",
                       kl=f"{agg['kl_loss']:.4f}", refresh=False)
        if do_eval or step == 1 or step % 25 == 0:
            pb.write(
                f"[s2 {cfg.run_name}] step {step}/{cfg.grpo_steps}: r={agg['mean_reward']:.3f} "
                f"fmt={agg['fmt_rate']:.2f} acc={agg['mean_r_acc']:.2f} part={agg['mean_r_part']:.2f} "
                f"bce={agg['direct_bce']:.4f}" + (f" | val_auc={val_auc:.4f}" if val_auc != "" else ""),
                file=sys.stderr,
            )
    pb.close()

    if not (run_dir / "best").exists():
        model.save_trainable(run_dir / "best")
    write_json_atomic({"stage": f"stage2_grpo_{cfg.grpo_mode}", "opt_steps": cfg.grpo_steps, "best": best_meta},
                      run_dir / "done.flag")
    return run_dir
