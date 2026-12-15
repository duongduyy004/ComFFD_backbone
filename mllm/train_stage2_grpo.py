"""Stage 2: Dual-LoRA (`"explain"`) Diverse Warm-up (2a) + Counterfactual Anti-Hallucination GRPO (`PA-R2`, 2b).

Kiến trúc v2 (`dual_adapter=True`):
- Nạp `projector.pt` + adapter `"det"` từ Stage 1 (`init_from/best`) và ĐÓNG BĂNG 100% (`Projector` + `Vision LoRA`
  + `"det"` LLM LoRA) để Detection AUC & Part-bACC không bao giờ bị tụt.
- Chỉ mở & huấn luyện adapter `"explain"` (LLM-only):
  1. Stage 2a (`s2_warmup_steps`, mặc định 250): SFT template `diverse` trên cặp `(I_real, I_rep(R))` với prompt
     Part-Conditioned (chèn điểm đo thật từ `"det"` chạy `no_grad`), rồi chụp `π_ref` = snapshot Stage 2a.
  2. Stage 2b (`PA-R2`, `grpo_steps`): Counterfactual GRPO trên bộ ba `(I_real, I_rep(R), I_fake)` với thưởng
     phân cấp `r_fmt`, `r_acc`, `r_part`, `r_cf` và phạt bất đối xứng `halluc_alpha = 1.5`.
- Tối ưu VRAM & tốc độ: khi `dual_adapter=True`, `h_spec` và `mm_encoder_outputs` chỉ tính 1 lần ở `no_grad` cho mỗi
  ảnh trong bộ ba rồi truyền qua `sequence_logprobs`.

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật.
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
from .data import CounterfactualPairDataset, build_warmup_target, format_part_conditioned_prompt
from .eval_mllm import ece_score, evaluate_counterfactual_rationales, score_frames_direct
from .model import CompFFDMLLM, RATIONALE_PROMPTS, load_tokenizer
from .rewards import counterfactual_pair_bonus, group_advantages, parse_gt_regions, parse_response, score_single_rollout
from .train_stage1 import _strided_val, prepare_mllm_run_dir

LOG_COLS = [
    "opt_step", "phase", "grpo_loss", "kl_loss", "direct_bce", "sft_loss", "mean_reward", "fmt_rate",
    "mean_r_acc", "mean_r_part", "mean_r_cf", "frac_zero_adv", "frac_zero_adv_rep", "uniq_text_frac",
    "val_auc_direct", "val_ece", "val_region_f1", "val_ur_hr", "val_cff", "val_part_bacc",
    "val_n_distinct_rep_text", "seconds",
]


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


@torch.no_grad()
def _probe_with_det(
    model: CompFFDMLLM, x_rgb: torch.Tensor, x_vlm: torch.Tensor | None
) -> list[dict[str, float]]:
    """Chạy `"det"` ở chế độ `no_grad` để lấy xác suất thật `(global, eyes, nose, mouth, skin)` cho mỗi ảnh."""
    prev_ad = model.active_adapter
    was_train = model.training
    if prev_ad != "det":
        model.set_active_adapter("det")
    model.eval()
    try:
        if model.cfg.use_part_probing:
            out = model.forward_direct_parts(x_rgb, x_vlm=x_vlm, use_prefix_cache=True)
            probs = out["probs"]
            res = []
            for i in range(x_rgb.shape[0]):
                res.append({k: float(v[i].item()) for k, v in probs.items()})
            return res
        out = model.forward_direct_logit(x_rgb, x_vlm=x_vlm)
        p = torch.sigmoid(out["logit"])
        return [{"global": float(p[i].item())} for i in range(x_rgb.shape[0])]
    finally:
        if prev_ad != "det":
            model.set_active_adapter(prev_ad)
        model.train(was_train)


def _grpo_triplet_step(
    model: CompFFDMLLM,
    item: dict,
    cfg: MLLMConfig,
    dev: torch.device,
    base_prompt: str,
    *,
    loss_scale: float = 1.0,
) -> dict:
    """Chạy 1 bộ ba `(I_real, I_rep(R), I_fake)` qua rollout G mẫu, tính loss GRPO + KL (+ Direct anchor nếu
    `dual_adapter=False`) và gọi `.backward()` theo từng ảnh."""
    imgs = [item["real_image"], item["rep_image"]]
    vlm_imgs = [item["real_vlm_image"], item["rep_vlm_image"]] if "real_vlm_image" in item else None
    labels = [0, 1]
    targets_soft = [0.0, float(cfg.rep_label)]
    sources = ["raw", "rep"]
    gt_regs = [frozenset(), parse_gt_regions(item["regions"])]
    if "fake_image" in item:
        if vlm_imgs is not None and "fake_vlm_image" not in item:
            raise ValueError("item có fake_image nhưng thiếu fake_vlm_image: x và x_vlm sẽ lệch hàng")
        imgs.append(item["fake_image"])
        if vlm_imgs is not None:
            vlm_imgs.append(item["fake_vlm_image"])
        labels.append(1)
        targets_soft.append(1.0)
        sources.append("raw")
        gt_regs.append(frozenset())

    x = torch.stack(imgs).to(dev, non_blocking=True)
    x_vlm = torch.stack(vlm_imgs).to(dev, non_blocking=True) if vlm_imgs is not None else None
    assert x_vlm is None or x_vlm.shape[0] == x.shape[0], "x và x_vlm lệch số hàng"
    m = len(imgs)
    g = int(cfg.grpo_group_size)

    if cfg.part_conditioned_rationale and cfg.use_part_probing:
        probes = _probe_with_det(model, x, x_vlm)
        prompts = [format_part_conditioned_prompt(base_prompt, pr) for pr in probes]
    else:
        prompts = [base_prompt] * m

    # Khi dual_adapter=True, Projector & Vision hoàn toàn đóng băng -> precompute 1 lần ở no_grad
    frozen_vis = bool(cfg.dual_adapter and model.active_adapter == "explain")
    pre_h_spec = None
    pre_mm_out = None
    if frozen_vis:
        with torch.no_grad(), _autocast(dev):
            pre_h_spec = model.compute_forensic_tokens(x)
            vis_kw = model.adapter.prepare_vision_inputs(x_vlm if x_vlm is not None else x)
            pre_mm_out = model.adapter.encode_vision_features(model.vlm, vis_kw)

    # 1. Rollout không gradient: chạy từng ảnh (batch G) để đỉnh VRAM rollout khớp vòng backward
    rolls: list[dict] = []
    with _autocast(dev):
        for mi in range(m):
            xv_mi = x_vlm[mi:mi + 1] if x_vlm is not None else None
            rolls.append(
                model.generate_rationale(
                    x[mi:mi + 1], [prompts[mi]], x_vlm=xv_mi, num_return_sequences=g,
                    do_sample=True, temperature=cfg.grpo_temperature, max_new_tokens=cfg.grpo_max_new_tokens,
                )
            )

    texts = [t for r in rolls for t in r["texts"]]
    probs = [p for r in rolls for p in r["answer_probs"]]
    parsed_all = [parse_response(t) for t in texts]

    # 2. Bonus cặp phản thực giữa rollout k của I_real (nhóm 0) và rollout k của I_rep (nhóm 1)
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
    adv = group_advantages(rewards_t).reshape(m * g, 1)
    zero_adv = (rewards_t.std(dim=1, unbiased=False) <= 1e-6).float()
    uniq_frac = [len(set(texts[i * g:(i + 1) * g])) / g for i in range(m)]

    # 4. Policy/reference logprobs + backward theo từng ảnh (G chuỗi/lần)
    pg_sum, kl_sum = 0.0, 0.0
    for mi in range(m):
        rows = slice(mi * g, (mi + 1) * g)
        r_mi = rolls[mi]
        gen_mask = r_mi["gen_mask"].to(dev).float()
        tok_denom = gen_mask.sum(dim=1).clamp_min(1.0)
        full_ids = r_mi["full_ids"]
        full_mask = r_mi["full_mask"]
        p_len_mi = r_mi["prompt_len"]
        x_i = x[mi:mi + 1]
        xv_i = x_vlm[mi:mi + 1] if x_vlm is not None else None
        h_i = pre_h_spec[mi:mi + 1] if pre_h_spec is not None else None
        mm_i = None
        if pre_mm_out is not None:
            import copy as _cp
            img = _cp.copy(pre_mm_out["image"])
            if isinstance(img.pooler_output, tuple):
                img.pooler_output = (img.pooler_output[mi],)
            ds = getattr(img, "deepstack_features", None)
            if ds is not None:
                img.deepstack_features = type(ds)(
                    (layer_ds[mi],) if isinstance(layer_ds, (list, tuple)) else layer_ds
                    for layer_ds in ds
                )
            mm_i = {**pre_mm_out, "image": img}

        with _autocast(dev):
            logp_ref = model.sequence_logprobs(
                x_i, full_ids, full_mask, p_len_mi,
                x_vlm=xv_i, group_size=g, reference=True,
                precomputed_h_spec=h_i, precomputed_mm_out=mm_i,
            )
            logp = model.sequence_logprobs(
                x_i, full_ids, full_mask, p_len_mi,
                x_vlm=xv_i, group_size=g, reference=False,
                precomputed_h_spec=h_i, precomputed_mm_out=mm_i,
            )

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

    # 5. Direct-Mode BCE Anchor chỉ dùng khi dual_adapter=False (dual_adapter=True đóng băng "det")
    direct_bce_val = 0.0
    if not cfg.dual_adapter and cfg.grpo_direct_anchor > 0.0:
        with _autocast(dev):
            d_out = model.forward_direct_logit(x, x_vlm=x_vlm)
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
        "frac_zero_adv": float(zero_adv.mean().item()),
        "frac_zero_adv_rep": float(zero_adv[1].item()),
        "uniq_text_frac": float(np.mean(uniq_frac)),
    }


def train_stage2_grpo(
    cfg: MLLMConfig,
    *,
    force: bool = False,
    allow_cpu: bool = False,
    device=None,
    model: CompFFDMLLM | None = None,
) -> Path:
    """Chạy Stage 2 (2a Diverse Warm-up + 2b Counterfactual / Outcome-only GRPO). Trả thư mục run."""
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
            model.load_trainable(init_ckpt, adapters=("det",) if cfg.dual_adapter else None)

    vlm_sz = (
        getattr(model.adapter, "img_size", None)
        if (cfg.vlm_native_resize and model.adapter.has_vision)
        else None
    )
    pair_ds = CounterfactualPairDataset(
        cfg.data_root, seed=cfg.seed, strong_aug=cfg.strong_aug, p_jpeg=cfg.p_jpeg, jpeg_q=cfg.jpeg_q,
        stage="train", raw_split="train", aug_manifest="manifest_aug", filter_rep=True,
        vlm_image_size=vlm_sz,
    )

    allow_read("train", "ffpp_val")
    val_df = _strided_val(frames(cfg.data_root, "ffpp", "val"), cfg.val_max_frames)

    val_pair_ds = None
    if (Path(cfg.data_root) / "ffpp" / "manifest_aug_val.parquet").exists():
        val_pair_ds = CounterfactualPairDataset(
            cfg.data_root, seed=cfg.seed, stage="eval", guard_stage="train", raw_split="val",
            aug_manifest="manifest_aug_val", filter_rep=False, vlm_image_size=vlm_sz,
        )

    # Kích hoạt adapter mục tiêu cho Stage 2 ("explain" nếu dual_adapter, ngược lại "det")
    target_ad = "explain" if cfg.dual_adapter else "det"
    model.set_active_adapter(target_ad)

    info = {
        "stage": f"stage2_grpo_{cfg.grpo_mode}",
        "config": json.loads(json.dumps(dataclasses.asdict(cfg), default=str)),
        "config_hash": mllm_config_hash(cfg),
        "run_name": cfg.run_name,
        "init_from": str(cfg.init_from) if cfg.init_from is not None else None,
        "vlm_family": model.adapter.family,
        "vlm_commit": model.vlm_commit,
        "fusion_mode": model.fusion_mode,
        "dual_adapter": cfg.dual_adapter,
        "active_stage2_adapter": target_ad,
        "specialist_provenance": model.specialist.provenance if model.specialist is not None else {},
        "n_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "n_train_pairs": len(pair_ds),
        "data_hashes": data_hashes(cfg.data_root, "manifest_aug"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    write_json_atomic(info, run_dir / "run_info.json")

    rng = np.random.default_rng(cfg.seed + 2026)
    perm = rng.permutation(len(pair_ds)).tolist()
    cursor = 0

    def _next_item() -> dict:
        nonlocal perm, cursor
        if cursor >= len(perm):
            pair_ds.set_epoch(pair_ds.epoch + 1)
            perm = rng.permutation(len(pair_ds)).tolist()
            cursor = 0
        it = pair_ds[perm[cursor]]
        cursor += 1
        return it

    from transformers import get_cosine_schedule_with_warmup

    # ---------------- Stage 2a: Diverse SFT Format Warm-up trên "explain" ----------------
    n_2a = int(cfg.s2_warmup_steps) if cfg.dual_adapter else 0
    if n_2a > 0:
        pg_2a = model.trainable_param_groups(cfg.grpo_lr_proj, cfg.s2_warmup_lr_lora, cfg.weight_decay)
        tp_2a = [p for g in pg_2a for p in g["params"]]
        opt_2a = torch.optim.AdamW(pg_2a, fused=False)
        sched_2a = get_cosine_schedule_with_warmup(opt_2a, int(cfg.warmup_frac * n_2a), max(1, n_2a))
        model.train()
        pb2a = progress.bar(range(1, n_2a + 1), total=n_2a, desc=f"s2a {cfg.run_name}", unit="step")
        sft_acc = 0.0
        t0_2a = time.perf_counter()
        for step_a in pb2a:
            opt_2a.zero_grad(set_to_none=True)
            step_sft = 0.0
            for ak in range(cfg.grpo_grad_accum):
                it = _next_item()
                x_pair = torch.stack([it["real_image"], it["rep_image"]]).to(dev, non_blocking=True)
                xv_pair = (
                    torch.stack([it["real_vlm_image"], it["rep_vlm_image"]]).to(dev, non_blocking=True)
                    if "real_vlm_image" in it else None
                )
                bp = RATIONALE_PROMPTS[(step_a * cfg.grpo_grad_accum + ak) % len(RATIONALE_PROMPTS)]
                if cfg.part_conditioned_rationale and cfg.use_part_probing:
                    probes = _probe_with_det(model, x_pair, xv_pair)
                    prompts = [format_part_conditioned_prompt(bp, pr) for pr in probes]
                else:
                    prompts = [bp, bp]
                v_base = (int(cfg.seed) * 1_000_003 + step_a) * 1009 + ak * 2
                targets = [
                    build_warmup_target(0, "raw", "", template=cfg.s1_warmup_template, variant=v_base),
                    build_warmup_target(1, "rep", it["regions"], it["method"], it["de_vis"],
                                        template=cfg.s1_warmup_template, variant=v_base + 1),
                ]
                with _autocast(dev):
                    loss_sft = model.forward_sft_loss(x_pair, prompts, targets, x_vlm=xv_pair)
                if not torch.isfinite(loss_sft):
                    raise FloatingPointError(f"Stage 2a SFT loss không hữu hạn tại step {step_a}")
                (loss_sft / cfg.grpo_grad_accum).backward()
                step_sft += float(loss_sft.detach().item()) / cfg.grpo_grad_accum
            torch.nn.utils.clip_grad_norm_(tp_2a, 1.0)
            opt_2a.step()
            sched_2a.step()
            opt_2a.zero_grad(set_to_none=True)
            sft_acc += step_sft
            pb2a.set_postfix(sft=f"{step_sft:.4f}", refresh=False)
        pb2a.close()
        model.save_trainable(run_dir / "after_2a")
        _append_csv(run_dir / "train_log.csv", {
            "opt_step": 0, "phase": "2a", "sft_loss": sft_acc / max(1, n_2a),
            "seconds": time.perf_counter() - t0_2a,
        })

    # Chụp π_ref SAU Stage 2a (hoặc sau khởi tạo Stage 1 nếu n_2a == 0)
    if model._ref_lora is None:
        model.snapshot_reference(adapter_name=target_ad)

    # ---------------- Stage 2b: Counterfactual / Outcome-only GRPO ----------------
    # Vision LoRA (chỉ trainable khi dual_adapter=False) dùng chung LR RL với LLM LoRA, không lấy lr_vision_lora Stage 1.
    param_groups = model.trainable_param_groups(
        cfg.grpo_lr_proj, cfg.grpo_lr_lora, cfg.weight_decay, lr_vision_lora=cfg.grpo_lr_lora,
    )
    trainable_params = [p for g in param_groups for p in g["params"]]
    opt = torch.optim.AdamW(param_groups, fused=False)
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_frac * cfg.grpo_steps), max(1, cfg.grpo_steps))

    best_score = -1e9
    best_meta: dict | None = None
    cached_det_val: tuple[float, float] | None = None

    model.train()
    pb = progress.bar(range(1, cfg.grpo_steps + 1), total=cfg.grpo_steps,
                      desc=f"s2 {cfg.grpo_mode} {cfg.run_name}", unit="step")
    for step in pb:
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        agg = {k: 0.0 for k in ("pg_loss", "kl_loss", "direct_bce", "mean_reward", "fmt_rate",
                                "mean_r_acc", "mean_r_part", "mean_r_cf", "frac_zero_adv",
                                "frac_zero_adv_rep", "uniq_text_frac")}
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
        val_auc, val_ece, val_f1, val_ur, val_cff, val_pb, val_nd = "", "", "", "", "", "", ""
        if do_eval:
            if cfg.dual_adapter and cached_det_val is not None:
                va, ve = cached_det_val
            else:
                if cfg.dual_adapter:
                    model.set_active_adapter("det")
                vl = score_frames_direct(model, val_df, cfg.eval_batch_size, dev, cfg.num_workers, desc="s2 val")
                if cfg.dual_adapter:
                    model.set_active_adapter("explain")
                vy = val_df["label"].to_numpy(int)
                va = float(stats.auc(vy, vl)) if len(np.unique(vy)) == 2 else 0.5
                ve = ece_score(vy, 1.0 / (1.0 + np.exp(-np.clip(vl, -40, 40))))
                if cfg.dual_adapter:
                    cached_det_val = (va, ve)
            val_auc, val_ece = va, ve
            score = va
            if val_pair_ds is not None:
                rs, _ = evaluate_counterfactual_rationales(
                    model, val_pair_ds, batch_size=cfg.rationale_batch_size, max_pairs=64,
                    max_new_tokens=cfg.grpo_max_new_tokens, device=dev, desc="s2 rep_val rationale",
                )
                val_f1, val_ur, val_cff = rs["region_f1"], rs["ur_hr_rep"], rs["cff"]
                val_pb, val_nd = rs["part_bacc_rep_macro"], rs["n_distinct_rep_text"]
                if cfg.dual_adapter:
                    pb_v = 0.0 if (val_pb != val_pb) else float(val_pb)
                    score = pb_v + 0.5 * float(val_cff) - 0.5 * float(val_ur)
                    if rs["fmt_rate"] < 0.9:
                        score -= 10.0
                elif cfg.grpo_mode == "counterfactual":
                    score = va + 0.1 * rs["cff"] - 0.1 * rs["ur_hr_rep"]
            elif cfg.dual_adapter:
                score = agg["mean_reward"]

            if score > best_score:
                best_score = score
                best_meta = {"opt_step": step, "val_auc_direct": va, "val_ece": ve,
                             "val_region_f1": val_f1, "val_ur_hr": val_ur, "val_cff": val_cff,
                             "val_part_bacc": val_pb, "val_n_distinct_rep_text": val_nd}
                model.save_trainable(run_dir / "best")
            model.save_trainable(run_dir / "last")
            model.train()

        _append_csv(run_dir / "train_log.csv", {
            "opt_step": step, "phase": "2b",
            "grpo_loss": agg["pg_loss"], "kl_loss": agg["kl_loss"], "direct_bce": agg["direct_bce"],
            "mean_reward": agg["mean_reward"], "fmt_rate": agg["fmt_rate"],
            "mean_r_acc": agg["mean_r_acc"], "mean_r_part": agg["mean_r_part"], "mean_r_cf": agg["mean_r_cf"],
            "frac_zero_adv": agg["frac_zero_adv"], "frac_zero_adv_rep": agg["frac_zero_adv_rep"],
            "uniq_text_frac": agg["uniq_text_frac"],
            "val_auc_direct": val_auc, "val_ece": val_ece,
            "val_region_f1": val_f1, "val_ur_hr": val_ur, "val_cff": val_cff,
            "val_part_bacc": val_pb, "val_n_distinct_rep_text": val_nd,
            "seconds": time.perf_counter() - t0,
        })
        pb.set_postfix(r=f"{agg['mean_reward']:.3f}", fmt=f"{agg['fmt_rate']:.2f}",
                       kl=f"{agg['kl_loss']:.4f}", refresh=False)
        if do_eval or step == 1 or step % 25 == 0:
            pb.write(
                f"[s2 {cfg.run_name}] step {step}/{cfg.grpo_steps}: r={agg['mean_reward']:.3f} "
                f"fmt={agg['fmt_rate']:.2f} acc={agg['mean_r_acc']:.2f} part={agg['mean_r_part']:.2f} "
                f"zero_adv={agg['frac_zero_adv']:.2f} uniq={agg['uniq_text_frac']:.2f} "
                + (f"bce={agg['direct_bce']:.4f}" if not cfg.dual_adapter else f"kl={agg['kl_loss']:.4f}")
                + (f" | val_auc={val_auc:.4f}" if val_auc != "" else "")
                + (f" part_bacc={val_pb:.3f} n_txt={val_nd}" if val_pb != "" else ""),
                file=sys.stderr,
            )
    pb.close()

    if not (run_dir / "best").exists():
        model.save_trainable(run_dir / "best")
    write_json_atomic({
        "stage": f"stage2_grpo_{cfg.grpo_mode}",
        "s2_warmup_steps": n_2a,
        "opt_steps": cfg.grpo_steps,
        "best": best_meta,
    }, run_dir / "done.flag")
    return run_dir
