"""CLI thống nhất cho `detector/mllm`:
    python -m mllm.cli smoke    --config configs/mllm/qwen3vl_4b_s1.yaml --steps 5
    python -m mllm.cli train-s1 --config configs/mllm/qwen3vl_4b_s1.yaml
    python -m mllm.cli train-s2 --config configs/mllm/qwen3vl_4b_s2_cf.yaml
    python -m mllm.cli eval     --run checkpoints/mllm/qwen3vl_4b_s1 --datasets val,ffpp_test,celebdf [--rep-test]
    python -m mllm.cli infer    --run checkpoints/mllm/qwen3vl_4b_s2_cf --image <path>

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ffd.cli import parse_sets


def _load_cfg(path, sets):
    from .config import load_mllm_config

    try:
        return load_mllm_config(path, parse_sets(sets))
    except (ValueError, OSError) as e:
        raise SystemExit(f"Lỗi MLLMConfig: {e}") from e


def _cmd_smoke(a):
    import torch
    from .data import compute_intra_rep_part_weights
    from .model import CompFFDMLLM, RATIONALE_PROMPTS, load_tokenizer
    from .rewards import VALID_REGIONS, parse_response
    import pandas as pd

    cfg = _load_cfg(a.config, a.set)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[smoke] device={dev}, family={cfg.vlm_family}, vlm={cfg.vlm_name}, fusion={cfg.fusion_mode}, "
        f"img_sz={cfg.vlm_image_size}, vision_lora={list(cfg.vision_lora_targets)}(k={cfg.vision_lora_last_k}), "
        f"dual_adapter={cfg.dual_adapter}, part_probing={cfg.use_part_probing}",
        flush=True,
    )
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    tok = load_tokenizer(cfg)
    model = CompFFDMLLM(cfg, tokenizer=tok, device=dev)
    t_load = time.perf_counter() - t0
    model.set_active_adapter("det")
    groups = model.trainable_param_groups(cfg.lr_proj, cfg.lr_lora, cfg.weight_decay, lr_vision_lora=cfg.lr_vision_lora)
    n_train = sum(p.numel() for g in groups for p in g["params"])
    print(
        f"[smoke] loaded ({model.adapter.family}, fusion={model.fusion_mode}) in {t_load:.1f}s | "
        f"trainable_det={n_train:,} | img_tokens={model.adapter.n_image_tokens} | "
        f"forensic_tokens={model.n_forensic_tokens} | vlm_sz={getattr(model.adapter, 'img_size', None)}",
        flush=True,
    )

    opt = torch.optim.AdamW(groups)
    vlm_sz = getattr(model.adapter, "img_size", 224) if (cfg.vlm_native_resize and model.adapter.has_vision) else None
    w_pos, w_neg, w_real = compute_intra_rep_part_weights(pd.DataFrame({"source": ["rep"], "regions": ["mouth+skin"]}))
    w_pos, w_neg = w_pos.to(dev), w_neg.to(dev)

    model.train()
    n_steps = int(a.steps)
    t_s1, n_mb_timed = time.perf_counter(), 0
    t_first = 0.0
    for step_i in range(n_steps):
        if step_i == 1:  # bỏ bước đầu (khởi tạo CUDA/autotune) khỏi phép đo khi có >= 2 bước
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_first = time.perf_counter() - t_s1
            t_s1, n_mb_timed = time.perf_counter(), 0
            if getattr(a, "profile", False):
                model._s1_prof = {}
        x = torch.rand(cfg.batch_size, 3, 224, 224, device=dev)
        x_vlm = torch.rand(cfg.batch_size, 3, vlm_sz, vlm_sz, device=dev) if vlm_sz is not None else None
        # Micro-batch thường (real/rep có GT vùng: chạy Part-BCE) + micro-batch raw fake (chạy MIL) mỗi bước,
        # để peak_vram_s1 phủ cả hai nhánh loss.
        batches = [(False, 0.5 if cfg.use_part_probing else 1.0)]
        if cfg.use_part_probing:
            batches.append((True, 0.5))
        opt.zero_grad(set_to_none=True)
        for is_mil, scale in batches:
            if is_mil:
                y_soft = torch.ones(cfg.batch_size, device=dev)
                y_hard = torch.ones(cfg.batch_size, dtype=torch.long, device=dev)
                has_pgt = torch.zeros(cfg.batch_size, dtype=torch.bool, device=dev)
                is_rep = torch.zeros(cfg.batch_size, dtype=torch.bool, device=dev)
            else:
                y_soft = torch.randint(0, 2, (cfg.batch_size,), device=dev).float()
                y_hard = y_soft.long()
                has_pgt = torch.ones(cfg.batch_size, dtype=torch.bool, device=dev)
                is_rep = (y_hard == 1)
            part_t = torch.zeros(cfg.batch_size, len(VALID_REGIONS), device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else _null_ctx():
                model.backward_direct_parts_detached(
                    x, y_soft, y_hard, part_t, has_pgt, w_pos, w_neg,
                    is_rep=is_rep, w_real=w_real, x_vlm=x_vlm, loss_scale=scale,
                )
            n_mb_timed += 1
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt_s1 = (time.perf_counter() - t_s1) / max(1, n_mb_timed)  # giây / micro-batch (không tính bước khởi động)
    prof = getattr(model, "_s1_prof", None)
    model._s1_prof = None
    if cfg.s1_compile:
        from torch._dynamo.utils import counters as _dc
        print(
            f"[smoke] s1_compile backend={cfg.s1_compile_backend} mode={cfg.s1_compile_mode} | "
            f"unique_graphs={_dc['stats'].get('unique_graphs', 0)} | "
            f"graph_breaks={sum(_dc['graph_break'].values())} | bước đầu (gồm compile) {t_first:.1f}s",
            flush=True,
        )
        for reason, cnt in list(_dc["graph_break"].items())[:5]:
            print(f"[smoke]   graph_break x{cnt}: {str(reason)[:160]}", flush=True)
    if prof:
        nmb = max(1, n_mb_timed)
        print(f"[smoke] S1 profile (prefix_kv={model._prefix_kv_train_enabled({'image': None})}, s/mb, "
              f"tổng đo {dt_s1:.3f}):", flush=True)
        for k, v in sorted(prof.items(), key=lambda kv: -kv[1]):
            print(f"[smoke]   {k:<22s} {v / nmb:7.3f}  ({100.0 * v / nmb / max(dt_s1, 1e-9):5.1f}%)", flush=True)
        rest = dt_s1 - sum(prof.values()) / nmb
        print(f"[smoke]   {'other (opt, loss, ...)':<22s} {rest:7.3f}  ({100.0 * rest / max(dt_s1, 1e-9):5.1f}%)", flush=True)
    peak_s1_mb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 2)) if dev.type == "cuda" else 0.0

    # Stage 2b rollout & GRPO trên adapter "explain" (hoặc "det" nếu dual_adapter=False)
    target_ad = "explain" if cfg.dual_adapter else "det"
    model.set_active_adapter(target_ad)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    model.snapshot_reference(adapter_name=target_ad)
    model.train()
    opt2 = torch.optim.AdamW(model.trainable_param_groups(cfg.grpo_lr_proj, cfg.grpo_lr_lora, cfg.weight_decay))
    opt2.zero_grad(set_to_none=True)

    from .train_stage2_grpo import _grpo_triplet_step
    item = {"real_image": torch.rand(3, 224, 224), "rep_image": torch.rand(3, 224, 224),
            "fake_image": torch.rand(3, 224, 224), "regions": "mouth"}
    if vlm_sz is not None:
        item.update({
            "real_vlm_image": torch.rand(3, vlm_sz, vlm_sz),
            "rep_vlm_image": torch.rand(3, vlm_sz, vlm_sz),
            "fake_vlm_image": torch.rand(3, vlm_sz, vlm_sz),
        })
    t_s2 = time.perf_counter()
    s2 = _grpo_triplet_step(model, item, cfg, dev, RATIONALE_PROMPTS[0], loss_scale=1.0 / cfg.grpo_grad_accum)
    dt_s2 = time.perf_counter() - t_s2
    opt2.zero_grad(set_to_none=True)
    peak_s2_mb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 2)) if dev.type == "cuda" else 0.0
    total_mb = (torch.cuda.get_device_properties(dev).total_memory / (1024 ** 2)) if dev.type == "cuda" else 0.0

    x1 = torch.rand(1, 3, 224, 224, device=dev)
    xv1 = torch.rand(1, 3, vlm_sz, vlm_sz, device=dev) if vlm_sz is not None else None
    with torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else _null_ctx():
        roll = model.generate_rationale(
            x1, [RATIONALE_PROMPTS[0]], x_vlm=xv1, num_return_sequences=1,
            do_sample=False, max_new_tokens=min(48, cfg.grpo_max_new_tokens),
        )
    print(
        f"[smoke] S1 ({dt_s1:.2f}s/mb, bs={cfg.batch_size}) | peak_vram_s1={peak_s1_mb:.0f} MB | "
        f"sample_fmt_ok={parse_response(roll['texts'][0]).format_ok}",
        flush=True,
    )
    print(
        f"[smoke] S2 GRPO (M=3, G={cfg.grpo_group_size}, max_new_tokens={cfg.grpo_max_new_tokens}) = {dt_s2:.1f}s | "
        f"peak_vram_s2={peak_s2_mb:.0f} MB / {total_mb:.0f} MB | kl={s2['kl_loss']:.4f}",
        flush=True,
    )
    print(f"[smoke] sample output[0]: {roll['texts'][0][:220]}", flush=True)


def _cmd_train_s1(a):
    from .eval_mllm import evaluate_mllm_run
    from .train_stage1 import train_stage1

    cfg = _load_cfg(a.config, a.set)
    run = train_stage1(cfg, force=a.force)
    print(run)
    if not a.no_eval:
        print(evaluate_mllm_run(run, datasets=("val", "ffpp_test", "celebdf")))


def _cmd_train_s2(a):
    from .eval_mllm import evaluate_mllm_run
    from .train_stage2_grpo import train_stage2_grpo

    cfg = _load_cfg(a.config, a.set)
    run = train_stage2_grpo(cfg, force=a.force)
    print(run)
    if not a.no_eval:
        has_rep_test = (Path(cfg.data_root) / "ffpp" / "manifest_aug_test.parquet").exists()
        print(evaluate_mllm_run(run, datasets=("val", "ffpp_test", "celebdf"), eval_rep_test=has_rep_test))


def _cmd_eval(a):
    from .eval_mllm import evaluate_mllm_run

    datasets = tuple(x.strip() for x in a.datasets.split(",") if x.strip())
    out = evaluate_mllm_run(
        a.run, data_root=a.data_root, specialist_run=a.specialist_run,
        datasets=datasets, eval_rep_test=a.rep_test, max_rep_pairs=a.max_rep_pairs,
        batch_size=a.batch_size, ckpt=a.ckpt,
    )
    print(out)


def _cmd_infer(a):
    import torch
    from ffd.data.transforms import eval_transform
    from ffd.io_utils import read_image
    from .data import dual_eval_transform, format_part_conditioned_prompt
    from .eval_mllm import _cfg_from_run_info
    from .model import CompFFDMLLM, RATIONALE_PROMPTS, load_tokenizer
    from .rewards import VALID_REGIONS, parse_response

    run = Path(a.run)
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    cfg = _cfg_from_run_info(info, specialist_run=a.specialist_run)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(cfg)
    model = CompFFDMLLM(cfg, tokenizer=tok, device=dev)
    best_dir = run / "best"
    avail = model.available_adapters_in_ckpt(best_dir)
    model.load_trainable(best_dir)
    model.eval()

    raw_img = read_image(Path(a.image))
    if cfg.vlm_native_resize and model.adapter.has_vision:
        x_spec, x_vlm = dual_eval_transform(raw_img, getattr(model.adapter, "img_size", 512))
        x = x_spec.unsqueeze(0).to(dev)
        xv = x_vlm.unsqueeze(0).to(dev)
    else:
        x = eval_transform(raw_img).unsqueeze(0).to(dev)
        xv = None

    with torch.inference_mode():
        if cfg.dual_adapter and hasattr(model.vlm, "peft_config") and "det" in model.vlm.peft_config:
            model.set_active_adapter("det")
        with torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else _null_ctx():
            if cfg.use_part_probing:
                dp = model.forward_direct_parts(x, x_vlm=xv, use_prefix_cache=True)
                logit = float(dp["logit"].item())
                prob = float(dp["probs"]["global"].item())
                part_probs = {r: float(dp["probs"][r].item()) for r in VALID_REGIONS}
                max_part_prob = float(torch.sigmoid(dp["max_part_logit"]).item())
                probe_dict = {"global": prob, **part_probs}
            else:
                d_out = model.forward_direct_logit(x, x_vlm=xv)
                logit = float(d_out["logit"].item())
                prob = float(torch.sigmoid(d_out["logit"]).item())
                part_probs = None
                max_part_prob = None
                probe_dict = {"global": prob}

        txt, pr = None, None
        if (not cfg.dual_adapter) or ("explain" in avail):
            if cfg.dual_adapter and hasattr(model.vlm, "peft_config") and "explain" in model.vlm.peft_config:
                model.set_active_adapter("explain")
            p_rat = (
                format_part_conditioned_prompt(RATIONALE_PROMPTS[0], probe_dict)
                if (cfg.part_conditioned_rationale and cfg.use_part_probing)
                else RATIONALE_PROMPTS[0]
            )
            with torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else _null_ctx():
                rat = model.generate_rationale(
                    x, [p_rat], x_vlm=xv, num_return_sequences=1,
                    do_sample=False, max_new_tokens=cfg.grpo_max_new_tokens,
                )
            txt = rat["texts"][0]
            pr = parse_response(txt)

    res = {
        "image": str(a.image),
        "direct_logit": logit,
        "direct_prob_fake": prob,
        "max_part_prob_fake": max_part_prob,
        "part_probs": part_probs,
        "rationale_text": txt,
        "format_ok": pr.format_ok if pr is not None else None,
        "answer": pr.answer if pr is not None else None,
        "pred_regions": sorted(pr.pred_regions) if pr is not None else None,
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))


class _null_ctx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m mllm.cli", description="CompFFD-Reason MLLM CLI")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--no-progress", action="store_true", help="tắt thanh tiến trình (stderr)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_sm = sub.add_parser("smoke", parents=[common], help="Kiểm tra tải model, VRAM đỉnh và tốc độ (5 bước Stage 1 + 1 rollout GRPO)")
    p_sm.add_argument("--config", required=True)
    p_sm.add_argument("--steps", type=int, default=5)
    p_sm.add_argument("--profile", action="store_true", help="in thời gian từng đoạn Stage 1 (có synchronize, chậm hơn chút)")
    p_sm.add_argument("--set", action="append", default=[])
    p_sm.set_defaults(fn=_cmd_smoke)

    p_s1 = sub.add_parser("train-s1", parents=[common], help="Huấn luyện Stage 1: Specialist-Generalist Alignment")
    p_s1.add_argument("--config", required=True)
    p_s1.add_argument("--force", action="store_true")
    p_s1.add_argument("--no-eval", action="store_true")
    p_s1.add_argument("--set", action="append", default=[])
    p_s1.set_defaults(fn=_cmd_train_s1)

    p_s2 = sub.add_parser("train-s2", parents=[common], help="Huấn luyện Stage 2: Counterfactual / Outcome-only GRPO")
    p_s2.add_argument("--config", required=True)
    p_s2.add_argument("--force", action="store_true")
    p_s2.add_argument("--no-eval", action="store_true")
    p_s2.add_argument("--set", action="append", default=[])
    p_s2.set_defaults(fn=_cmd_train_s2)

    p_ev = sub.add_parser("eval", parents=[common], help="Chấm Direct Mode (AUC/ECE/bACC/FPR@95) + tùy chọn Rationale Mode trên rep_test")
    p_ev.add_argument("--run", required=True)
    p_ev.add_argument("--datasets", default="val,ffpp_test,celebdf")
    p_ev.add_argument("--data-root", default=None)
    p_ev.add_argument("--specialist-run", default=None)
    p_ev.add_argument("--rep-test", action="store_true")
    p_ev.add_argument("--max-rep-pairs", type=int, default=None)
    p_ev.add_argument("--batch-size", type=int, default=None)
    p_ev.add_argument("--ckpt", default="best",
                      help="thư mục checkpoint trong run (best, best_1a, last, last_1a); khác best thì file kết quả có hậu tố _<ckpt>")
    p_ev.set_defaults(fn=_cmd_eval)

    p_in = sub.add_parser("infer", parents=[common], help="Suy luận 2 chế độ (Direct + Rationale) cho 1 ảnh crop mặt")
    p_in.add_argument("--run", required=True)
    p_in.add_argument("--image", required=True)
    p_in.add_argument("--specialist-run", default=None)
    p_in.set_defaults(fn=_cmd_infer)

    a = p.parse_args(argv)
    from ffd import progress

    progress.ENABLED = not a.no_progress
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
