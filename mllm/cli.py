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
    import torch.nn.functional as F
    from .model import CompFFDMLLM, RATIONALE_PROMPTS, load_tokenizer
    from .rewards import parse_response

    cfg = _load_cfg(a.config, a.set)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[smoke] device={dev}, family={cfg.vlm_family}, class={cfg.vlm_class}, vlm={cfg.vlm_name}, quant_4bit={cfg.quant_4bit}, specialist={cfg.use_specialist}", flush=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    tok = load_tokenizer(cfg)
    model = CompFFDMLLM(cfg, tokenizer=tok, device=dev)
    t_load = time.perf_counter() - t0
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[smoke] loaded ({model.adapter.family}) in {t_load:.1f}s | trainable={n_train:,} | img_tokens={model.adapter.n_image_tokens} | forensic_tokens={model.n_forensic_tokens}", flush=True)

    opt = torch.optim.AdamW(model.trainable_param_groups(cfg.lr_proj, cfg.lr_lora, cfg.weight_decay))
    model.train()
    t_s1 = time.perf_counter()
    for step in range(int(a.steps)):
        x = torch.rand(cfg.batch_size, 3, 224, 224, device=dev)
        y = torch.randint(0, 2, (cfg.batch_size,), device=dev).float()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else _null_ctx():
            out = model.forward_direct_logit(x)
            loss = F.binary_cross_entropy_with_logits(out["logit"], y)
        loss.backward()
        opt.step()
    dt_s1 = (time.perf_counter() - t_s1) / max(1, int(a.steps))

    # Thử 1 lần rollout Rationale Mode (G = grpo_group_size)
    t_gen = time.perf_counter()
    x1 = torch.rand(1, 3, 224, 224, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else _null_ctx():
        roll = model.generate_rationale(
            x1, [RATIONALE_PROMPTS[0]], num_return_sequences=cfg.grpo_group_size,
            do_sample=True, temperature=1.0, max_new_tokens=min(48, cfg.grpo_max_new_tokens),
        )
    dt_gen = time.perf_counter() - t_gen
    peak_s1_mb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 2)) if dev.type == "cuda" else 0.0

    # 1 bước GRPO Stage 2 ĐẦY ĐỦ (rollout M=3 x G, policy + π_ref logprobs, backward, Direct anchor) với độ dài sinh
    # tối đa `grpo_max_new_tokens` -> đo VRAM đỉnh thật của Stage 2 trước khi train.
    from .train_stage2_grpo import _grpo_triplet_step

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    model.snapshot_reference()
    model.train()
    opt.zero_grad(set_to_none=True)
    t_s2 = time.perf_counter()
    item = {"real_image": torch.rand(3, 224, 224), "rep_image": torch.rand(3, 224, 224),
            "fake_image": torch.rand(3, 224, 224), "regions": "mouth"}
    s2 = _grpo_triplet_step(model, item, cfg, dev, RATIONALE_PROMPTS[0], loss_scale=1.0 / cfg.grpo_grad_accum)
    dt_s2 = time.perf_counter() - t_s2
    opt.zero_grad(set_to_none=True)
    peak_s2_mb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 2)) if dev.type == "cuda" else 0.0
    total_mb = (torch.cuda.get_device_properties(dev).total_memory / (1024 ** 2)) if dev.type == "cuda" else 0.0
    print(
        f"[smoke] OK | s1={dt_s1:.2f}s/mb (bs={cfg.batch_size}) | rollout(G={cfg.grpo_group_size})={dt_gen:.2f}s | "
        f"peak_vram_s1={peak_s1_mb:.0f} MB | sample_fmt_ok={parse_response(roll['texts'][0]).format_ok}",
        flush=True,
    )
    print(
        f"[smoke] GRPO step (M=3, G={cfg.grpo_group_size}, max_new_tokens={cfg.grpo_max_new_tokens}) = {dt_s2:.1f}s | "
        f"peak_vram_s2={peak_s2_mb:.0f} MB / {total_mb:.0f} MB | kl={s2['kl_loss']:.4f} (bước đầu sau snapshot phải ~0)",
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
    from .eval_mllm import _cfg_from_run_info
    from .model import CompFFDMLLM, RATIONALE_PROMPTS, load_tokenizer
    from .rewards import parse_response

    run = Path(a.run)
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    cfg = _cfg_from_run_info(info, specialist_run=a.specialist_run)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(cfg)
    model = CompFFDMLLM(cfg, tokenizer=tok, device=dev)
    model.load_trainable(run / "best")
    model.eval()

    x = eval_transform(read_image(Path(a.image))).unsqueeze(0).to(dev)
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else _null_ctx():
            d_out = model.forward_direct_logit(x)
            logit = float(d_out["logit"].item())
            prob = float(torch.sigmoid(d_out["logit"]).item())
            rat = model.generate_rationale(
                x, [RATIONALE_PROMPTS[0]], num_return_sequences=1,
                do_sample=False, max_new_tokens=cfg.grpo_max_new_tokens,
            )
    txt = rat["texts"][0]
    pr = parse_response(txt)
    res = {
        "image": str(a.image),
        "direct_logit": logit,
        "direct_prob_fake": prob,
        "rationale_text": txt,
        "format_ok": pr.format_ok,
        "answer": pr.answer,
        "pred_regions": sorted(pr.pred_regions),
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
