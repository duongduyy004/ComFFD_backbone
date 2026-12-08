"""CLI: python -m ffd.cli {main,train,eval,calib,smoke,bench,gpucheck,diagnose,lora-scale}.

Thứ tự dùng: smoke -> main (2 arm raw, raw_rep; lr, p_jpeg lấy từ config).
Import nặng (torch, model) để trễ trong từng lệnh, nên lỗi tham số thất bại nhanh.
CLI không truyền allow_cpu (train thật cần CUDA). `--set k=v` đi qua load_train_config (khóa lạ bị từ chối).
Trạng thái: chưa chạy thử trên GPU.
"""
from __future__ import annotations

import argparse
import sys


def _scalar(v: str, yaml):
    for f in (int, float):  # YAML 1.1 đọc '1e-4' thành chuỗi, nên thử số trước
        try:
            return f(v)
        except ValueError:
            pass
    return yaml.safe_load(v)


def parse_sets(items) -> dict:
    """['lr=1e-4', 'arm=raw'] -> {'lr': 1e-4, 'arm': 'raw'}; giá trị parse bằng YAML (số, bool, chuỗi, list)."""
    import yaml

    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep or not k:
            raise ValueError(f"--set phải dạng k=v, nhận {it!r}")
        out[k.strip()] = _scalar(v, yaml)
    return out


def _load_cfg(config, sets):
    import yaml

    from .config import load_train_config

    try:
        return load_train_config(config, parse_sets(sets))
    except (ValueError, yaml.YAMLError, OSError) as e:
        raise SystemExit(f"Lỗi config: {e}") from e


def _cmd_main(a):
    from . import experiment

    cfg = _load_cfg(a.config, a.set)
    try:
        print(experiment.run_main(cfg, B=a.B))
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"Lỗi main: {e}") from e


def _cmd_train(a):
    import gc

    from .config import run_name_of
    from .train import train

    cfg = _load_cfg(a.config, a.set)
    run = train(cfg, resume=a.resume, force=a.force)  # không allow_cpu
    print(run)
    if a.no_eval:
        return
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
    from .evaluate import evaluate_run

    datasets = ("val",) if str(run_name_of(cfg)).startswith("pilot/") else EVAL_DATASETS
    try:
        print(evaluate_run(run, datasets=datasets))
    except ValueError as e:
        raise SystemExit(f"Lỗi eval: {e}") from e


EVAL_DATASETS = ("val", "ffpp_test", "celebdf")
_HELD_OUT = ("ffpp_test", "celebdf")


def _cmd_eval(a):
    import json
    from pathlib import Path

    run = Path(a.run)
    datasets = tuple(x.strip() for x in a.datasets.split(",") if x.strip())
    bad = [x for x in datasets if x not in EVAL_DATASETS]
    if bad or not datasets:
        raise SystemExit(f"Lỗi eval: --datasets không hợp lệ {bad}; chỉ {list(EVAL_DATASETS)} (không rỗng)")
    if (run / "result.json").exists() and not a.force:
        raise SystemExit(f"Lỗi eval: {run / 'result.json'} đã có; dùng --force để chấm lại và ghi đè")
    info_p = run / "run_info.json"
    if info_p.exists():  # thiếu run_info -> evaluate_run báo lỗi
        info = json.loads(info_p.read_text(encoding="utf-8"))
        name = (info.get("config") or {}).get("run_name") or info.get("run_name") or ""
        held = [x for x in datasets if x in _HELD_OUT]
        if str(name).startswith("pilot/") and held:  # run pilot cũ (trước 16/11) trên đĩa: vẫn chỉ val
            raise SystemExit(f"Lỗi eval: run pilot ({name}) chỉ được chấm val, không chấm {held} (chống leakage); "
                             "dùng --datasets val")
    from .evaluate import evaluate_run

    try:
        print(evaluate_run(run, data_root=a.data_root, datasets=datasets))
    except ValueError as e:
        raise SystemExit(f"Lỗi eval: {e}") from e


def _cmd_calib(a):
    from pathlib import Path

    from . import calib

    try:
        print(calib.calibrate_run(Path(a.run)))
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"Lỗi calib: {e}") from e


def _cmd_diagnose(a):
    from .diagnose import diagnose

    try:
        print(diagnose(a.ckpt_root, data_root=a.data_root, n_per_kind=a.n, batch_size=a.batch_size,
                       num_workers=a.num_workers))
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"Lỗi diagnose: {e}") from e


def _cmd_lora_scale(a):
    from pathlib import Path

    from . import lora_scale

    try:
        getattr(lora_scale, a.stage)(Path(a.run), data_root=a.data_root, batch_size=a.batch_size)
    except ValueError as e:
        raise SystemExit(f"Lỗi lora-scale: {e}") from e


def _cmd_smoke(a):
    import json

    from .smoke import smoke

    cfg = _load_cfg(a.config, a.set)
    try:
        p = smoke(cfg, a.steps)
    except ValueError as e:
        raise SystemExit(f"Lỗi smoke: {e}") from e
    print(p)
    print(p.read_text(encoding="utf-8"))
    print(f"model_commit (ghim vào config là model_revision): {json.loads(p.read_text(encoding='utf-8'))['model_commit']}")


def _cmd_bench(a):
    from .bench import bench

    cfg = _load_cfg(a.config, a.set)
    try:
        p = bench(cfg, steps=a.steps, warmup=a.warmup, variants=tuple(a.variants.split(",")), profile=a.profile)
    except ValueError as e:
        raise SystemExit(f"Lỗi bench: {e}") from e
    print(p)
    print(p.read_text(encoding="utf-8"))


def _cmd_gpucheck(a):
    from .gpucheck import gpucheck

    cfg = _load_cfg(a.config, a.set)
    try:
        p, failed = gpucheck(cfg, steps=a.steps, with_compile=a.compile, ref=a.ref, real=not a.no_real,
                             e2e=not a.no_e2e)
    except (ValueError, RuntimeError) as e:
        raise SystemExit(f"Lỗi gpucheck: {e}") from e
    print(p)
    if failed:
        raise SystemExit("gpucheck: có FAIL, KHÔNG chạy thật trước khi xem gpucheck.json")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ffd.cli")
    sp = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--no-progress", action="store_true", help="tắt thanh tiến trình (stderr)")

    def with_config(name, fn, help_):
        s = sp.add_parser(name, parents=[common], help=help_)
        s.add_argument("--config", required=True)
        s.add_argument("--set", action="append", default=[], metavar="k=v")
        s.set_defaults(fn=fn)
        return s

    m = with_config("main", _cmd_main, "train + eval raw, raw_rep (arm đã có result.json thì bỏ qua) "
                    "-> videoboot, realfp, summary.{json,md} theo tiêu chí ghi trước")
    m.add_argument("--B", type=int, default=4000, help="số vòng bootstrap")
    t = with_config("train", _cmd_train, "train và tự động eval best.pt của một run (<ckpt_root>/<run_name>)")
    t.add_argument("--resume", action="store_true", help="chạy tiếp từ last.pt")
    t.add_argument("--force", action="store_true", help="xóa kết quả cũ của run rồi chạy lại")
    t.add_argument("--no-eval", action="store_true", help="chỉ train, bỏ qua bước tự động eval sau khi train xong")
    s = with_config("smoke", _cmd_smoke, "vài bước train backbone thật trên GPU: giây/bước, VRAM đỉnh, ảnh mẫu")
    s.add_argument("--steps", type=int, default=50)
    b = with_config("bench", _cmd_bench, "đo giây/bước train (eager vs torch.compile) và ảnh/giây val trên GPU, "
                    "ảnh ngẫu nhiên -> <ckpt_root>/bench/bench.json")
    b.add_argument("--steps", type=int, default=30)
    b.add_argument("--warmup", type=int, default=5, help="số bước bỏ khỏi thời gian (compile biên dịch ở đây)")
    b.add_argument("--variants", default="eager,compile", help="eager,compile (cách nhau bởi dấu phẩy)")
    b.add_argument("--profile", action="store_true", help="ghi bảng kernel tốn thời gian nhất (torch.profiler)")
    g = with_config("gpucheck", _cmd_gpucheck, "trước khi chạy thật: so code mới với hành vi trước 08/12/2026 trên "
                    "GPU (backbone thật + e2e CLIP tí hon) -> <ckpt_root>/gpucheck/gpucheck.json")
    g.add_argument("--steps", type=int, default=20, help="số bước tối ưu ở phép so quỹ đạo (phần A)")
    g.add_argument("--compile", action="store_true", help="thêm biến thể torch.compile (cần triton)")
    g.add_argument("--ref", default="4f10793", help="commit code tham chiếu cho phần e2e (git archive)")
    g.add_argument("--no-real", action="store_true", help="bỏ phần A (backbone thật)")
    g.add_argument("--no-e2e", action="store_true", help="bỏ phần B (e2e CLIP tí hon so với --ref)")

    e = sp.add_parser("eval", parents=[common], help="chấm best.pt của một run -> result.json")
    e.add_argument("--run", required=True)
    e.add_argument("--data-root", default=None, help="data_root trên máy eval (khác máy train); dữ liệu phải trùng hash")
    e.add_argument("--datasets", default=",".join(EVAL_DATASETS),
                   help="danh sách cách nhau bởi dấu phẩy (val,ffpp_test,celebdf); run pilot cũ chỉ được val")
    e.add_argument("--force", action="store_true", help="ghi đè result.json đã có")
    e.set_defaults(fn=_cmd_eval)

    ca = sp.add_parser("calib", parents=[common],
                       help="Arm 5: fit T, tau (Youden) CHỈ trên scores_val rồi áp cho test/Celeb-DF + top-k video "
                            "-> result_calib.json (không cần GPU)")
    ca.add_argument("--run", required=True)
    ca.set_defaults(fn=_cmd_calib)

    ls = sp.add_parser("lora-scale", parents=[common],
                       help="thu nhỏ LoRA lúc inference: select (chỉ FF++ val, chọn alpha) rồi final (test + Celeb-DF)")
    ls.add_argument("stage", choices=["select", "final"])
    ls.add_argument("--run", required=True)
    ls.add_argument("--data-root", default=None)
    ls.add_argument("--batch-size", type=int, default=32)
    ls.set_defaults(fn=_cmd_lora_scale)

    g = sp.add_parser("diagnose", parents=[common], help="chẩn đoán raw_rep so với raw -> <ckpt_root>/diagnose/")
    g.add_argument("--ckpt-root", required=True)
    g.add_argument("--data-root", default=None, help="data_root trên máy này (mặc định: theo run_info)")
    g.add_argument("--n", type=int, default=2000, help="số ảnh rep lấy mẫu")
    g.add_argument("--batch-size", type=int, default=128)
    g.add_argument("--num-workers", type=int, default=8)
    g.set_defaults(fn=_cmd_diagnose)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "train" and a.resume and a.force:
        raise SystemExit("Không dùng --resume và --force cùng lúc (resume giữ tiến độ, force xóa hết).")
    from . import progress

    progress.ENABLED = not a.no_progress
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
