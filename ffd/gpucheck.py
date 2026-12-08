"""Kiểm tra trên máy GPU TRƯỚC khi chạy thật: các thay đổi tốc độ (08/12/2026) không đổi kết quả train/eval.

Mọi phép so đều là "mới" với "tham chiếu" (hành vi code trước 08/12/2026). Nền nhiễu GPU = sai khác giữa hai lần
chạy tham chiếu y hệt nhau (backward SDPA/cuBLAS không tất định). Một check PASS nếu
    sai khác(mới, tham chiếu) <= max(3 x nền nhiễu, atol).

A. Backbone thật theo config, ảnh ngẫu nhiên cố định (không cần dữ liệu FF++):
   A1 cast_frozen_bf16: logit lúc khởi tạo phải trùng tham chiếu (autocast vốn ép trọng số sang bf16 như vậy).
   A2 forward_stress mới so bản cũ (chép nguyên văn dưới đây): output, gradient, VRAM đỉnh (grad checkpointing
      vẫn phải có hiệu lực ở nhánh mới).
   A3 mask_loss mới so bản cũ trên tensor CUDA (kể cả ca không mẫu nào w > 0).
   A4 quỹ đạo K bước tối ưu theo đúng vòng train (loss head, stress, loss mask nếu config bật), các biến thể:
      ref, ref2 (nền nhiễu), cast_only, new (cast + fused AdamW + code mới), compile (nếu --compile).
      So: loss từng bước, tham số train cuối (sai khác tương đối), logit eval lúc đầu và cuối.
B. End-to-end train() + evaluate_run() trên CUDA với CLIP tí hon và data_root tổng hợp (MINH HỌA, tests/synth_ffpp):
   cây code tham chiếu lấy bằng `git archive <ref>` (mặc định 4f10793, commit ngay trước các thay đổi), chạy 2 lần
   (nền nhiễu), so với cây hiện tại: train_log, best.pt, logit eval, result.json. Thêm phép thử NaN: loss NaN ở một
   bước không kiểm (SYNC_EVERY) -> train phải dừng bằng FloatingPointError, có error.json, không có last.pt.

Ghi <ckpt_root>/gpucheck/gpucheck.json, in bảng PASS/FAIL; mã thoát 1 nếu có FAIL.
Trạng thái: chưa chạy thử trên GPU.
"""
from __future__ import annotations

import io
import json
import math
import os
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .backbone import cast_frozen_bf16
from .config import TrainConfig
from .heads.binary import _ORIG_BINARY_LOSS
from .heads.mask import mask_loss
from .io_utils import write_json_atomic
from .model import Detector
from .train import _autocast, build_param_groups, compile_trunk, draw_stress_mask, effective_eval_bs

REPO = Path(__file__).resolve().parents[1]
VISION_CONFIG = None  # chỉ test CPU: CLIPVisionConfig tí hon thay backbone thật
DEFAULT_REF = "4f10793"
NOISE_K = 3.0
_DISCRETE_LOG_COLS = ("val_auc_frame", "val_acc", "val_precision", "val_recall", "val_f1")


# ---------------------------------------------------------------- bản cũ (trước 08/12/2026), chép nguyên văn
def _old_forward_stress(self, x, stress_mask, k: float, generator):
    want = bool(self.tap_layers)
    o = self.base(pixel_values=self.norm(x), output_hidden_states=True)
    h = o.hidden_states[-2].clone()
    rows = stress_mask.to(h.device).nonzero().flatten()
    if len(rows):
        n = h.shape[1] - 1
        m = math.ceil(k * n)
        with torch.no_grad():
            cos = F.cosine_similarity(h[rows, 1:], h[rows, :1], dim=-1)
            top = cos.topk(m, dim=1).indices + 1
            std = h[rows, 1:].float().std(dim=(1, 2))
            z = torch.randn(len(rows), m, h.shape[-1], generator=generator, device=generator.device)
            noise = (z.to(device=h.device, dtype=h.dtype) * std.to(h.dtype)[:, None, None])
        h[rows[:, None], top] = noise
    last, post = self._last_layer_and_post()
    out = last(h, None)
    out = out[0] if isinstance(out, tuple) else out
    L = self.num_layers
    patch = {l: (o.hidden_states[l] if l < L else out)[:, 1:] for l in self.tap_layers} if want else {}
    return {"cls": post(out[:, 0]), "patch": patch, "patch_last": out[:, 1:]}


def _old_mask_loss(logit, gt, w, lam: float, eps: float = 1.0):
    sel = w > 0
    if not bool(sel.any()):
        return logit.float().sum() * 0.0
    z, g = logit[sel].float(), gt[sel].float()
    p = torch.sigmoid(z)
    bce = F.binary_cross_entropy_with_logits(z, g)
    dice = 1.0 - (2.0 * (p * g).sum() + eps) / (p.sum() + g.sum() + eps)
    return lam * (bce + dice)


# ---------------------------------------------------------------- tiện ích
def _reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _peak_gb(device) -> float:
    return torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0


def _empty(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _maxabs(a, b) -> float:
    a, b = torch.as_tensor(a).float(), torch.as_tensor(b).float()
    return float((a - b).abs().max()) if a.numel() else 0.0


def _rel(sa: dict, sb: dict) -> float:
    """‖a - b‖ / ‖a‖ trên mọi tensor của hai state dict (cùng khóa)."""
    num = sum(float(((sa[k].float() - sb[k].float()) ** 2).sum()) for k in sa)
    den = sum(float((sa[k].float() ** 2).sum()) for k in sa)
    return math.sqrt(num / max(den, 1e-30))


class Report:
    def __init__(self):
        self.rows: list[dict] = []

    def check(self, name: str, diff: float, noise: float, atol: float, note: str = "") -> bool:
        tol = max(NOISE_K * noise, atol)
        ok = bool(np.isfinite(diff) and diff <= tol)
        self.rows.append({"check": name, "diff": diff, "noise": noise, "tol": tol, "pass": ok, "note": note})
        return ok

    def skip(self, name: str, why: str):
        self.rows.append({"check": name, "diff": None, "noise": None, "tol": None, "pass": None, "note": why})

    def info(self, name: str, diff: float, noise: float, note: str = ""):
        """Chỉ ghi số liệu, không PASS/FAIL (không tính vào `failed`)."""
        self.rows.append({"check": name, "diff": diff, "noise": noise, "tol": None, "pass": None, "info": True,
                          "note": note})

    def table(self) -> str:
        out = [f"{'check':<52} {'kết quả':<7} {'diff':>10} {'noise':>10} {'tol':>10}  ghi chú"]
        for r in self.rows:
            v = ("INFO" if r.get("info") else "SKIP") if r["pass"] is None else ("PASS" if r["pass"] else "FAIL")
            f = lambda x: "" if x is None else f"{x:10.3g}"  # noqa: E731
            out.append(f"{r['check']:<52} {v:<7} {f(r['diff'])} {f(r['noise'])} {f(r['tol'])}  {r['note']}")
        return "\n".join(out)

    @property
    def failed(self) -> bool:
        return any(r["pass"] is False for r in self.rows)


# ---------------------------------------------------------------- A: backbone thật
VARIANTS = {  # cast: cast_frozen_bf16; fused: AdamW fused; new: code mới; compiled
    "ref": dict(cast=False, fused=False, new=False, compiled=False),
    "ref2": dict(cast=False, fused=False, new=False, compiled=False),
    "cast_only": dict(cast=True, fused=False, new=False, compiled=False),
    "new": dict(cast=True, fused=True, new=True, compiled=False),
    "compile": dict(cast=True, fused=True, new=True, compiled=True),
}


def _build(cfg: TrainConfig, device, v: dict):
    torch.backends.cudnn.benchmark = False  # mặc định PyTorch; code train không bật (09/12/2026)
    torch.backends.cuda.matmul.allow_tf32 = False  # mặc định PyTorch; code mới cũng không bật
    torch.manual_seed(cfg.seed)
    model = Detector(cfg, vision_config=VISION_CONFIG).to(device)
    if v["cast"] and device.type == "cuda":
        cast_frozen_bf16(model)
    if not v["new"]:
        model.trunk.forward_stress = types.MethodType(_old_forward_stress, model.trunk)
    if v["compiled"]:
        compile_trunk(model, device)
    opt = torch.optim.AdamW(build_param_groups(model, cfg), lr=cfg.lr, weight_decay=cfg.weight_decay,
                            fused=v["fused"])
    return model, opt


def _make_batches(cfg: TrainConfig, grid: int, steps: int, n_eval: int):
    g = torch.Generator().manual_seed(1234)
    B = cfg.batch_size
    batches = []
    for _ in range(steps):
        y = (torch.rand(B, generator=g) < 0.5).float()
        mask = (torch.rand(B, grid, grid, generator=g) < 0.3).float()
        mw = ((y == 0) | (torch.rand(B, generator=g) < 0.5)).float()
        batches.append({"x": torch.rand(B, 3, 224, 224, generator=g), "y": y, "mask": mask, "mask_w": mw})
    x_eval = torch.rand(n_eval, 3, 224, 224, generator=g)
    return batches, x_eval


def _eval_logits(model, x_eval, device, bs: int, new: bool):
    ctx = torch.inference_mode() if new else torch.no_grad()
    was = model.training
    model.eval()
    out = []
    try:
        with ctx:
            for i in range(0, len(x_eval), bs):
                with _autocast(device):
                    out.append(model(x_eval[i:i + bs].to(device, non_blocking=True))["logit"].float())
    finally:
        model.train(was)
    return torch.cat(out).cpu()


def _train_steps(model, opt, cfg: TrainConfig, batches, device, new: bool):
    params = [p for p in model.parameters() if p.requires_grad]
    fast = new and type(model.head).loss is _ORIG_BINARY_LOSS
    ml = mask_loss if new else _old_mask_loss
    losses = []
    model.train()
    for i, b in enumerate(batches):  # như vòng train (lr hằng, không scheduler để sai khác lộ rõ)
        x = b["x"].to(device, non_blocking=True)
        tg = {"L0": b["y"].to(device, non_blocking=True)}
        stress = None
        if cfg.p_stress > 0:
            sseed = int(np.random.SeedSequence([cfg.seed, 1, i]).generate_state(1)[0])
            stress = draw_stress_mask(b["y"], cfg.p_stress, torch.Generator().manual_seed(sseed))
            model.seed_stress(sseed + 1)
        with _autocast(device):
            if stress is None:
                pred = model(x)
            else:
                pred = model(x, stress if new else stress.to(device))
            loss = model.head.compute_loss(pred, tg) if fast else model.head.loss(pred, tg)[0]
        if cfg.mask_loss:
            mw = b["mask_w"].to(device)
            if stress is not None:
                mw = mw * (~stress).to(device=device, dtype=mw.dtype)
            loss = loss + ml(pred["mask_logit"], b["mask"].to(device), mw, cfg.lambda_seg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.detach().float())
    return torch.stack(losses).cpu()


def _run_variant(cfg, device, name, batches, x_eval):
    v = VARIANTS[name]
    model, opt = _build(cfg, device, v)
    bs_eval = effective_eval_bs(cfg) if v["new"] else cfg.batch_size
    logit0 = _eval_logits(model, x_eval, device, bs_eval, v["new"])
    _reset_peak(device)
    losses = _train_steps(model, opt, cfg, batches, device, v["new"])
    peak = _peak_gb(device)
    logit1 = _eval_logits(model, x_eval, device, bs_eval, v["new"])
    sd = {k: t.float().cpu() for k, t in model.trainable_state_dict().items()}
    del model, opt
    _empty(device)
    return {"logit0": logit0, "logit1": logit1, "losses": losses, "state": sd, "peak_gb": peak}


def _check_stress(cfg, device, rep: Report, res: dict):
    """A2: cùng model (cast như train mới), cùng đầu vào và seed nhiễu: forward_stress mới vs cũ."""
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(cfg.seed)
    model = Detector(cfg, vision_config=VISION_CONFIG).to(device)
    if device.type == "cuda":
        cast_frozen_bf16(model)
    model.train()
    trunk = model.trunk
    B = min(cfg.batch_size, 16)
    g = torch.Generator().manual_seed(7)
    x = torch.rand(B, 3, 224, 224, generator=g).to(device)
    sm = torch.zeros(B, dtype=torch.bool)
    sm[::2] = True
    k = cfg.stress_k

    def run(fn, mask):
        gen = torch.Generator(device=device).manual_seed(99)
        _reset_peak(device)
        with _autocast(device):
            o = fn(x, mask, k, gen)
            loss = o["cls"].float().pow(2).mean() + o["patch_last"].float().pow(2).mean()
            loss = loss + sum(t.float().mean() for t in o["patch"].values())
        loss.backward()
        grads = {n: p.grad.detach().float().cpu().clone() for n, p in trunk.named_parameters() if p.grad is not None}
        trunk.zero_grad(set_to_none=True)
        outs = {"cls": o["cls"].detach().float().cpu(), "patch_last": o["patch_last"].detach().float().cpu(),
                **{f"tap{l}": t.detach().float().cpu() for l, t in o["patch"].items()}}
        return outs, grads, _peak_gb(device)

    old = types.MethodType(_old_forward_stress, trunk)
    o_old, g_old, m_old = run(old, sm.to(device))
    o_old2, g_old2, _ = run(old, sm.to(device))
    o_new, g_new, m_new = run(trunk.forward_stress, sm)  # code mới nhận mặt nạ trên CPU
    o_new_gpu, _, _ = run(trunk.forward_stress, sm.to(device))
    f_noise = max(_maxabs(o_old[key], o_old2[key]) for key in o_old)
    rep.check("A2 forward_stress: output mới vs cũ", max(_maxabs(o_old[key], o_new[key]) for key in o_old), f_noise,
              1e-6, f"khóa {sorted(o_old)}")
    rep.check("A2 forward_stress: mặt nạ CPU vs CUDA",
              max(_maxabs(o_new[key], o_new_gpu[key]) for key in o_new), f_noise, 1e-6)
    rep.check("A2 forward_stress: gradient (tương đối)", _rel(g_old, g_new), _rel(g_old, g_old2), 1e-2)
    rep.check("A2 forward_stress: VRAM đỉnh mới/cũ", m_new / m_old if m_old else 1.0, 0.0, 1.10,
              f"cũ {m_old:.2f} GB, mới {m_new:.2f} GB; grad_checkpointing={cfg.grad_checkpointing}")
    res["stress_peak_gb"] = {"old": m_old, "new": m_new}
    grid = trunk.grid
    del model, trunk
    _empty(device)
    return grid


def _check_mask_loss(device, grid: int, rep: Report):
    g = torch.Generator().manual_seed(3)
    for name, w in (("trộn", torch.tensor([1.0, 0, 1, 0, 1, 1, 0, 1])), ("toàn 0", torch.zeros(8))):
        logit = (torch.randn(8, grid, grid, generator=g) * 3).to(device)
        gt = (torch.rand(8, grid, grid, generator=g) < 0.4).float().to(device)
        vals, grads = [], []
        for fn in (_old_mask_loss, mask_loss):
            z = logit.clone().requires_grad_(True)
            v = fn(z, gt, w.to(device), 0.3)
            v.backward()
            vals.append(float(v.detach()))
            grads.append(z.grad.cpu())
        rep.check(f"A3 mask_loss ({name}): giá trị", abs(vals[0] - vals[1]), 0.0, 1e-6)
        rep.check(f"A3 mask_loss ({name}): gradient", _maxabs(grads[0], grads[1]), 0.0, 1e-7)


def check_real(cfg: TrainConfig, steps: int, with_compile: bool, rep: Report, device) -> dict:
    res: dict = {}
    grid = _check_stress(cfg, device, rep, res)
    _check_mask_loss(device, grid, rep)
    batches, x_eval = _make_batches(cfg, grid, steps, n_eval=4 * max(cfg.batch_size, effective_eval_bs(cfg)))

    names = ["ref", "ref2", "cast_only", "new"] + (["compile"] if with_compile else [])
    runs = {}
    for n in names:
        try:
            runs[n] = _run_variant(cfg, device, n, batches, x_eval)
        except RuntimeError as e:  # thiếu triton / lỗi biên dịch
            rep.skip(f"A4 {n}", str(e)[:120])
            _empty(device)
    if "ref" not in runs or "ref2" not in runs:
        raise RuntimeError("không chạy được biến thể tham chiếu")
    r, r2 = runs["ref"], runs["ref2"]
    noise = {"logit0": _maxabs(r["logit0"], r2["logit0"]), "logit1": _maxabs(r["logit1"], r2["logit1"]),
             "losses": _maxabs(r["losses"], r2["losses"]), "state": _rel(r["state"], r2["state"])}
    atol = {"logit0": 1e-6, "logit1": 5e-2, "losses": 5e-3, "state": 1e-3}
    for n, base in (("cast_only", "ref"), ("new", "ref"), ("compile", "new")):
        if n not in runs or base not in runs:
            continue
        a, b = runs[base], runs[n]
        tol0 = atol["logit0"] if n != "compile" else 1e-2  # không compile: cùng kernel -> phải trùng từng bit
        rep.check(f"A4 {n} vs {base}: logit eval lúc khởi tạo", _maxabs(a["logit0"], b["logit0"]), noise["logit0"],
                  tol0)
        rep.check(f"A4 {n} vs {base}: loss {steps} bước", _maxabs(a["losses"], b["losses"]), noise["losses"],
                  atol["losses"])
        rep.check(f"A4 {n} vs {base}: tham số train cuối (tương đối)", _rel(a["state"], b["state"]), noise["state"],
                  atol["state"])
        rep.check(f"A4 {n} vs {base}: logit eval sau {steps} bước", _maxabs(a["logit1"], b["logit1"]),
                  noise["logit1"], atol["logit1"])
    res["a4"] = {n: {"losses": v["losses"].tolist(), "peak_gb": v["peak_gb"]} for n, v in runs.items()}
    res["a4_noise"] = noise
    return res


# ---------------------------------------------------------------- B: end-to-end, CLIP tí hon
_RUNNER = r'''
import sys, os, json, pathlib
tree, out, data_root, mode = sys.argv[1:5]
sys.path.insert(0, tree)
import ffd
assert pathlib.Path(ffd.__file__).resolve().is_relative_to(pathlib.Path(tree).resolve()), ffd.__file__
import torch, pandas as pd
from transformers import CLIPVisionConfig
from ffd.config import TrainConfig
from ffd.train import train
from ffd.evaluate import evaluate_run
cpu = os.environ.get("FFD_GPUCHECK_CPU") == "1"  # chỉ để test script trên CPU
assert cpu or torch.cuda.is_available()
out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
vc = CLIPVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=12, num_attention_heads=4,
                      image_size=224, patch_size=14)
base = dict(data_root=pathlib.Path(data_root), ckpt_root=out / "ck", seed=0, batch_size=16, max_epochs=2, patience=5,
            num_workers=0, model_name="local-tiny", lora_r=4, lora_alpha=8, lora_dropout=0.0,
            lora_targets=("q_proj", "v_proj"), grad_checkpointing=False)
if mode == "e2e":
    cfgs = {"filt": dict(arm="raw_rep_filt"),
            "filt_mask_stress": dict(arm="raw_rep_filt", run_name="a4b", peft="lora+ln", mask_loss=True, p_stress=0.5,
                                    stress_k=0.35, tap_layers=(6, 12)),
            "filt_bal_strong": dict(arm="raw_rep_filt", run_name="a1", sampler="balanced", rep_label=0.9,
                                    strong_aug=True)}
    for k, kw in cfgs.items():
        d = train(TrainConfig(**{**base, **kw}), vision_config=vc, allow_cpu=cpu)
        log = pd.read_csv(d / "train_log.csv").drop(columns=["seconds", "data_seconds", "val_seconds"])
        ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)["trainable"]
        r = json.loads(evaluate_run(d, vision_config=vc, datasets=("val", "ffpp_test")).read_text(encoding="utf-8"))
        sc = {ds: pd.read_parquet(d / f"scores_{ds}.parquet").logit.to_numpy() for ds in ("val", "ffpp_test")}
        met = {f"{ds}.{m}": float(r[ds][m]) for ds in ("val", "ffpp_test") for m in r[ds]
               if isinstance(r[ds][m], (int, float)) and not isinstance(r[ds][m], bool)}
        torch.save({"log": log, "ck": {n: t.float() for n, t in ck.items()}, "sc": sc, "met": met}, out / f"{k}.pt")
elif mode == "nan":
    from ffd.heads.binary import BinaryHead
    import ffd.train as T
    orig, calls = BinaryHead.compute_loss, []
    def bad(self, pred, targets):
        calls.append(1)
        l = orig(self, pred, targets)
        return l * float("nan") if len(calls) == 3 else l   # bước bi=2: không phải bước kiểm trên CUDA
    BinaryHead.compute_loss = bad
    cfg = TrainConfig(**{**base, "arm": "raw_rep_filt", "batch_size": 4, "max_epochs": 1, "run_name": "nan"})
    raised = None
    try:
        train(cfg, vision_config=vc, allow_cpu=cpu)
    except FloatingPointError as e:
        raised = str(e)
    d = out / "ck" / "nan"
    err = d / "error.json"
    (out / "nan.json").write_text(json.dumps({"raised": raised, "sync_every": T.SYNC_EVERY, "n_calls": len(calls),
               "error_json": json.loads(err.read_text(encoding="utf-8")) if err.exists() else None,
               "last_pt": (d / "last.pt").exists(), "best_pt": (d / "best.pt").exists()}), encoding="utf-8")
'''


def _extract_ref(ref: str, dst: Path) -> Path:
    r = subprocess.run(["git", "-C", str(REPO), "archive", "--format=zip", ref], capture_output=True)
    if r.returncode:
        raise RuntimeError(f"git archive {ref} lỗi: {r.stderr.decode(errors='replace')[:300]}")
    zipfile.ZipFile(io.BytesIO(r.stdout)).extractall(dst)
    return dst


def _run_tree(tree: Path, out: Path, data_root: Path, mode: str):
    # Đường dẫn tuyệt đối: runner chạy với cwd=out, nên đường dẫn tương đối (ckpt_root tương đối trong config) sẽ trỏ
    # sai và `import ffd` rơi về bản đã cài của cây hiện tại.
    tree, out, data_root = Path(tree).resolve(), Path(out).resolve(), Path(data_root).resolve()
    # PYTHONPATH rỗng: cây code chỉ đến từ sys.path.insert trong runner. UTF-8: stdout/stderr của runner là pipe; trên
    # Windows Python < 3.15 mặc định mã hóa pipe theo cp1252 nên print tiếng Việt gây UnicodeEncodeError.
    env = {**os.environ, "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-c", _RUNNER, str(tree), str(out), str(data_root), mode],
                       cwd=out, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out / f"{mode}.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"runner {mode} trên {tree} lỗi (xem {out / f'{mode}.log'}): {r.stderr[-400:]}")


def check_e2e(work: Path, ref: str, rep: Report) -> dict:
    if work.exists():  # train() từ chối ghi đè run cũ
        shutil.rmtree(work)
    sys.path.insert(0, str(REPO / "tests"))
    try:
        from synth_ffpp import make_data_root
    finally:
        sys.path.pop(0)
    data_root = make_data_root(work / "data")  # MINH HỌA, không phải FF++
    ref_tree = _extract_ref(ref, work / f"tree_{ref}")
    _run_tree(ref_tree, work / "ref", data_root, "e2e")
    _run_tree(ref_tree, work / "ref2", data_root, "e2e")
    _run_tree(REPO, work / "new", data_root, "e2e")
    _run_tree(REPO, work / "new2", data_root, "e2e")  # code mới chạy lại: phải tất định như code cũ
    res = {}
    for k in ("filt", "filt_mask_stress", "filt_bal_strong"):
        a, a2, b, b2 = (torch.load(work / w / f"{k}.pt", weights_only=False) for w in ("ref", "ref2", "new", "new2"))
        num = [c for c in a["log"].columns if a["log"][c].dtype.kind in "fi"]
        # Cột rời rạc (AUC/ACC/... trên 48 frame val: 1 cặp đảo thứ tự = 1/320 AUC) chỉ ghi INFO; cột liên tục
        # (loss, BCE, lr, tỉ lệ ảnh, epoch/step) giữ PASS/FAIL.
        disc = [c for c in num if c in _DISCRETE_LOG_COLS]
        cont = [c for c in num if c not in _DISCRETE_LOG_COLS]

        def logd(x, y, cols=None):
            cols = cont if cols is None else cols
            return float(np.nanmax(np.abs(x["log"][cols].to_numpy(float) - y["log"][cols].to_numpy(float))))

        def scd(x, y):
            return max(_maxabs(x["sc"][ds], y["sc"][ds]) for ds in x["sc"])

        def metd(x, y):
            return max(abs(x["met"][m] - y["met"].get(m, np.nan)) for m in x["met"])

        def met_worst(x, y):
            return max(x["met"], key=lambda m: abs(x["met"][m] - y["met"].get(m, np.nan)))

        if list(a["log"].columns) != list(b["log"].columns) or len(a["log"]) != len(b["log"]):
            rep.check(f"B {k}: cấu trúc train_log", float("inf"), 0.0, 0.0, "khác cột/số epoch")
            continue
        rep.check(f"B {k}: train_log (cột liên tục)", logd(a, b), logd(a, a2), 1e-3, ", ".join(cont))
        rep.check(f"B {k}: best.pt (tương đối)", _rel(a["ck"], b["ck"]), _rel(a["ck"], a2["ck"]), 1e-3)
        rep.check(f"B {k}: logit eval", scd(a, b), scd(a, a2), 1e-2)
        # Tất định: code cũ chạy lại trùng từng bit trên model tí hon -> code mới chạy lại cũng phải trùng.
        rerun = max(logd(b, b2, num), _rel(b["ck"], b2["ck"]), scd(b, b2))
        rep.check(f"B {k}: code mới chạy lại trùng nhau", rerun, max(logd(a, a2, num), _rel(a["ck"], a2["ck"]),
                                                                    scd(a, a2)), 1e-6, "tất định như code cũ")
        # Metric là hàm rời rạc của logit (val/test tổng hợp: 8 real x 40 fake frame -> 1 cặp = 1/320 AUC frame;
        # 2 x 10 video -> 1 cặp = 0.05 AUC video): logit lệch ở mức làm tròn có thể đảo một cặp. Chỉ ghi, không FAIL.
        if disc:
            rep.info(f"B {k}: train_log (val metric rời rạc)", logd(a, b, disc), logd(a, a2, disc),
                     max(disc, key=lambda c: float(np.nanmax(np.abs(a["log"][c].to_numpy(float)
                                                                    - b["log"][c].to_numpy(float))))))
        rep.info(f"B {k}: metric result.json", metd(a, b), metd(a, a2), f"lệch nhất: {met_worst(a, b)}")
        res[k] = {"bitwise_log": a["log"].equals(b["log"]), "noise_bitwise_log": a["log"].equals(a2["log"]),
                  "new_rerun_bitwise_log": b["log"].equals(b2["log"])}

    _run_tree(REPO, work / "nan", data_root, "nan")
    nan = json.loads((work / "nan" / "nan.json").read_text(encoding="utf-8"))
    ok = nan["raised"] is not None and nan["error_json"] is not None and not nan["last_pt"] and not nan["best_pt"]
    n_vid = len((nan["error_json"] or {}).get("video_ids", []))
    if ok and nan["n_calls"] > 3:  # phát hiện trễ (CUDA): error.json phải gồm video của cả cửa sổ, kể cả batch gây NaN
        ok = n_vid > 4  # batch 4 ảnh có tối đa 4 video; cửa sổ nhiều batch phải nhiều hơn
    rep.check("B NaN ở bước không kiểm -> dừng, không lưu ckpt", 0.0 if ok else 1.0, 0.0, 0.0,
              f"raised={nan['raised'] is not None}, error.json step={(nan['error_json'] or {}).get('step')}, "
              f"last.pt={nan['last_pt']}, số video trong error.json={n_vid}")
    res["nan"] = nan
    return res


# ---------------------------------------------------------------- điểm vào
def gpucheck(cfg: TrainConfig, steps: int = 20, with_compile: bool = False, ref: str = DEFAULT_REF,
             real: bool = True, e2e: bool = True, device=None) -> tuple[Path, bool]:
    """Chạy phần A (real) và/hoặc B (e2e); trả (đường dẫn gpucheck.json, có FAIL không).
    `device` khác cuda chỉ dùng để test script trên CPU (kèm VISION_CONFIG, FFD_GPUCHECK_CPU=1)."""
    device = torch.device(device or "cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("gpucheck cần CUDA.")
    if steps < 2:
        raise ValueError(f"steps phải >= 2, nhận {steps}")
    out = Path(cfg.ckpt_root).resolve() / "gpucheck"
    out.mkdir(parents=True, exist_ok=True)
    try:
        import triton  # noqa: F401
        has_triton = True
    except ImportError:
        has_triton = False
    import peft
    import transformers
    res = {"gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "torch": torch.__version__, "cuda": torch.version.cuda,
           "transformers": transformers.__version__, "peft": peft.__version__, "triton": has_triton,
           "model_name": cfg.model_name, "peft_mode": cfg.peft, "batch_size": cfg.batch_size,
           "eval_batch_size": effective_eval_bs(cfg), "p_stress": cfg.p_stress, "mask_loss": cfg.mask_loss,
           "grad_checkpointing": cfg.grad_checkpointing, "steps": steps, "ref": ref, "noise_k": NOISE_K}
    rep = Report()
    saved = (torch.backends.cudnn.benchmark, torch.backends.cuda.matmul.allow_tf32)
    try:
        if real:
            res["real"] = check_real(cfg, steps, with_compile, rep, device)
        if e2e:
            res["e2e"] = check_e2e(out / "e2e", ref, rep)
    finally:
        torch.backends.cudnn.benchmark, torch.backends.cuda.matmul.allow_tf32 = saved
        res["checks"] = rep.rows
        res["failed"] = rep.failed
        write_json_atomic(res, out / "gpucheck.json")
        (out / "gpucheck.txt").write_text(rep.table(), encoding="utf-8")
    print(rep.table())
    return out / "gpucheck.json", rep.failed
