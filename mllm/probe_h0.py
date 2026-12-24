"""Probe H0: token patch đóng băng của specialist có mang thông tin "vùng nào bị thay" không?

Bối cảnh: MLLM đạt Part-AUC (rep) ≈ 0.59 trên rep_test. H0 tách hai khả năng: token thiếu thông tin vùng, hay token
có mà LLM không đọc ra (CompFFD/brainstorm_tich_hop_llm_2026-12-22.md).

Fit trên rep train, chấm MỘT lần trên rep_val sau epoch cuối. Không chọn epoch, lr hay
layer theo val; không đọc FF++ test hay Celeb-DF. Specialist đóng băng, ảnh không augment.

Hai probe trên mỗi nguồn token (trunk × layer × ảnh):
- region: mỗi vùng một attention pooling + một lớp tuyến tính, học từ nhãn `regions`. Cho Part-AUC tính TRONG ảnh rep,
  cùng định nghĩa với `part_auc_rep` của `eval_mllm`.
- mask: một lớp tuyến tính cho từng patch, đích là mặt nạ CPR trên lưới g x g. Cho patch-AUC trong từng ảnh.

Đối chứng:
- `real`: probe riêng, fit và chấm trên ảnh real cùng khung hình nhưng giữ nhãn vùng của rep. Ảnh real không bị sửa nên
  AUC > 0.5 chỉ có thể đến từ vị trí, giải phẫu hoặc cách chọn vùng, không phải từ dấu vết giả mạo.
- trunk `clip`: cùng model, tắt LoRA. Cho biết thông tin có sẵn trong CLIP hay do specialist học được.

Lọc rep (`--filter-mode`, train và val luôn cùng một bộ lọc):
- `none` (mặc định, số chính từ 24/12/2026, đổi trước khi có kết quả): mọi rep, vì bộ lọc cũ bỏ gần hết mẫu một vùng.
- `stratified`: như `none` nhưng tập train lấy đều theo ô (regions, method); val giữ phân bố tự nhiên.
- `cprf`: bộ lọc của arm `raw_rep_filt`, chỉ để so với số cũ.

Quy tắc quyết định (chốt 22/12/2026, trước khi có kết quả): xem `verdict`. Số chính là trunk `lora`, layer cuối (đúng
token mà LLM nhận khi không đặt `specialist_tap_layers`), ảnh `rep`, probe region. Các dòng khác chỉ để tham khảo.

Chạy từ `detector/`:
    python -m mllm.probe_h0 --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_s321 --data-root <data_root>
Cần `<data_root>/ffpp/manifest_aug_val.parquet` sinh bằng `preprocessing/ffpp_rep_eval.py`.
Trạng thái: đã chạy thử với trọng số thật trên CPU (4 cặp train, 8 cặp val); chưa chạy trên GPU, chưa có kết quả H0.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ffd import io_utils, progress, stats
from ffd.data import ffpp
from ffd.data.transforms import SIZE, eval_transform, to_size
from ffd.guards import LeakageError, allow_read
from ffd.train import loader_kwargs
from .data import load_aug_with_regions
from .rewards import VALID_REGIONS, parse_gt_regions
from .specialist import FrozenSpecialist

TRUNKS = ("lora", "clip")
SOURCES = ("rep", "real")
FILTER_MODES = ("none", "stratified", "cprf")
HAS_INFO, LACKS_INFO, CONTROL_MAX = 0.80, 0.65, 0.60
MIN_TRAIN, MIN_VAL = 2000, 500  # ít hơn là chạy thử: AUC thấp có thể chỉ do probe chưa khớp


# ---------------------------------------------------------------- dữ liệu
def load_pairs(data_root, split: str, filter_mode: str = "none") -> pd.DataFrame:
    """Cặp (rep, real cùng tid và frame) kèm mask và nhãn vùng. split ∈ {"train", "val"}."""
    if filter_mode not in FILTER_MODES:
        raise ValueError(f"filter_mode phải thuộc {FILTER_MODES}, nhận {filter_mode!r}")
    if split not in ("train", "val"):
        raise LeakageError(f"probe H0 chỉ đọc train/val, nhận {split!r}")
    allow_read("train", f"ffpp_{split}")
    raw = ffpp.frames(data_root, "ffpp", split)
    real = raw[raw.label.astype(int) == 0]
    lookup = {(str(t), int(f)): p for t, f, p in zip(real.tid, real.frame_idx, real.path)}
    train, cprf = split == "train", filter_mode == "cprf"
    aug, _ = load_aug_with_regions(data_root, "manifest_aug" if train else "manifest_aug_val",
                                   filter_rep=train and cprf, guard_what="ffpp_aug" if train else "ffpp_val")
    if not train:  # val lọc theo cột in_cprf (median của rep TRAIN), không tính lại median trên val
        if "in_cprf" not in aug:
            raise ValueError("manifest_aug_val không có cột in_cprf (bản cũ đã lọc sẵn): "
                             "sinh lại bằng preprocessing/ffpp_rep_eval.py")
        if cprf:
            aug = aug[aug.in_cprf.astype(bool)].reset_index(drop=True)
    foreign = sorted(set(aug.tid) - set(raw.tid.astype(str)))
    if foreign:
        raise LeakageError(f"rep {split} có tid ngoài split {split} (ví dụ {foreign[0]!r})")
    aug["real_path"] = [lookup.get(k) for k in zip(aug.tid, aug.frame_idx)]
    y = np.array([[r in parse_gt_regions(v) for r in VALID_REGIONS] for v in aug.regions], dtype=np.float32)
    aug[list(VALID_REGIONS)] = y.reshape(-1, len(VALID_REGIONS))
    keep = aug.real_path.notna().to_numpy() & (y.sum(1) > 0)
    cols = ["path", "real_path", "mask_path", "tid", "frame_idx", "method", "regions", *VALID_REGIONS]
    out = aug.loc[keep, cols].reset_index(drop=True)
    if not len(out):
        raise ValueError(f"không ghép được cặp rep/real nào ở split {split}")
    return out


def subsample(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    return df if n is None or n >= len(df) else df.sample(n=n, random_state=seed).reset_index(drop=True)


def stratified(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Lấy n dòng đều nhất có thể theo ô (regions, method): ô ít mẫu lấy hết, phần thiếu chia cho các ô còn lại."""
    if n is None or n >= len(df):
        return df
    d = df.sample(frac=1, random_state=seed)
    order = d.groupby(["regions", "method"]).cumcount().to_numpy().argsort(kind="stable")
    return d.iloc[order[:n]].reset_index(drop=True)


class PairData(Dataset):
    def __init__(self, df: pd.DataFrame, grid: int):
        self.rep, self.real, self.mask = (list(df[c]) for c in ("path", "real_path", "mask_path"))
        self.y = df[list(VALID_REGIONS)].to_numpy(np.float32)
        self.grid = grid

    def __len__(self) -> int:
        return len(self.rep)

    def __getitem__(self, i: int) -> dict:
        m = to_size(io_utils.read_image(self.mask[i])[:, :, 0]).astype(np.float32) / 255.0
        m = F.avg_pool2d(torch.from_numpy(m)[None, None], SIZE // self.grid).flatten()
        return {"rep": eval_transform(io_utils.read_image(self.rep[i])),
                "real": eval_transform(io_utils.read_image(self.real[i])),
                "mask": m, "y": torch.from_numpy(self.y[i])}


# ---------------------------------------------------------------- probe
class Probe(nn.Module):
    """Token chuẩn hóa bằng BatchNorm không affine, rồi hai probe độc lập (không chia sẻ tham số)."""

    def __init__(self, dim: int, n_regions: int = len(VALID_REGIONS)):
        super().__init__()
        self.norm = nn.BatchNorm1d(dim, affine=False)
        self.attn = nn.Linear(dim, n_regions, bias=False)
        self.value = nn.Linear(dim, n_regions)
        self.mask = nn.Linear(dim, 1)
        nn.init.zeros_(self.attn.weight)  # bắt đầu từ trung bình cộng mọi patch

    def forward(self, tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, N, D] -> (logit vùng [B, R], logit mặt nạ [B, N])."""
        b, n, d = tok.shape
        x = self.norm(tok.reshape(b * n, d)).reshape(b, n, d)
        region = (self.attn(x).softmax(dim=1) * self.value(x)).sum(dim=1)
        return region, self.mask(x).squeeze(-1)


def _key(trunk: str, layer: int, source: str) -> str:
    return f"{trunk}_L{layer}_{source}"


@torch.no_grad()
def extract(spec: FrozenSpecialist, batch: dict, trunks, device) -> dict[str, torch.Tensor]:
    """Token patch của mọi (trunk, layer, ảnh) cho một batch."""
    x = torch.cat([batch[s] for s in SOURCES]).to(device, non_blocking=True)
    n = len(batch["y"])
    out = {}
    for t in trunks:
        ctx = spec.detector.trunk.base.disable_adapter() if t == "clip" else contextlib.nullcontext()
        with ctx:
            layers = spec(x)["patch_layers"]
        for l, tok in zip(spec.tap_layers, layers):
            for i, s in enumerate(SOURCES):
                out[_key(t, l, s)] = tok[i * n:(i + 1) * n]
    return out


def fit(spec, df: pd.DataFrame, trunks, *, epochs: int, batch_size: int, lr: float, weight_decay: float, seed: int,
        device, num_workers: int = 0) -> tuple[nn.ModuleDict, list[dict]]:
    if len(df) < batch_size:
        raise ValueError(f"cần ít nhất {batch_size} cặp train, có {len(df)}")
    torch.manual_seed(seed)
    probes = nn.ModuleDict({_key(t, l, s): Probe(spec.dim) for t in trunks for l in spec.tap_layers
                            for s in SOURCES}).to(device)
    pos = df[list(VALID_REGIONS)].to_numpy().sum(0)
    pw = torch.tensor((len(df) - pos + 1) / (pos + 1), dtype=torch.float32, device=device)
    loader = DataLoader(PairData(df, spec.grid), batch_size=batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed), **loader_kwargs(num_workers, device))
    opt = torch.optim.AdamW(probes.parameters(), lr=lr, weight_decay=weight_decay)
    total = epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total)))
    log = []
    probes.train()
    for ep in range(1, epochs + 1):
        sums = {k: torch.zeros(2, device=device) for k in probes}
        for batch in progress.bar(loader, desc=f"H0 epoch {ep}/{epochs}", unit="batch", leave=False):
            toks = extract(spec, batch, trunks, device)
            y, m = batch["y"].to(device), batch["mask"].to(device)
            loss = 0.0
            for k, p in probes.items():
                r_logit, m_logit = p(toks[k])
                lr_, lm = (F.binary_cross_entropy_with_logits(r_logit, y, pos_weight=pw),
                           F.binary_cross_entropy_with_logits(m_logit, m))
                loss = loss + lr_ + lm  # các probe không chung tham số nên cộng loss = train riêng từng probe
                sums[k] += torch.stack([lr_, lm]).detach()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        log += [{"epoch": ep, "probe": k, "loss_region": float(v[0]) / len(loader),
                 "loss_mask": float(v[1]) / len(loader)} for k, v in sums.items()]
    return probes, log


@torch.no_grad()
def predict(spec, probes, df: pd.DataFrame, trunks, *, batch_size: int, device, num_workers: int = 0):
    """({probe: logit vùng [N, R]}, {probe: patch-AUC từng ảnh [N]}, NaN nếu mặt nạ chỉ có một lớp)."""
    probes.eval()
    loader = DataLoader(PairData(df, spec.grid), batch_size=batch_size, shuffle=False,
                        **loader_kwargs(num_workers, device))
    region, patch = {k: [] for k in probes}, {k: [] for k in probes}
    for batch in progress.bar(loader, desc="H0 val", unit="batch", leave=False):
        toks = extract(spec, batch, trunks, device)
        m = batch["mask"].numpy()
        for k, p in probes.items():
            r_logit, m_logit = p(toks[k])
            region[k].append(r_logit.float().cpu().numpy())
            patch[k] += [patch_auc(mi, si) for mi, si in zip(m, m_logit.float().cpu().numpy())]
    return {k: np.concatenate(v) for k, v in region.items()}, {k: np.array(v) for k, v in patch.items()}


# ---------------------------------------------------------------- chỉ số
def patch_auc(mask: np.ndarray, score: np.ndarray) -> float:
    """AUC patch bị thay (mask >= 0.5) so với patch sạch (mask <= 0.05); patch biên bị bỏ."""
    use = (mask >= 0.5) | (mask <= 0.05)
    y = mask[use] >= 0.5
    return stats.auc(y, score[use]) if 0 < y.sum() < len(y) else float("nan")


def part_auc(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """AUC từng vùng trong tập ảnh rep; NaN nếu vùng chỉ có một lớp."""
    return np.array([stats.auc(y[:, j], s[:, j]) if 0 < y[:, j].sum() < len(y) else np.nan
                     for j in range(y.shape[1])])


def _mean(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


def macro_ci(y, s, tid, n: int = 1000, seed: int = 0) -> list[float]:
    """CI 95% của Part-AUC macro, bootstrap theo tid (các frame cùng video không độc lập)."""
    _, inv = np.unique(np.asarray(tid), return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        a = part_auc(y[idx], s[idx])
        if np.isfinite(a).all():  # lần rút thiếu lớp ở một vùng thì macro không cùng định nghĩa
            vals.append(a.mean())
    return [float(v) for v in np.quantile(vals, [0.025, 0.975])] if vals else [float("nan")] * 2


def verdict(auc_rep: float, ci: list[float], auc_control: float) -> tuple[str, str]:
    """(mã, diễn giải). Ngưỡng chốt trước khi chạy, không chỉnh theo kết quả."""
    if not np.isfinite([auc_rep, auc_control]).all():
        return "invalid", "Không tính được Part-AUC (val thiếu lớp)."
    if auc_control > CONTROL_MAX:
        return "confounded", (f"Đối chứng real đạt {auc_control:.3f} > {CONTROL_MAX}: nhãn vùng đoán được mà không cần "
                              "dấu vết giả mạo. Phải xử lý confound trước khi kết luận.")
    if auc_rep >= HAS_INFO:
        code, txt = "has_info", "Token mang thông tin vùng; nút thắt ở phía LLM. Ưu tiên H3 rồi H2."
    elif auc_rep < LACKS_INFO:
        code, txt = "lacks_info", "Token thiếu thông tin vùng. Xét H1 (giám sát dày trên specialist)."
    else:
        code, txt = "partial", "Token chỉ mang một phần thông tin vùng. Xét H1, kèm kiểm AUC detection không giảm."
    cross = [t for t in (LACKS_INFO, HAS_INFO) if ci[0] < t < ci[1]]
    if cross:
        txt += f" Chưa chắc chắn: CI 95% chứa ngưỡng {', '.join(map(str, cross))}."
    return code, txt


# ---------------------------------------------------------------- chạy
def _markdown(res: dict) -> str:
    f = lambda v: "-" if v is None or not np.isfinite(v) else f"{v:.4f}"  # noqa: E731
    L = ["# Probe H0: thông tin vùng trong token của specialist", "",
         f"**{res['verdict']}**: {res['verdict_text']}", "",
         f"Số chính `{res['primary']}`: Part-AUC (rep) macro {f(res['part_auc'])} "
         f"[{f(res['part_auc_ci95'][0])}, {f(res['part_auc_ci95'][1])}]; đối chứng real "
         f"{f(res['control_part_auc'])} [{f(res['control_ci95'][0])}, {f(res['control_ci95'][1])}].", "",
         f"Lọc rep: `{res['config']['filter_mode']}`. Train {res['n_train']} cặp, val {res['n_val']} cặp ({res['n_val_tid']} tid). CI bootstrap theo tid. Exploratory.",
         ""]
    if not res["same_data_as_specialist"]:
        L += ["> manifest_raw khác lúc train specialist: crop có thể lệch so với dữ liệu specialist đã thấy.", ""]
    L += ["| trunk | layer | ảnh | macro | " + " | ".join(VALID_REGIONS) + " | patch-AUC |",
          "|---|---:|---|---:|" + "---:|" * (len(VALID_REGIONS) + 1)]
    L += [f"| {r['trunk']} | {r['layer']} | {r['source']} | {f(r['part_auc'])} | "
          + " | ".join(f(r[v]) for v in VALID_REGIONS) + f" | {f(r['patch_auc'])} |" for r in res["rows"]]
    return "\n".join(L) + "\n"


def run_probe(spec: FrozenSpecialist, data_root, out_dir, *, trunks=TRUNKS, max_train: int | None = 8000,
              max_val: int | None = None, epochs: int = 5, batch_size: int = 32, lr: float = 1e-3,
              weight_decay: float = 1e-2, seed: int = 0, device="cpu", num_workers: int = 0,
              specialist_raw_sha: str | None = None, filter_mode: str = "none") -> dict:
    if "lora" not in trunks:
        raise ValueError("cần trunk 'lora': số chính của H0 lấy từ đó")
    last = spec.detector.trunk.num_layers
    if last not in spec.tap_layers:
        raise ValueError(f"tap_layers phải có layer cuối ({last}): số chính của H0 lấy từ đó")
    tr, va = load_pairs(data_root, "train", filter_mode), load_pairs(data_root, "val", filter_mode)
    if set(tr.tid) & set(va.tid):
        raise LeakageError("tid trùng giữa train và val")
    tr = (stratified if filter_mode == "stratified" else subsample)(tr, max_train, seed)
    va = subsample(va, max_val, seed)
    kw = dict(batch_size=batch_size, device=device, num_workers=num_workers)
    probes, log = fit(spec, tr, trunks, epochs=epochs, lr=lr, weight_decay=weight_decay, seed=seed, **kw)
    region, patch = predict(spec, probes, va, trunks, **kw)

    y = va[list(VALID_REGIONS)].to_numpy(int)
    rows = []
    for t in trunks:
        for l in spec.tap_layers:
            for s in SOURCES:
                k = _key(t, l, s)
                a = part_auc(y, region[k])
                rows.append({"trunk": t, "layer": l, "source": s, "part_auc": _mean(a),
                             **{r: float(v) for r, v in zip(VALID_REGIONS, a)}, "patch_auc": _mean(patch[k])})
    prim, ctrl = _key("lora", last, "rep"), _key("lora", last, "real")
    pick = {_key(r["trunk"], r["layer"], r["source"]): r["part_auc"] for r in rows}
    ci, ci_c = macro_ci(y, region[prim], va.tid), macro_ci(y, region[ctrl], va.tid)
    code, txt = verdict(pick[prim], ci, pick[ctrl])
    if len(tr) < MIN_TRAIN or len(va) < MIN_VAL:
        code, txt = "too_small", f"Chạy thử ({len(tr)} cặp train, {len(va)} cặp val): không kết luận."
    hashes = ffpp.data_hashes(data_root)
    res = {"verdict": code, "verdict_text": txt, "primary": prim, "part_auc": pick[prim], "part_auc_ci95": ci,
           "control_part_auc": pick[ctrl], "control_ci95": ci_c, "rows": rows,
           "n_train": len(tr), "n_val": len(va), "n_val_tid": int(va.tid.nunique()),
           "thresholds": {"has_info": HAS_INFO, "lacks_info": LACKS_INFO, "control_max": CONTROL_MAX},
           "config": {"filter_mode": filter_mode, "trunks": list(trunks), "layers": list(spec.tap_layers), "max_train": max_train,
                      "max_val": max_val, "epochs": epochs, "batch_size": batch_size, "lr": lr,
                      "weight_decay": weight_decay, "seed": seed, "data_root": str(data_root)},
           "same_data_as_specialist": hashes["manifest_sha256"]["raw"] == specialist_raw_sha,
           "data_hashes": hashes, "specialist": spec.provenance, "train_log": log}
    out = Path(out_dir)
    scores = va[["tid", "frame_idx", "method", "regions"]].copy()
    for k in (prim, ctrl):
        for j, r in enumerate(VALID_REGIONS):
            scores[f"{k}_{r}"] = region[k][:, j]
    io_utils.write_parquet_atomic(scores, out / "scores_h0.parquet")
    io_utils.atomic_write_bytes(out / "result_h0.md", _markdown(res).encode("utf-8"))
    io_utils.write_json_atomic(res, out / "result_h0.json")
    return res


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m mllm.probe_h0", description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, help="thư mục run specialist (best.pt + run_info.json)")
    p.add_argument("--data-root", default=None, help="mặc định: data_root trong run_info.json")
    p.add_argument("--out", default=None, help="mặc định: checkpoints/probe_h0/<tên run>_<filter-mode>")
    p.add_argument("--filter-mode", choices=FILTER_MODES, default="none")
    p.add_argument("--layers", default="12,18,23,24", help="phải chứa layer cuối")
    p.add_argument("--trunks", default=",".join(TRUNKS))
    p.add_argument("--max-train", type=int, default=8000)
    p.add_argument("--max-val", type=int, default=None)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    trunks = tuple(a.trunks.split(","))
    if set(trunks) - set(TRUNKS):
        p.error(f"--trunks chỉ nhận {TRUNKS}")
    info = json.loads((Path(a.run) / "run_info.json").read_text(encoding="utf-8"))
    out = Path(a.out) if a.out else Path("checkpoints/probe_h0") / f"{Path(a.run).resolve().name}_{a.filter_mode}"
    root = a.data_root or info["config"]["data_root"]
    spec = FrozenSpecialist(Path(a.run), tap_layers=tuple(int(v) for v in a.layers.split(",")), data_root=root,
                            device=a.device)
    run_probe(spec, root, out, trunks=trunks, max_train=a.max_train, max_val=a.max_val, epochs=a.epochs,
              batch_size=a.batch_size, lr=a.lr, weight_decay=a.weight_decay, seed=a.seed, device=a.device,
              num_workers=a.num_workers, filter_mode=a.filter_mode,
              specialist_raw_sha=info.get("data_hashes", {}).get("manifest_sha256", {}).get("raw"))
    print((out / "result_h0.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
