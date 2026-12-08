"""Vòng train theo epoch, early stopping, best.pt / last.pt / train_log.csv trong checkpoints/clip/<run>.

Quy ước:
- Epoch đánh số từ 1. Mỗi epoch đi qua mọi ảnh của TrainList đúng một lần theo
  `torch.randperm(N, Generator().manual_seed(seed * 100_003 + epoch))`, cắt thành batch `batch_size`, batch cuối
  nhỏ vẫn dùng (drop_last=False). Không class weight, không sampler cân bằng. `EpochBatchSampler` đưa (epoch, i)
  cho dataset, nên DataLoader train và val dựng MỘT lần, worker sống suốt run (persistent_workers) mà ảnh và thứ
  tự vẫn y như bản dựng lại loader mỗi epoch (seed ảnh = item_seed(seed, epoch, i), không đổi; 03/12/2026).
- AdamW + warmup tuyến tính (`warmup_frac`) + cosine trên `max_epochs * ceil(N / batch_size)` bước; clip grad norm 1.0.
  peft "ln": tham số LayerNorm không weight decay (nhóm thứ hai). peft "lora": một nhóm như cũ.
- Cuối mỗi epoch: val FF++ (frame, eval_transform) -> auc_frame, bce, acc, precision, recall, f1 (ngưỡng logit >= 0,
  `metrics.threshold_metrics`; chỉ để theo dõi, không dùng chọn best) -> cập nhật best -> một dòng train_log.csv
  -> last.pt. `select_metric` "auc" (mặc định, như cũ): best theo (AUC frame, BCE): AUC hơn > 1e-4 thắng, hòa trong
  1e-4 thì BCE thấp hơn; `bad_epochs` tăng khi AUC frame không vượt best cũ quá 1e-4 (hòa mà BCE tốt hơn vẫn cập
  nhật best.pt nhưng vẫn tính là epoch xấu). "bce": đảo vai trò, BCE thấp hơn quá 1e-4 thắng, hòa thì AUC cao hơn; dừng khi `bad_epochs >= patience` hoặc hết `max_epochs`. `stopped_early` chỉ True khi
  dừng vì patience TRƯỚC max_epochs (đủ patience đúng ở epoch cuối -> False).
- Resume chỉ ở biên epoch, từ last.pt; best.pt và train_log.csv được đưa về khớp last.pt (bỏ phần ghi sau nó).
  train_log.csv cũ (11 cột, trước 16/11) được ghi lại với header LOG_COLS mới, ô thiếu để trống.
- Cột `seconds` = thời gian thực của epoch (train + val); `data_seconds` = thời gian vòng train chờ batch từ
  DataLoader (lớn -> nút cổ chai ở đọc/giải mã ảnh); `val_seconds` = thời gian chấm val. Trên CUDA chỉ
  đồng bộ (kiểm NaN, tqdm) mỗi SYNC_EVERY bước nên `data_seconds` có thể chồng lên thời gian GPU đang tính. `frac_real` = tỉ lệ ảnh nhãn 0 trong epoch;
  `frac_rep` = tỉ lệ ảnh nguồn rep; `frac_jpeg` = tỉ lệ ảnh đã nén JPEG. Cột `frac_seam` đã bỏ (02/12/2026);
  train_log cũ có cột này vẫn resume được (cột thừa bị bỏ khi ghi lại).
- Cần CUDA: không có CUDA và `allow_cpu=False` -> RuntimeError. bf16 autocast trên CUDA.
- Tốc độ (08/12/2026, khóa ngoài config_hash, ghi vào run_info): `compile` -> `compile_trunk` (torch.compile tại chỗ,
  checkpoint không đổi); `eval_batch_size` -> batch khi chấm val mỗi epoch (None = batch_size). Biến môi trường
  `FFD_COMPILE_BACKEND` (mặc định inductor) chỉ để test CPU dùng aot_eager.
- run_info của arm raw_rep có `aug_stats` (số rep dùng để train).
Trạng thái: chưa chạy thử trên GPU (chỉ test CPU với CLIP tí hon ngẫu nhiên).
"""
from __future__ import annotations

import contextlib
import csv
import functools
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import metrics, progress
from .backbone import cast_frozen_bf16
from .config import AUG_ARMS, TrainConfig, run_name_of
from .data.augfilter import arm_constants, check_arm_constants
from .data.ffpp import frames
from .data.trainset import TrainList
from .data.transforms import eval_transform
from .guards import allow_read
from .heads.binary import _ORIG_BINARY_LOSS
from .io_utils import read_image, write_json_atomic
from .heads.mask import mask_loss
from .model import Detector
from .rundir import prepare_run_dir, write_run_info
from .stats import auc

LOG_COLS = ["epoch", "step", "train_loss", "lr", "val_auc_frame", "val_bce",
            "val_acc", "val_precision", "val_recall", "val_f1",
            "frac_real", "frac_rep", "frac_jpeg", "seconds", "data_seconds", "val_seconds"]
TOL = 1e-4
SYNC_EVERY = 25    # trên CUDA chỉ đồng bộ kiểm NaN / cập nhật tqdm mỗi N bước thay vì chặn GPU mọi bước
BALANCED_QUOTA = {"real": 0.5, "fake": 0.25, "rep": 0.25}  # 16/8/8 ở batch 32 (Arm 1+)
BALANCED_RAW_QUOTA = {"real": 0.5, "fake": 0.5}  # 16/16 ở batch 32 (arm="raw", sampler="balanced")


def enable_cuda_fast_paths(device) -> None:
    """Bật cuDNN benchmark (ảnh cố định 224x224) trên CUDA. KHÔNG bật TF32 cho matmul: trunk đã chạy bf16 dưới
    autocast, TF32 chỉ tác động lên head/mask head vốn cố ý tính fp32 -> đổi logit so với run cũ (08/12/2026)."""
    if torch.device(device).type == "cuda":
        torch.backends.cudnn.benchmark = True


def effective_eval_bs(cfg: TrainConfig, device=None) -> int:
    """Batch chấm val mỗi epoch: eval_batch_size nếu đặt, không thì batch_size (như trước 08/12/2026)."""
    return int(cfg.eval_batch_size) if cfg.eval_batch_size is not None else cfg.batch_size


def is_better(new, best, tol: float = TOL, metric: str = "auc") -> bool:
    """new/best = (AUC frame, BCE). metric "auc": AUC hơn > tol thắng; |ΔAUC| <= tol thì BCE thấp hơn thắng.
    metric "bce": BCE thấp hơn > tol thắng; |ΔBCE| <= tol thì AUC cao hơn thắng."""
    if best is None:
        return True
    if metric == "bce":
        if new[1] < best[1] - tol:
            return True
        if new[1] > best[1] + tol:
            return False
        return new[0] > best[0]
    if new[0] > best[0] + tol:
        return True
    if new[0] < best[0] - tol:
        return False
    return new[1] < best[1]


def improved(new, best, tol: float = TOL, metric: str = "auc") -> bool:
    """Epoch có tiến bộ thật (reset patience): metric chính tốt hơn best cũ quá tol."""
    if best is None:
        return True
    return new[1] < best[1] - tol if metric == "bce" else new[0] > best[0] + tol


def epoch_batches(n: int, bs: int, seed: int, epoch: int) -> list[list[int]]:
    """Hoán vị range(n) theo (seed, epoch), cắt thành batch bs; batch cuối nhỏ giữ nguyên."""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 100_003 + epoch)).tolist()
    return [perm[i:i + bs] for i in range(0, n, bs)]


class EpochBatchSampler:
    """Batch sampler theo epoch: mỗi phần tử là (epoch, i), batch = `epoch_batches(n, bs, seed, epoch)`.
    Đặt `set_epoch` ở tiến trình chính trước mỗi epoch; worker sống lâu vẫn nhận đúng epoch qua chỉ số."""

    def __init__(self, n: int, bs: int, seed: int):
        self.n, self.bs, self.seed, self.epoch = n, bs, seed, 1
        self.batches = epoch_batches(n, bs, seed, 1)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.batches = epoch_batches(self.n, self.bs, self.seed, self.epoch)

    def __iter__(self):
        e = self.epoch
        return iter([[(e, i) for i in b] for b in self.batches])

    def __len__(self) -> int:
        return len(self.batches)


class BalancedEpochBatchSampler:
    """Batch cân bằng theo nhóm (Arm 1+, 06/12/2026). `groups[i]` ∈ {"real", "fake", "rep"}; mỗi batch lấy
    `round(bs * quota[g])` ảnh từ nhóm g (16/8/8 ở bs=32), `n_batches` batch/epoch. Mỗi nhóm đi qua dòng hoán vị
    xoay vòng (generator seed*100_003+epoch, mỗi vòng một hoán vị mới), nên batch cuối cũng đủ thành phần và nhóm
    nhỏ hơn hạn ngạch được bốc có hoàn lại thay vì co batch. Phần tử = (epoch, i, occ), occ = số lần i đã bị bốc
    trước đó trong epoch (0 ở lần đầu) để dataset đổi seed augment cho ảnh lặp. Nhóm rỗng -> ValueError."""

    def __init__(self, groups, bs: int, seed: int, quota: dict, n_batches: int):
        self.groups = np.asarray(groups).astype(str)
        self.bs, self.seed, self.n_batches, self.epoch = int(bs), int(seed), int(n_batches), 1
        if self.n_batches < 1:
            raise ValueError(f"n_batches phải >= 1, nhận {n_batches}")
        self.counts = {g: int(round(self.bs * q)) for g, q in quota.items()}
        if any(c < 1 for c in self.counts.values()) or sum(self.counts.values()) != self.bs:
            raise ValueError(f"Hạn ngạch {quota} không chia đều bs={self.bs}: số ảnh/nhóm {self.counts}")
        self.members = {}
        for g in self.counts:
            m = np.flatnonzero(self.groups == g)
            if len(m) == 0:
                raise ValueError(f"Nhóm {g!r} rỗng nhưng hạn ngạch {quota[g]} > 0 (arm không có ảnh {g})")
            self.members[g] = m
        self._build()

    def _build(self) -> None:
        per = {}
        for g, m in self.members.items():
            # seed riêng từng nhóm: cùng cỡ không được cùng hoán vị (sẽ ghép cặp frame fake/rep tương ứng)
            gi = list(self.members).index(g)
            gen = torch.Generator().manual_seed(int(np.random.SeedSequence([self.seed, self.epoch, gi]).generate_state(1)[0]))
            need = self.n_batches * self.counts[g]
            stream = []
            while len(stream) < need:
                stream.extend(m[torch.randperm(len(m), generator=gen).numpy()].tolist())
            per[g] = stream[:need]
        seen: dict = {}
        self.batches, self._occ = [], []
        for b in range(self.n_batches):
            idx = []
            for g, c in self.counts.items():
                idx.extend(per[g][b * c:(b + 1) * c])
            occ = []
            for i in idx:
                occ.append(seen.get(i, 0))
                seen[i] = occ[-1] + 1
            self.batches.append(idx)
            self._occ.append(occ)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._build()

    def __iter__(self):
        e = self.epoch
        return iter([[(e, i, o) for i, o in zip(b, oc)] for b, oc in zip(self.batches, self._occ)])

    def __len__(self) -> int:
        return self.n_batches


# ---------------------------------------------------------------- DataLoader
def loader_kwargs(num_workers: int, device, seed: int = 0, persistent: bool = False) -> dict:
    """Tham số DataLoader dùng chung cho train/val/eval. Chỉ ảnh hưởng tốc độ, không đổi ảnh hay thứ tự:
    pin_memory khi CUDA, prefetch 4 batch/worker, worker_init_fn seed + OpenCV 1 luồng. `persistent`: giữ worker
    giữa các lần duyệt (chỉ có tác dụng khi num_workers > 0; trên Windows mỗi lần spawn worker phải import lại torch)."""
    kw = {"num_workers": num_workers, "pin_memory": torch.device(device).type == "cuda",
          "persistent_workers": bool(persistent and num_workers)}
    if num_workers:
        kw.update(prefetch_factor=4, worker_init_fn=functools.partial(_seed_worker, seed=seed))
    return kw


def _seed_worker(worker_id: int, seed: int) -> None:
    """worker_init_fn cấp module (pickle được khi Windows dùng spawn). OpenCV mỗi worker 1 luồng."""
    import cv2

    cv2.setNumThreads(1)
    s = (seed * 1_000_003 + worker_id) % (2**32)
    np.random.seed(s)
    random.seed(s)
    torch.manual_seed(s)


def compile_trunk(model, device, backend: str = "inductor") -> None:
    """torch.compile tại chỗ (nn.Module.compile) cho vision model của trunk: state_dict, tên tham số, checkpoint giữ
    nguyên. dynamic=False: batch cuối nhỏ hơn và chế độ train/eval mỗi thứ biên dịch một lần (vài phút lần đầu).
    Kết quả không bằng từng bit so với eager (fusion đổi thứ tự làm tròn bf16). inductor trên CUDA cần triton
    (Windows: gói triton-windows, chưa kiểm chứng với torch 2.14); thiếu -> RuntimeError trước khi train."""
    if backend == "inductor" and torch.device(device).type == "cuda":
        try:
            import triton  # noqa: F401
        except ImportError as e:
            raise RuntimeError("compile: true cần triton cho inductor trên CUDA (Windows: pip install triton-windows, "
                               "chọn bản khớp torch); hoặc đặt compile: false") from e
    model.trunk.base.compile(backend=backend, dynamic=False)


def _autocast(device):
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


class EvalImages(torch.utils.data.Dataset):
    """eval_transform(read_image(path)) theo đúng thứ tự paths (cấp module để pickle được với spawn)."""

    def __init__(self, paths):
        self.paths = [str(p) for p in paths]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, j: int) -> torch.Tensor:
        return eval_transform(read_image(self.paths[j]))


def eval_loader(df: pd.DataFrame, bs: int, device, num_workers: int = 0, persistent: bool = False):
    return torch.utils.data.DataLoader(EvalImages(df.path), batch_size=bs, shuffle=False,
                                       **loader_kwargs(num_workers, device, persistent=persistent))


@torch.inference_mode()
def score_frames(model, df: pd.DataFrame, bs: int, device, num_workers: int = 0, desc: str = "eval",
                 loader=None) -> np.ndarray:
    """Logit float32 cho từng dòng df (cột path), cùng thứ tự df. Model ở eval trong lúc chấm, trả lại chế độ cũ.
    `loader`: DataLoader dựng sẵn từ `eval_loader(df, ...)` (vd val dùng lại mỗi epoch); None -> dựng mới."""
    loader = loader if loader is not None else eval_loader(df, bs, device, num_workers)
    was = model.training
    model.eval()
    out = []
    try:
        for x in progress.bar(loader, desc=desc, unit="batch", leave=False):
            with _autocast(device):
                out.append(model(x.to(device, non_blocking=True))["logit"].detach().float())
    finally:
        model.train(was)
    return torch.cat(out).cpu().numpy() if out else np.zeros(0, np.float32)


# ---------------------------------------------------------------- val
def _bce(logit: np.ndarray, y: np.ndarray) -> float:
    z, y = logit.astype(np.float64), y.astype(np.float64)
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def _validate(model, val_df: pd.DataFrame, cfg: TrainConfig, device, loader=None) -> dict:
    """{"auc_frame", "bce", "acc", "precision", "recall", "f1"} trên FF++ val. Một lớp hoặc logit/metric không hữu hạn -> ValueError."""
    y = val_df.label.to_numpy(int)
    if len(np.unique(y)) < 2:
        raise ValueError("Val chỉ có một lớp: không tính được AUC")
    lg = score_frames(model, val_df, effective_eval_bs(cfg, device), device, cfg.num_workers, "val",
                      loader=loader)
    if not np.isfinite(lg).all():
        raise ValueError("Val có logit không hữu hạn")
    m = {"auc_frame": float(auc(y, lg)), "bce": _bce(lg, y), **metrics.threshold_metrics(y, lg)}
    if not all(np.isfinite(v) for v in m.values()):
        raise ValueError(f"Metric val không hữu hạn: {m}")
    return m


# ---------------------------------------------------------------- checkpoint / log
def _atomic_save(obj, path: Path) -> None:
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state() -> dict:
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}


def _set_rng_state(s: dict) -> None:
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])


def _append_log(path: Path, row: dict) -> None:
    """Ghi một dòng theo LOG_COLS; cột thiếu trong row (log cũ) để trống."""
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS, restval="", extrasaction="ignore")  # log cũ có frac_seam
        if new:
            w.writeheader()
        w.writerow(row)


def _truncate_log(path: Path, epoch: int) -> None:
    """Bỏ các dòng ghi sau last.pt (epoch > epoch đã lưu); ghi lại với header LOG_COLS (log cũ thiếu cột -> ô trống)."""
    if not path.exists():
        return
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["epoch"]) <= epoch]
    path.unlink()
    for r in rows:
        _append_log(path, r)


def _reconcile_best(path: Path, best, best_state) -> None:
    """best.pt phải khớp `best` trong last.pt: best.pt ghi sau last.pt (mồ côi) được ghi lại từ best_state."""
    on_disk = None
    if path.exists():
        on_disk = int(torch.load(path, map_location="cpu", weights_only=False)["epoch"])
    want = None if best is None else int(best["epoch"])
    if on_disk == want:
        return
    path.unlink(missing_ok=True)
    if best is not None:
        _atomic_save({"trainable": best_state, **best}, path)


def draw_stress_mask(labels: torch.Tensor, p: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """[B] bool: mỗi mẫu fake/rep (label > 0.5) bị stress với xác suất p; real không bao giờ. p = 0 -> toàn False và
    KHÔNG dùng RNG (run Arm 0-3 giữ nguyên chuỗi ngẫu nhiên). `generator` (train truyền generator seed theo
    (seed, epoch, bước)) làm mặt nạ tái lập được sau resume; None -> RNG toàn cục."""
    if p <= 0:
        return torch.zeros(len(labels), dtype=torch.bool)
    return (torch.rand(len(labels), generator=generator) < p) & (labels.cpu() > 0.5)


def build_param_groups(model, cfg: TrainConfig) -> list[dict]:
    """Nhóm tham số cho AdamW. peft "lora": một nhóm như cũ; "ln": nhóm thứ hai LayerNorm không weight decay (như cũ,
    state_dict optimizer của run cũ vẫn nạp được). "lora+ln" (Arm 4): [LoRA + head + mask_head, lr, wd] +
    [LayerNorm, lr_ln, wd 0]. Số tham số mọi nhóm phải bằng số tham số requires_grad
    (mask_head không được rơi khỏi optimizer)."""
    named = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    nd = model.no_decay_names()
    if cfg.peft == "lora+ln":  # bias của head giữ weight decay như peft "lora" (chỉ LN khác: lr_ln, wd 0)
        groups = [{"params": [p for k, p in named if k not in nd], "weight_decay": cfg.weight_decay, "lr": cfg.lr},
                  {"params": [p for k, p in named if k in nd], "weight_decay": 0.0, "lr": cfg.lr_ln}]
    else:
        groups = [{"params": [p for k, p in named if k not in nd], "weight_decay": cfg.weight_decay}]
        if nd:  # chỉ peft "ln": LoRA giữ đúng một nhóm như cũ
            groups.append({"params": [p for k, p in named if k in nd], "weight_decay": 0.0})
    n_group, n_train = sum(p.numel() for g in groups for p in g["params"]), sum(p.numel() for _, p in named)
    if n_group != n_train:
        raise AssertionError(f"nhóm tham số có {n_group} phần tử, requires_grad có {n_train}")
    return groups


# ---------------------------------------------------------------- train
def train(cfg: TrainConfig, *, resume: bool = False, force: bool = False, vision_config=None,
          allow_cpu: bool = False, device=None) -> Path:
    """Huấn luyện một run, trả thư mục run. Không CUDA và allow_cpu=False -> RuntimeError."""
    has_cuda = torch.cuda.is_available()
    if not has_cuda and not allow_cpu:
        raise RuntimeError("Không có CUDA: train cần GPU (allow_cpu=True chỉ dành cho test).")
    device = torch.device(device or ("cuda" if has_cuda else "cpu"))
    enable_cuda_fast_paths(device)

    d = prepare_run_dir(cfg, resume=resume, force=force)
    if resume and not (d / "last.pt").exists():
        raise FileNotFoundError(f"Không có last.pt để resume trong {d}")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    model = Detector(cfg, vision_config=vision_config).to(device)
    if device.type == "cuda":
        cast_frozen_bf16(model)
    if cfg.compile:
        compile_trunk(model, device, backend=os.environ.get("FFD_COMPILE_BACKEND", "inductor"))
    commit = model.trunk.commit
    if resume:
        p = d / "run_info.json"
        info = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        if info.get("model_commit") != commit:
            raise ValueError(f"model_commit khác run cũ ({info.get('model_commit')} != {commit}); không resume")
        check_arm_constants(cfg.arm, info, "không resume")

    ds = TrainList(cfg.data_root, cfg.arm, cfg.seed, cfg.p_jpeg, cfg.jpeg_q, cfg.rep_label, cfg.strong_aug,
                   cfg.aug_manifest, with_mask=cfg.mask_loss,
                   mask_grid=model.trunk.grid)  # tự gọi allow_read train/aug
    val_bs = effective_eval_bs(cfg, device)
    if not resume:  # ghi sau khi dựng model (commit HF đã resolve) và TrainList (aug_stats)
        extra = {"model_commit": commit, "attn_implementation": model.trunk.attn_impl,
                 "n_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                 "compile": cfg.compile, "eval_batch_size": val_bs}
        if cfg.arm in AUG_ARMS:
            extra["aug_stats"] = ds.aug_stats
            if arm_constants(cfg.arm):
                extra["arm_constants"] = arm_constants(cfg.arm)
        write_run_info(d, cfg, extra)
    allow_read("train", "ffpp_val")
    val_df = frames(cfg.data_root, "ffpp", "val")
    labels = ds.items.label.to_numpy(int)
    sources = ds.items.source.to_numpy(str)
    vids = ds.items.video_id.astype(str).to_numpy()
    n = len(ds)
    if n == 0:
        raise ValueError("Tập train rỗng")
    if cfg.sampler == "balanced":
        # Số batch/epoch = Arm 0 (raw + rep đã lọc; hoặc raw với arm="raw") để bước tối ưu, cosine, patience khớp
        groups = np.where(labels == 0, "real", np.where(sources == "rep", "rep", "fake"))
        quota = BALANCED_RAW_QUOTA if cfg.arm == "raw" else BALANCED_QUOTA
        sampler = BalancedEpochBatchSampler(groups, cfg.batch_size, cfg.seed, quota,
                                            math.ceil(ds.n_arm0 / cfg.batch_size))
    else:
        sampler = EpochBatchSampler(n, cfg.batch_size, cfg.seed)
    per_epoch = len(sampler)
    total = cfg.max_epochs * per_epoch

    params = [p for p in model.parameters() if p.requires_grad]
    groups = build_param_groups(model, cfg)
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=(device.type == "cuda"))
    from transformers import get_cosine_schedule_with_warmup
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_frac * total), total)

    epoch, step, bad = 0, 0, 0
    best, best_state = None, None  # best = {"epoch", "step", "auc_frame", "bce"}
    if resume:
        ck = torch.load(d / "last.pt", map_location="cpu", weights_only=False)
        model.load_trainable(ck["trainable"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        _set_rng_state(ck["rng"])
        epoch, step, bad = int(ck["epoch"]), int(ck["step"]), int(ck["bad_epochs"])
        best, best_state = ck["best"], ck["best_state"]
        _reconcile_best(d / "best.pt", best, best_state)
        _truncate_log(d / "train_log.csv", epoch)

    name = run_name_of(cfg)
    loader = torch.utils.data.DataLoader(ds, batch_sampler=sampler,
                                         **loader_kwargs(cfg.num_workers, device, cfg.seed, persistent=True))
    val_loader = eval_loader(val_df, val_bs, device, cfg.num_workers, persistent=True)
    metric = cfg.select_metric
    use_fast_head_loss = type(model.head).loss is _ORIG_BINARY_LOSS
    is_cuda = device.type == "cuda"
    model.train()
    while epoch < cfg.max_epochs and bad < cfg.patience:
        epoch += 1
        t0 = time.perf_counter()
        ds.set_epoch(epoch)
        sampler.set_epoch(epoch)
        batches = sampler.batches
        n_batches = len(batches)
        drawn = np.fromiter((i for b in batches for i in b), dtype=np.int64)  # ảnh thực sự được bốc trong epoch
        n_seen = len(drawn)
        loss_sum_t = torch.zeros((), device=device, dtype=torch.float64)
        n_jpeg, data_s, last_check_bi = 0, 0.0, -1
        pb = progress.bar(loader, total=n_batches, desc=f"train {name} e{epoch}/{cfg.max_epochs}", unit="batch")
        t_ready = time.perf_counter()
        for bi, batch in enumerate(pb):
            data_s += time.perf_counter() - t_ready
            x = batch["image"].to(device, non_blocking=True)
            tg = {"L0": batch["target"].to(device=device, dtype=torch.float32, non_blocking=True)}
            if ds.weighted:  # chỉ khi có trọng số khác 1: run Arm 0 giữ nguyên phép tính cũ từng bit
                tg["W"] = batch["weight"].to(device=device, dtype=torch.float32, non_blocking=True)
            stress = None
            if cfg.p_stress > 0:  # mặt nạ và nhiễu đều tất định theo (seed, epoch, bước): resume tái lập đúng
                sseed = int(np.random.SeedSequence([cfg.seed, epoch, bi]).generate_state(1)[0])
                stress = draw_stress_mask(batch["label"], cfg.p_stress, torch.Generator().manual_seed(sseed))
                model.seed_stress(sseed + 1)
            with _autocast(device):
                pred = model(x) if stress is None else model(x, stress)  # giữ stress trên CPU để không sync GPU->CPU
                loss = model.head.compute_loss(pred, tg) if use_fast_head_loss else model.head.loss(pred, tg)[0]
            if cfg.mask_loss:  # Arm 3: loss phụ trên patch token; mask_w = 0 cho FF++ fake (không có mask)
                mw = batch["mask_w"].to(device, non_blocking=True)
                if stress is not None:  # patch_last của hàng bị stress chứa nhiễu đúng ở vùng mask GT: bỏ khỏi loss mask
                    mw = mw * (~stress).to(device=device, dtype=mw.dtype, non_blocking=True)
                loss = loss + mask_loss(pred["mask_logit"], batch["mask"].to(device, non_blocking=True), mw, cfg.lambda_seg)
            check_now = (not is_cuda) or bi == 0 or (bi + 1) % SYNC_EVERY == 0 or bi == n_batches - 1
            if check_now and not torch.isfinite(loss):
                err = {"epoch": epoch, "step": step + 1, "loss": float(loss.detach()),
                       "video_ids": sorted(set(vids[batches[bi]].tolist()))}
                write_json_atomic(err, d / "error.json")
                pb.close()
                raise FloatingPointError(f"Loss không hữu hạn ở epoch {epoch} step {step + 1}; "
                                         f"video_id={err['video_ids']}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            loss_detached = loss.detach()
            loss_sum_t += loss_detached.to(torch.float64) * len(x)
            if not cfg.strong_aug:
                n_jpeg += int(batch["jpeg"].sum())
            if check_now:
                if not torch.isfinite(loss_sum_t):
                    win = [i for b in batches[last_check_bi + 1:bi + 1] for i in b]
                    err = {"epoch": epoch, "step": step, "loss": float(loss_detached),
                           "video_ids": sorted(set(vids[win].tolist()))}
                    write_json_atomic(err, d / "error.json")
                    pb.close()
                    raise FloatingPointError(f"Loss không hữu hạn ở epoch {epoch} step {step}; "
                                             f"video_id={err['video_ids']}")
                last_check_bi = bi
                pb.set_postfix(loss=f"{float(loss_detached):.4f}", refresh=False)
            t_ready = time.perf_counter()
        pb.close()
        loss_sum = float(loss_sum_t.item())

        t_val = time.perf_counter()
        m = _validate(model, val_df, cfg, device, loader=val_loader)
        val_s = time.perf_counter() - t_val
        new = (m["auc_frame"], m["bce"])
        old = None if best is None else (best["auc_frame"], best["bce"])
        if is_better(new, old, metric=metric):
            best = {"epoch": epoch, "step": step, "auc_frame": m["auc_frame"], "bce": m["bce"]}
            best_state = model.trainable_state_dict()
            _atomic_save({"trainable": best_state, **best}, d / "best.pt")
        bad = 0 if improved(new, old, metric=metric) else bad + 1
        _append_log(d / "train_log.csv", {
            "epoch": epoch, "step": step, "train_loss": loss_sum / n_seen, "lr": sched.get_last_lr()[0],
            "val_auc_frame": m["auc_frame"], "val_bce": m["bce"], "val_acc": m["acc"],
            "val_precision": m["precision"], "val_recall": m["recall"], "val_f1": m["f1"],
            "frac_real": float(np.mean(labels[drawn] == 0)), "frac_rep": float(np.mean(sources[drawn] == "rep")),
            "frac_jpeg": "" if cfg.strong_aug else n_jpeg / n_seen,  # StrongAug có JPEG riêng: cột này không áp dụng
            "seconds": time.perf_counter() - t0, "data_seconds": data_s, "val_seconds": val_s})
        _atomic_save({"trainable": model.trainable_state_dict(), "optimizer": opt.state_dict(),
                      "scheduler": sched.state_dict(), "rng": _rng_state(), "epoch": epoch, "step": step,
                      "best": best, "best_state": best_state, "bad_epochs": bad}, d / "last.pt")
        print(f"[{name}] epoch {epoch}: loss {loss_sum / n_seen:.4f} | "
              f"val ACC {m['acc']:.4f} AUC {m['auc_frame']:.4f} "
              f"PREC {m['precision']:.4f} REC {m['recall']:.4f} F1 {m['f1']:.4f} BCE {m['bce']:.4f} | "
              f"best e{best['epoch']}, bad {bad}/{cfg.patience}", file=sys.stderr, flush=True)

    write_json_atomic({"epochs_run": epoch, "best_epoch": None if best is None else best["epoch"],
                       "stopped_early": bad >= cfg.patience and epoch < cfg.max_epochs, "total_steps": step}, d / "done.flag")
    return d
