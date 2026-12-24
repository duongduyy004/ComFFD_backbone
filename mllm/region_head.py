"""Đầu vùng (Pha 2): từ token patch ĐÓNG BĂNG của specialist, cho biết vùng nào (eyes, nose, mouth, skin) bị thay và ở đâu.

Mô hình: gộp nhiều tầng token -> mỗi vùng một bản đồ logit 16x16 (`maps`) -> logit vùng đọc từ đặc trưng được gom bằng
chính bản đồ đó (softmax) trừ ngữ cảnh toàn mặt. Vì vậy điểm vùng và bản đồ không thể nói hai chuyện khác nhau.

Nhãn (E0, `preprocessing/ffpp_labels_e0.py`): `lab_*` = 1 bị dán, 0 không, -1 không rõ (bỏ khỏi loss và chỉ số).
Mask là mask DÁN THẬT dựng lại từ `mask_path` (lưu trước khi làm mềm) và tham số trong manifest; xem `paste_mask`.

Dữ liệu train: rep + ảnh real cùng khung hình + fake gốc của FF++ train (`labels_fake_train`, nhãn `vis_*` theo ΔE), lấy đều
theo method. Thêm fake gốc từ 24/12/2026: đầu chỉ học trên rep nêu sai vùng ở fake gốc NT. `--fake-per-batch 0` = bản cũ.

Loss = vùng + MAP_WEIGHT * bản đồ, tính riêng cho rep và fake gốc rồi cộng:
- vùng: BCE, trọng số theo (method, vùng, nhãn) để trong mỗi method hai lớp nặng bằng nhau. Không có bước này thì "đoán
  method" đã cho Part-AUC khoảng 0.70. Ảnh real vào train với cả 4 vùng = 0, trọng số REAL_WEIGHT.
- bản đồ: hợp 4 bản đồ khớp mask dán; bản đồ của vùng nhãn 0 (và cả 4 bản đồ trên ảnh real) bị ép về 0.

Đối chứng `control`: cùng kiến trúc, cùng nhãn và mask, nhưng train trên ảnh REAL cùng khung hình (mask của fake gốc được chuyển
sang khung crop real) nên chỉ học được vị trí, giải phẫu và cách chọn vùng. Part-AUC của nó chấm trên ảnh real; patch-AUC chấm trên cùng ảnh với đầu chính.
Đối chứng `method_prior`: mask trung bình của từng method trên fake gốc train; mạnh hơn `control` vì biết trước method.

`lora_loc` (24/12/2026, lần train 3): LoRA riêng ở LOC_LAYERS tầng cuối của CLIP, chỉ phục vụ đầu vùng. Token của các tầng đó được
tính lại từ đầu vào của tầng đầu tiên có LoRA; trọng số, CLS và điểm của specialist không đổi. Với tap 12, 18, 24 và 6 tầng cuối thì chỉ
token tầng 24 thay đổi. Đầu đối chứng có `lora_loc` riêng cùng cỡ, để hai bên chỉ khác nhau ở ảnh đầu vào. `--loc-layers 0` = bản cũ.

Cách nêu vùng (`calibrate`, `name_regions`): chỉ nêu khi specialist báo fake (ngưỡng để tối đa REAL_BUDGET ảnh real val bị báo nhầm); vùng
nào vượt ngưỡng riêng thì nêu, không vùng nào vượt thì nêu vùng gần ngưỡng nhất. Mốc "luôn mouth" chịu cùng điều kiện specialist.

Quy tắc (chốt 24/12/2026, trước khi train): không chọn epoch, lr, rank hay layer theo val; chấm epoch cuối. Số chính là Part-AUC
TRONG TỪNG METHOD, chỉ lấy ô (method, vùng) có >= MIN_CELL ảnh mỗi lớp. Cổng: xem `gate` (bản 3, sửa SAU khi xem kết quả lần train 2,
trước lần train 3; đây là lần thử cuối trên FF++ val). Ngưỡng fit trên FF++ val, mọi chỉ số cần ngưỡng trên val đều cross-fit theo tid.
`eval --split test` chỉ báo cáo, dùng nguyên ngưỡng đã lưu.

Chạy từ `detector/`:
    python -m mllm.region_head train --run backbones/clip_vit_l14/lora/checkpoints/raw_rep_s321 --data-root <data_root>
    python -m mllm.region_head eval --head checkpoints/region_head/raw_rep_s321_fake16_loc6 --split test --data-root <data_root>
Cần `<data_root>/ffpp/e0/` (gồm phần `train_fake`). Trạng thái: chỉ mới test trên CPU với CLIP tí hon; bản có `lora_loc` chưa chạy với trọng số thật.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ffd import io_utils, progress, stats
from ffd.data import ffpp
from ffd.data.transforms import SIZE, eval_transform, to_size
from ffd.guards import LeakageError, allow_read
from ffd.train import loader_kwargs
from .data import load_aug_with_regions
from .rewards import VALID_REGIONS as REGIONS, parse_gt_regions
from .specialist import FrozenSpecialist

METHODS = ("DF", "F2F", "FS", "NT", "FSh")
KEY = ["tid", "frame_idx", "method"]
LAB, VIS = [f"lab_{r}" for r in REGIONS], [f"vis_{r}" for r in REGIONS]
MASK_POS, MASK_NEG = 0.5, 0.05    # patch bị thay / sạch; ở giữa thì bỏ
MAX_CELL_WEIGHT = 10.0            # trần trọng số cho ô (method, vùng, nhãn) hiếm
REAL_WEIGHT, MAP_WEIGHT, FAKE_WEIGHT = 0.5, 0.5, 1.0
MIN_CELL = 30
GATE = {"part_auc": 0.80, "part_bacc": 0.70, "control_max": 0.60, "cond_auc": 0.75, "real_flagged": 0.08}
REAL_BUDGET = 0.07                # tỉ lệ real val được phép báo nhầm khi đặt ngưỡng specialist; dưới trần của cổng một chút
LOC_LAYERS, LOC_RANK, LOC_LR = 6, 8, 1e-4
PARTIAL_METHODS = ("NT", "F2F")   # method không đổi cả mặt: chỉ ở đây mới kiểm được khả năng phân biệt vùng
MIN_TRAIN, MIN_VAL = 2000, 500


# ---------------------------------------------------------------- mask và dữ liệu
def _odd(k: float, s: float) -> int:
    """`rep_core.odd_scaled`: số lẻ >= 3 gần nhất với k*s, hòa thì lấy số lớn hơn."""
    lo = 2 * int(np.floor((k * s - 1) / 2)) + 1
    return max(3, lo + 2 if k * s - lo >= lo + 2 - k * s else lo)


def paste_mask(m0: np.ndarray, s: float, k1: int, k2: int, sigma: float) -> np.ndarray:
    """Vùng dán thật {M > 0.5 r} (bool) từ mask trước khi làm mềm; chép các bước của `rep_core.soft_mask`.

    Bỏ bước cắt theo hợp vùng đã bốc vì bước đó cần BiSeNet: trên 80 rep train thật, IoU trung vị 1.00 và 0.8% patch 16x16
    khác trạng thái (dùng thẳng `mask_path`: 10.8%)."""
    ell = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))  # noqa: E731
    solid = cv2.morphologyEx(m0.astype(np.uint8), cv2.MORPH_CLOSE, ell(_odd(13, s)))
    p = 1 - np.pad(solid, 1)  # lấp lỗ
    cv2.floodFill(p, None, (0, 0), 2)
    solid = (p != 2)[1:-1, 1:-1].astype(np.uint8)
    n, cc = cv2.connectedComponents(solid, connectivity=8)
    area = np.bincount(cc.ravel(), minlength=n)
    out = np.zeros(solid.shape, bool)
    if n <= 1:
        return out
    floor = max(round(20 * s ** 2), 0.1 * area[1:].max())
    for i in range(1, n):
        if area[i] < floor:
            continue
        c = (cc == i).astype(np.uint8)
        e = cv2.erode(c, ell(k1))
        M = cv2.GaussianBlur((e if e.any() else c).astype(np.float32), (k2, k2), sigma)
        out |= M > 0.5 * M.max()
    return out


def _labels(data_root, split: str, kind: str) -> pd.DataFrame:
    d = ffpp.ffpp_dir(data_root) / "e0"
    p = d / f"labels_{kind}_{split}.parquet"
    if not p.exists():
        extra = " --splits train_fake" if (split, kind) == ("train", "fake") else ""
        raise FileNotFoundError(f"Không thấy {p}: chạy preprocessing/ffpp_labels_e0.py{extra}")
    done = d / "_state" / ("train_fake" if (split, kind) == ("train", "fake") else split) / "complete.json"
    if done.exists() and json.loads(done.read_text(encoding="utf-8")).get("limit") is not None:
        raise ValueError(f"{p.name} là bản chạy thử --limit: chạy lại ffpp_labels_e0.py không có --limit")
    out = pd.read_parquet(p)
    return out.assign(tid=out.tid.astype(str), frame_idx=out.frame_idx.astype(int))


def _guard(split: str) -> str:
    if split not in ("train", "val", "test"):
        raise LeakageError(f"split lạ {split!r}")
    stage = "eval" if split == "test" else "train"
    allow_read(stage, f"ffpp_{split}")
    return stage


def load_rep(data_root, split: str) -> pd.DataFrame:
    """Rep kèm ảnh real cùng khung hình, nhãn E0 và tham số dựng mask."""
    stage = _guard(split)
    aug, _ = load_aug_with_regions(data_root, "manifest_aug" if split == "train" else f"manifest_aug_{split}",
                                   filter_rep=False, stage=stage,
                                   guard_what="ffpp_aug" if split == "train" else f"ffpp_{split}")
    raw = ffpp.frames(data_root, "ffpp", split)
    real = raw[raw.label.astype(int) == 0]
    real = pd.DataFrame({"tid": real.tid.astype(str), "frame_idx": real.frame_idx.astype(int), "real_path": real.path,
                         "eye_dist": real.eye_dist.astype(float)})
    foreign = sorted(set(aug.tid) - set(real.tid))
    if foreign:
        raise LeakageError(f"rep {split} có tid ngoài split {split} (ví dụ {foreign[0]!r})")
    cols = [*KEY, "path", "mask_path", "regions", "r", "blur1_k", "blur2_k", "blur2_sigma"]
    out = aug[cols].merge(real, on=["tid", "frame_idx"], how="left", validate="m:1")
    out = out.merge(_labels(data_root, split, "rep")[[*KEY, *LAB, *VIS]], on=KEY, how="left", validate="1:1")
    if out.real_path.isna().any() or out[LAB].isna().any().any():
        raise ValueError(f"rep {split}: có dòng thiếu ảnh real hoặc nhãn E0 (nhãn E0 có đúng bộ rep này không?)")
    out[LAB + VIS] = out[LAB + VIS].astype(int)
    pj = json.loads((ffpp.ffpp_dir(data_root) / "params.json").read_text(encoding="utf-8"))
    out["scale"] = out.eye_dist / float(pj.get("config", {}).get("eye_dist_ref", 66.07))
    return out


def load_fake(data_root, split: str) -> pd.DataFrame:
    """Fake gốc căn được với real, nhãn `vis_*` và mask pixel (255 đổi, 0 không, 128 không biết).
    `ox`, `oy`: vị trí góc crop fake trong khung crop real (F2F/NT bị cắt giữa theo chiều rộng nguồn)."""
    _guard(split)
    root, d = ffpp.ffpp_dir(data_root), _labels(data_root, split, "fake")
    d = d[d.status == "ok"].reset_index(drop=True)
    raw = ffpp.frames(data_root, "ffpp", split)
    raw = raw.assign(path=[p.relative_to(root).as_posix() for p in raw.path]).set_index("path")
    if not raw.index.is_unique or not set(d.path) | set(d.real_path) <= set(raw.index):
        raise LeakageError(f"nhãn fake {split} có ảnh ngoài split {split} của manifest_raw")
    f, r = raw.loc[d.path].reset_index(), raw.loc[d.real_path].reset_index()
    if (f.label.astype(int) != 1).any() or (r.label.astype(int) != 0).any():
        raise ValueError(f"nhãn fake {split}: cột path/real_path không đúng loại ảnh")
    return d.assign(path=[root / p for p in d.path], real_path=[root / p for p in d.real_path],
                    mask_path=[root / p for p in d.mask_path],
                    ox=(f.crop_x0 + (r.src_w - f.src_w) // 2 - r.crop_x0).astype(int), oy=(f.crop_y0 - r.crop_y0).astype(int))


def shift_mask(m: np.ndarray, ox: int, oy: int, shape: tuple[int, int]) -> np.ndarray:
    """Mask trên khung crop fake -> khung crop real; phần fake không phủ là 128."""
    out = np.full(shape, 128, np.uint8)
    (h, w), (H_, W_) = m.shape, shape
    y0, x0, y1, x1 = max(0, oy), max(0, ox), min(H_, oy + h), min(W_, ox + w)
    if y1 > y0 and x1 > x0:
        out[y0:y1, x0:x1] = m[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    return out


def _grid(m: np.ndarray, grid: int) -> torch.Tensor:
    return F.avg_pool2d(torch.from_numpy(to_size(m.astype(np.float32)))[None, None], SIZE // grid).flatten()


class RepData(Dataset):
    """Ảnh rep, ảnh real, mask dán trên lưới, nhãn vùng, chỉ số method. `flip`: cột bool, lật cả ba."""

    def __init__(self, df: pd.DataFrame, grid: int, flip: np.ndarray | None = None):
        self.rows = df[["path", "real_path", "mask_path", "scale", "blur1_k", "blur2_k", "blur2_sigma"]].to_dict("records")
        self.y = np.array(df[LAB], np.int64)
        self.m = np.array([METHODS.index(v) for v in df.method])
        self.grid, self.flip = grid, flip

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        rep, real = (eval_transform(io_utils.read_image(r[k])) for k in ("path", "real_path"))
        m0 = io_utils.read_image(r["mask_path"])[:, :, 0] > 127
        mask = _grid(paste_mask(m0, r["scale"], int(r["blur1_k"]), int(r["blur2_k"]), float(r["blur2_sigma"])), self.grid)
        if self.flip is not None and self.flip[i]:
            rep, real = rep.flip(-1), real.flip(-1)
            mask = mask.view(self.grid, self.grid).flip(-1).flatten()
        return {"rep": rep, "real": real, "mask": mask, "y": torch.from_numpy(self.y[i]), "m": int(self.m[i])}


def _grid3(m: np.ndarray, grid: int) -> torch.Tensor:
    """Lưới của mask 255/0/128; patch chạm phần không biết được coi như ở giữa nên bị bỏ."""
    g = _grid(m == 255, grid)
    g[_grid(m == 128, grid) > 0] = 0.25
    return g


class FakeData(Dataset):
    """Fake gốc. `paired`: thêm ảnh real cùng khung hình và mask trên khung crop real (cho đối chứng lúc train)."""

    def __init__(self, df: pd.DataFrame, grid: int, flip: np.ndarray | None = None, paired: bool = False):
        self.rows = df[["path", "mask_path", *(["real_path", "ox", "oy"] if paired else [])]].to_dict("records")
        self.y = np.array(df[VIS], np.int64)
        self.m = np.array([METHODS.index(v) for v in df.method])
        self.grid, self.flip, self.paired = grid, flip, paired

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        m = io_utils.read_image(r["mask_path"])[:, :, 0]
        out = {"img": eval_transform(io_utils.read_image(r["path"])), "mask": _grid3(m, self.grid),
               "y": torch.from_numpy(self.y[i]), "m": int(self.m[i])}
        if self.paired:
            real = io_utils.read_image(r["real_path"])
            out |= {"real": eval_transform(real), "real_mask": _grid3(shift_mask(m, r["ox"], r["oy"], real.shape[:2]), self.grid)}
        if self.flip is not None and self.flip[i]:
            for k in ("img", "real"):
                if k in out:
                    out[k] = out[k].flip(-1)
            for k in ("mask", "real_mask"):
                if k in out:
                    out[k] = out[k].view(self.grid, self.grid).flip(-1).flatten()
        return out


# ---------------------------------------------------------------- mô hình
class SpatialRegionEvidenceHead(nn.Module):
    def __init__(self, dim: int, n_layers: int, grid: int = 16, width: int = 256, dropout: float = 0.1):
        super().__init__()
        self.cfg = dict(dim=dim, n_layers=n_layers, grid=grid, width=width, dropout=dropout)
        n, r = grid * grid, len(REGIONS)
        self.norms = nn.ModuleList(nn.BatchNorm1d(dim, affine=False) for _ in range(n_layers))
        self.proj = nn.ModuleList(nn.Linear(dim, width) for _ in range(n_layers))
        self.pos = nn.Parameter(torch.zeros(n, width))        # vị trí trên khung crop mặt
        self.mix = nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width), nn.GELU())
        self.map = nn.Linear(width, r)
        self.map_prior = nn.Parameter(torch.full((n, r), -2.0))  # tiên nghiệm giải phẫu học được của từng vùng
        self.score = nn.Parameter(torch.zeros(r, width))
        self.map_gain = nn.Parameter(torch.ones(r))
        self.bias = nn.Parameter(torch.zeros(r))
        nn.init.normal_(self.score, std=0.02)
        nn.init.normal_(self.map.weight, std=0.02)
        nn.init.zeros_(self.map.bias)

    def forward(self, layers: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Danh sách [B, N, D] theo tầng -> (logit vùng [B, R], logit bản đồ [B, R, N])."""
        if len(layers) != len(self.proj):
            raise ValueError(f"cần {len(self.proj)} tầng token, nhận {len(layers)}")
        h = sum(p(bn(t.flatten(0, 1)).view_as(t)) for t, bn, p in zip(layers, self.norms, self.proj)) / len(layers)
        h = self.mix(h + self.pos)
        maps = (self.map(h) + self.map_prior).transpose(1, 2)
        att = maps.softmax(-1)
        pooled = att @ h - h.mean(1, keepdim=True)  # đặc trưng nơi nghi ngờ nhất so với cả khuôn mặt
        z = (pooled * self.score).sum(-1) + self.map_gain * (att * maps).sum(-1) + self.bias
        return z, maps


class LoraLoc(nn.Module):
    """LoRA cho q_proj/v_proj của `last` tầng cuối, gắn bằng hook chỉ trong lúc `forward` chạy nên specialist không biết đến nó.
    B khởi tạo 0: lúc đầu token trùng token đóng băng."""
    TARGETS = ("q_proj", "v_proj")

    def __init__(self, dim: int, last: int = LOC_LAYERS, rank: int = LOC_RANK, alpha: float | None = None):
        super().__init__()
        alpha = float(rank if alpha is None else alpha)
        self.cfg = dict(dim=dim, last=last, rank=rank, alpha=alpha)
        self.last, self.scale = last, alpha / rank
        self.A = nn.Parameter(torch.empty(last, len(self.TARGETS), rank, dim))
        self.B = nn.Parameter(torch.zeros(last, len(self.TARGETS), dim, rank))
        nn.init.kaiming_uniform_(self.A.view(-1, dim), a=math.sqrt(5))  # như peft

    def _hook(self, i: int, j: int):
        return lambda mod, inp, out: out + self.scale * ((inp[0] @ self.A[i, j].T) @ self.B[i, j].T).to(out.dtype)

    def forward(self, spec: FrozenSpecialist, toks: list[torch.Tensor], h: torch.Tensor) -> list[torch.Tensor]:
        """toks: token đóng băng theo spec.tap_layers; h: đầu vào [B, 1+N, D] của tầng đầu tiên có LoRA. Trả toks với các tầng sau đó tính lại."""
        layers, start = _layers(spec), len(_layers(spec)) - self.last
        new, hooks = {}, []
        try:
            for i, layer in enumerate(layers[start:]):
                hooks += [getattr(layer.self_attn, t).register_forward_hook(self._hook(i, j)) for j, t in enumerate(self.TARGETS)]
            with _autocast(h):
                for k, layer in enumerate(layers[start:], start + 1):
                    h = layer(h, None)
                    h = h[0] if isinstance(h, tuple) else h
                    if k in spec.tap_layers:
                        new[k] = h[:, 1:].float()
        finally:
            for q in hooks:
                q.remove()
        return [new.get(k, t) for k, t in zip(spec.tap_layers, toks)]


def _autocast(x: torch.Tensor):
    return torch.autocast("cuda", dtype=torch.bfloat16) if x.device.type == "cuda" else contextlib.nullcontext()


def _layers(spec):
    m = spec.detector.trunk.base
    return (m.get_base_model() if hasattr(m, "get_base_model") else m).encoder.layers


def build_heads(head_cfg: dict, loc_cfg: dict | None) -> nn.ModuleDict:
    """main, control; thêm loc_main, loc_control nếu dùng `lora_loc`."""
    out = {k: SpatialRegionEvidenceHead(**head_cfg) for k in ("main", "control")}
    if loc_cfg:
        out |= {f"loc_{k}": LoraLoc(**loc_cfg) for k in ("main", "control")}
    return nn.ModuleDict(out)


def encode(spec, heads, imgs: torch.Tensor) -> dict:
    """Specialist đóng băng: {toks, h (đầu vào tầng đầu tiên có lora_loc, None nếu không dùng), logit real/fake}."""
    got, hook = [], None
    if "loc_main" in heads:
        first = _layers(spec)[len(_layers(spec)) - heads["loc_main"].last]
        hook = first.register_forward_pre_hook(lambda mod, a, kw: got.append(a[0] if a else kw["hidden_states"]), with_kwargs=True)
    try:
        out = spec(imgs)
    finally:
        if hook is not None:
            hook.remove()
    with torch.no_grad():
        logit = spec.detector.head(out)["logit"]
    return {"toks": out["patch_layers"], "h": got[0].detach() if got else None, "logit": logit}


def tokens(spec, heads, name: str, enc: dict, rows) -> list[torch.Tensor]:
    """Token mà đầu `name` được đọc, cho các dòng `rows` của `encode`."""
    toks = [t[rows] for t in enc["toks"]]
    return heads[f"loc_{name}"](spec, toks, enc["h"][rows]) if enc["h"] is not None else toks


def cell_weights(df: pd.DataFrame, cols: list[str] = LAB) -> torch.Tensor:
    """[method, vùng, nhãn]: 0.5 / P(nhãn | method, vùng), chặn trên MAX_CELL_WEIGHT; ô rỗng = 0."""
    w = torch.zeros(len(METHODS), len(REGIONS), 2)
    y, m = df[cols].to_numpy(), df.method.to_numpy()
    for i, name in enumerate(METHODS):
        for j in range(len(REGIONS)):
            v = y[m == name, j]
            n = np.array([(v == 0).sum(), (v == 1).sum()])
            for c in (0, 1):
                if n[c]:
                    w[i, j, c] = min(MAX_CELL_WEIGHT, 0.5 * n.sum() / n[c])
    return w


def region_loss(z: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """BCE có trọng số; vùng -1 không tham gia. w: [B, R]."""
    w = w * (y >= 0)
    return (F.binary_cross_entropy_with_logits(z, y.clamp(min=0).float(), reduction="none") * w).sum() / w.sum().clamp(min=1)


def map_loss(maps: torch.Tensor, mask: torch.Tensor | None, y: torch.Tensor) -> torch.Tensor:
    """Hợp các bản đồ khớp mask (patch dương và âm nặng bằng nhau) + ép bản đồ của vùng nhãn 0 về 0.
    mask None: ảnh không bị sửa, chỉ có phần ép về 0."""
    off = (F.softplus(maps).mean(-1) * (y == 0)).sum() / (y == 0).sum().clamp(min=1)
    if mask is None:
        return off
    log_no = -F.softplus(maps).sum(1)                                  # log P(không vùng nào bị thay ở patch này)
    log_yes = torch.log(-torch.expm1(log_no.clamp(max=-1e-6)))
    pos, neg = (mask >= MASK_POS).float(), (mask <= MASK_NEG).float()
    ce = -(log_yes * pos).sum(1) / pos.sum(1).clamp(min=1) - (log_no * neg).sum(1) / neg.sum(1).clamp(min=1)
    return 0.5 * ce.mean() + off


def total_loss(head, toks, y, mask, weights, m, real_toks=None, extra=None) -> tuple[torch.Tensor, dict]:
    """real_toks: ảnh real thật sự (đầu chính); None với đối chứng.
    extra: (token, y, mask, weights, m) của fake gốc, cộng với trọng số FAKE_WEIGHT."""
    sets = [(toks, y, mask, weights, m, 1.0)] + ([(*extra, FAKE_WEIGHT)] if extra is not None else [])
    groups = [s[0] for s in sets] + ([real_toks] if real_toks is not None else [])
    # cùng một forward để BatchNorm thấy mọi loại ảnh
    z, maps = head([torch.cat(layer) for layer in zip(*groups)])
    sizes = [len(g[0]) for g in groups]
    zs, ms = z.split(sizes), maps.split(sizes)
    lr_ = lm = 0.0
    for zi, mi, (_, yi, ki, wi, me, scale) in zip(zs, ms, sets):
        w = wi[me[:, None], torch.arange(yi.shape[1], device=yi.device), yi.clamp(min=0)]
        lr_, lm = lr_ + scale * region_loss(zi, yi, w), lm + scale * map_loss(mi, ki, yi)
    if real_toks is not None:
        zero = torch.zeros(zs[-1].shape, dtype=torch.long, device=z.device)
        lr_ = lr_ + REAL_WEIGHT * region_loss(zs[-1], zero, torch.ones_like(zs[-1]))
        lm = lm + REAL_WEIGHT * map_loss(ms[-1], None, zero)
    return lr_ + MAP_WEIGHT * lm, {"region": float(lr_.detach()), "map": float(lm.detach())}


# ---------------------------------------------------------------- train và suy luận
def sample_by_method(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """n dòng, đều theo method, thứ tự trộn; method ít ảnh hơn phần của nó thì lặp lại (đi hết rồi mới lặp)."""
    idx = [np.flatnonzero(df.method.to_numpy() == m) for m in METHODS]
    idx = [i for i in idx if len(i)]
    k = math.ceil(n / len(idx))
    pick = [np.concatenate([rng.permutation(i) for _ in range(math.ceil(k / len(i)))])[:k] for i in idx]
    return df.iloc[rng.permutation(np.concatenate(pick))[:n]].reset_index(drop=True)


def fit(spec, df: pd.DataFrame, fake: pd.DataFrame | None, *, epochs: int, per_epoch: int, batch_size: int,
        fake_per_batch: int, lr: float, weight_decay: float, seed: int, device, loc_layers: int = LOC_LAYERS,
        loc_rank: int = LOC_RANK, loc_lr: float = LOC_LR, num_workers: int = 0) -> tuple[nn.ModuleDict, list[dict], torch.Tensor]:
    """(hai đầu, log, mask trung bình theo method trên fake gốc train [method, patch]; NaN nếu không dùng fake gốc)."""
    n = min(per_epoch, len(df))
    if n < batch_size:
        raise ValueError(f"cần ít nhất {batch_size} rep train mỗi epoch, có {n}")
    torch.manual_seed(seed)
    n_blocks = len(_layers(spec))
    if loc_layers and not n_blocks - max(spec.tap_layers) < loc_layers <= n_blocks:
        raise ValueError(f"lora_loc ở {loc_layers} tầng cuối không chạm tới tap_layers {spec.tap_layers}")
    heads = build_heads(dict(dim=spec.dim, n_layers=len(spec.tap_layers), grid=spec.grid),
                        dict(dim=spec.dim, last=loc_layers, rank=loc_rank) if loc_layers else None).to(device)
    weights = cell_weights(df).to(device)
    use_fake = fake is not None and fake_per_batch > 0
    fweights = cell_weights(fake, VIS).to(device) if use_fake else None
    psum, pcnt = torch.zeros(2, len(METHODS), spec.grid ** 2)
    par = [(p, k.startswith("loc_")) for k, h in heads.items() for p in h.parameters()]
    groups = [{"params": [p for p, loc in par if not loc and p.ndim >= 2], "weight_decay": weight_decay},
              {"params": [p for p, loc in par if not loc and p.ndim < 2], "weight_decay": 0.0}]
    if loc_layers:
        groups.append({"params": [p for p, loc in par if loc], "weight_decay": weight_decay, "lr": loc_lr})
    opt = torch.optim.AdamW(groups, lr=lr)
    total, step, log = epochs * (n // batch_size), 0, []
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / total)))
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(len(df)) for _ in range(math.ceil(epochs * n / len(df)))])
    heads.train()
    for ep in range(epochs):  # đi hết kho rep rồi mới lặp lại
        part = df.iloc[order[ep * n:(ep + 1) * n]].reset_index(drop=True)
        loader = DataLoader(RepData(part, spec.grid, rng.random(n) < 0.5), batch_size=batch_size, drop_last=True,
                            **loader_kwargs(num_workers, device, seed + ep))
        sums: dict = {}
        if use_fake:
            nf = len(loader) * fake_per_batch
            floader = DataLoader(FakeData(sample_by_method(fake, nf, rng), spec.grid, rng.random(nf) < 0.5, paired=True),
                                 batch_size=fake_per_batch, **loader_kwargs(num_workers, device, seed + 1000 + ep))
            pairs = zip(loader, floader)
        else:
            pairs = ((b, None) for b in loader)
        for b, fb in progress.bar(pairs, desc=f"region_head {ep + 1}/{epochs}", unit="batch", leave=False, total=len(loader)):
            y, mask, m = (b[k].to(device, non_blocking=True) for k in ("y", "mask", "m"))
            k = len(y)
            q = len(fb["y"]) if fb is not None else 0
            imgs = [b["rep"], b["real"]] + ([fb["img"], fb["real"]] if q else [])
            enc = encode(spec, heads, torch.cat(imgs).to(device, non_blocking=True))
            # thứ tự ảnh: rep, real, fake gốc, real của fake gốc. Đối chứng chỉ thấy ảnh real
            tm = tokens(spec, heads, "main", enc, slice(0, 2 * k + q))
            tc = tokens(spec, heads, "control", enc, torch.cat([torch.arange(k, 2 * k), torch.arange(2 * k + q, 2 * (k + q))]).to(device))
            ex_main = ex_ctrl = None
            if q:
                fy, fm, fk, fr = (fb[v].to(device, non_blocking=True) for v in ("y", "m", "mask", "real_mask"))
                ex_main = ([t[2 * k:] for t in tm], fy, fk, fweights, fm)
                ex_ctrl = ([t[k:] for t in tc], fy, fr, fweights, fm)
                known = ((fb["mask"] >= MASK_POS) | (fb["mask"] <= MASK_NEG)).float()
                psum.index_add_(0, fb["m"], (fb["mask"] >= MASK_POS).float())
                pcnt.index_add_(0, fb["m"], known)
            loss, d1 = total_loss(heads["main"], [t[:k] for t in tm], y, mask, weights, m, real_toks=[t[k:2 * k] for t in tm], extra=ex_main)
            lc, d2 = total_loss(heads["control"], [t[:k] for t in tc], y, mask, weights, m, extra=ex_ctrl)  # không chung tham số
            opt.zero_grad(set_to_none=True)
            (loss + lc).backward()
            for h in heads.values():
                nn.utils.clip_grad_norm_(h.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            for name, d in (("main", d1), ("control", d2)):
                for part_, v in d.items():
                    sums[f"{name}_{part_}"] = sums.get(f"{name}_{part_}", 0.0) + v / len(loader)
        if not all(np.isfinite(list(sums.values()))):
            raise FloatingPointError(f"loss không hữu hạn ở epoch {ep + 1}: {sums}")
        log.append({"epoch": ep + 1, "step": step, **sums})
    prior = psum / pcnt.clamp(min=1) if use_fake else torch.full_like(psum, float("nan"))
    return heads.eval(), log, prior


def _patch_auc(mask: np.ndarray, score: np.ndarray) -> float:
    use = (mask >= MASK_POS) | (mask <= MASK_NEG)
    y = mask[use] >= MASK_POS
    return stats.auc(y, score[use]) if 0 < y.sum() < len(y) else float("nan")


def _union(maps: torch.Tensor) -> np.ndarray:
    return F.softplus(maps).sum(1).float().cpu().numpy()  # đơn điệu theo xác suất hợp


@torch.no_grad()
def predict_rep(spec, heads, df, *, batch_size: int, device, num_workers: int = 0) -> pd.DataFrame:
    """Mỗi dòng: z_<vùng> (đầu chính, rep), real_<vùng> (đầu chính, ảnh real), ctrl_<vùng> (đối chứng, ảnh real),
    spec / spec_real (logit specialist của rep / ảnh real), patch-AUC."""
    out = []
    loader = DataLoader(RepData(df, spec.grid), batch_size=batch_size, **loader_kwargs(num_workers, device))
    for b in progress.bar(loader, desc="chấm rep", unit="batch", leave=False):
        k = len(b["y"])
        enc = encode(spec, heads, torch.cat([b["rep"], b["real"]]).to(device))
        (z, maps), (zc, mc) = (heads[n](tokens(spec, heads, n, enc, slice(None))) for n in ("main", "control"))
        z, zr, zc, u, uc = z[:k].cpu().numpy(), z[k:].cpu().numpy(), zc[k:].cpu().numpy(), _union(maps[:k]), _union(mc[:k])
        sp = enc["logit"].float().cpu().numpy()
        for i, mask in enumerate(b["mask"].numpy()):
            out.append({**{f"{p}_{r}": float(a[i, j]) for p, a in (("z", z), ("real", zr), ("ctrl", zc))
                           for j, r in enumerate(REGIONS)},
                        "spec": float(sp[i]), "spec_real": float(sp[k + i]), "patch_auc": _patch_auc(mask, u[i]), "patch_auc_ctrl": _patch_auc(mask, uc[i])})
    return pd.concat([df[[*KEY, "regions", "r", *LAB, *VIS]].reset_index(drop=True), pd.DataFrame(out)], axis=1)


@torch.no_grad()
def predict_fake(spec, heads, df, prior: torch.Tensor, *, batch_size: int, device, num_workers: int = 0) -> pd.DataFrame:
    out, prior = [], prior.cpu().numpy()
    loader = DataLoader(FakeData(df, spec.grid), batch_size=batch_size, **loader_kwargs(num_workers, device))
    for b in progress.bar(loader, desc="chấm fake gốc", unit="batch", leave=False):
        enc = encode(spec, heads, b["img"].to(device))
        (z, maps), (_, mc) = (heads[n](tokens(spec, heads, n, enc, slice(None))) for n in ("main", "control"))
        z, u, uc, sp = z.cpu().numpy(), _union(maps), _union(mc), enc["logit"].float().cpu().numpy()
        out += [{**{f"z_{r}": float(z[i, j]) for j, r in enumerate(REGIONS)}, "spec": float(sp[i]), "patch_auc": _patch_auc(mask, u[i]),
                 "patch_auc_ctrl": _patch_auc(mask, uc[i]),
                 "patch_auc_prior": _patch_auc(mask, prior[int(b["m"][i])]) if np.isfinite(prior).all() else float("nan")}
                for i, mask in enumerate(b["mask"].numpy())]
    return pd.concat([df[[*KEY, *VIS]].reset_index(drop=True), pd.DataFrame(out)], axis=1)


# ---------------------------------------------------------------- chỉ số
def _auc(y, s) -> float:
    return stats.auc(y, s) if 0 < y.sum() < len(y) else float("nan")


def _nanmean(a) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


def cells(y: np.ndarray, method: np.ndarray, min_cell: int = MIN_CELL) -> dict[str, list[int]]:
    """Ô (method, vùng) đủ mẫu ở cả hai lớp."""
    out = {}
    for m in METHODS:
        v = y[method == m]
        ok = [j for j in range(y.shape[1]) if min((v[:, j] == 1).sum(), (v[:, j] == 0).sum()) >= min_cell]
        if ok:
            out[m] = ok
    return out


def within_auc(y, s, method, use: dict) -> tuple[float, dict]:
    """(trung bình theo method của trung bình các ô, {method: {vùng: AUC}}). y = -1 bị bỏ."""
    tab = {}
    for m, js in use.items():
        q = method == m
        tab[m] = {REGIONS[j]: _auc(y[q & (y[:, j] >= 0), j], s[q & (y[:, j] >= 0), j]) for j in js}
    return _nanmean([_nanmean(list(v.values())) for v in tab.values()]), tab


def pooled_auc(y, s) -> list[float]:
    return [_auc(y[y[:, j] >= 0, j], s[y[:, j] >= 0, j]) for j in range(y.shape[1])]


def _clusters(tid) -> list[np.ndarray]:
    _, inv = np.unique(np.asarray(tid), return_inverse=True)
    return [np.flatnonzero(inv == k) for k in range(inv.max() + 1)]


def boot_ci(fn, tid, n: int, seed: int = 0) -> list[float]:
    """CI 95% percentile, bootstrap theo tid; fn(chỉ số dòng) -> số."""
    mem, rng = _clusters(tid), np.random.default_rng(seed)
    v = [fn(np.concatenate([mem[k] for k in rng.integers(0, len(mem), len(mem))])) for _ in range(n)]
    v = [x for x in v if np.isfinite(x)]
    return [float(q) for q in np.quantile(v, [0.025, 0.975])] if v else [float("nan")] * 2


def fit_thresholds(y, s) -> np.ndarray:
    """Ngưỡng từng vùng tối đa bACC trên vùng rõ nhãn."""
    out = []
    for j in range(y.shape[1]):
        v, x = y[y[:, j] >= 0, j], s[y[:, j] >= 0, j]
        g = np.unique(np.quantile(x, np.linspace(0.02, 0.98, 97))) if len(x) else np.zeros(1)
        if not 0 < v.sum() < len(v):
            out.append(0.0)
            continue
        out.append(float(max(g, key=lambda t: (x[v == 1] >= t).mean() + (x[v == 0] < t).mean())))
    return np.array(out)


def calibrate(y, z, yf, zf, spec_real) -> tuple[np.ndarray, float]:
    """(ngưỡng từng vùng, ngưỡng specialist).

    - Vùng: tối đa bACC trung bình của rep (y, z) và fake gốc (yf, zf); fake chỉ tham gia khi có >= MIN_CELL ảnh mỗi lớp.
    - Specialist: thấp nhất sao cho không quá REAL_BUDGET ảnh real có logit >= ngưỡng."""
    thr = fit_thresholds(y, z)
    for j in range(y.shape[1]):
        v = yf[:, j] if len(yf) else np.zeros(0)
        if min((v == 1).sum(), (v == 0).sum()) < MIN_CELL or not 0 < (y[y[:, j] >= 0, j]).mean() < 1:
            continue
        sets = [(z[y[:, j] == c, j], zf[v == c, j]) for c in (1, 0)]
        g = np.unique(np.quantile(np.concatenate([a for s in sets for a in s]), np.linspace(0.02, 0.98, 97)))
        thr[j] = max(g, key=lambda t: sum((a >= t).mean() for a in sets[0]) + sum((a < t).mean() for a in sets[1]))
    s = np.sort(np.asarray(spec_real, float))[::-1]
    return thr, float(np.nextafter(s[int(REAL_BUDGET * len(s))], np.inf)) if len(s) else float("-inf")


def name_regions(z, thr, on) -> np.ndarray:
    """0/1 [N, R]: vùng được nêu. on [N]: specialist báo fake. Báo fake thì luôn nêu ít nhất một vùng."""
    p = z >= thr
    p[np.arange(len(z)), (z - thr).argmax(1)] |= ~p.any(1)
    return (p & np.asarray(on, bool)[:, None]).astype(int)


def crossfit(rep: tuple, fake: tuple, real: tuple, folds: int = 5, seed: int = 0) -> tuple:
    """Như `apply_thresholds`, ngưỡng của mỗi fold fit trên các tid khác. rep/fake = (y, z, logit specialist, tid), real = (logit specialist, tid)."""
    u = np.unique(np.concatenate([rep[3], fake[3], real[1]]))
    fold = dict(zip(u, np.random.default_rng(seed).permutation(len(u)) % folds))
    a, b, c = (np.array([fold[t] for t in v], int) for v in (rep[3], fake[3], real[1]))
    out = [np.zeros(rep[1].shape, int), np.zeros(rep[1].shape, int), np.zeros(fake[1].shape, int),
           np.zeros(len(fake[1]), bool), np.zeros(len(real[0]), bool)]
    for k in range(folds):
        t = calibrate(rep[0][a != k], rep[1][a != k], fake[0][b != k], fake[1][b != k], real[0][c != k])
        got = apply_thresholds(*t, rep[1][a == k], rep[2][a == k], fake[1][b == k], fake[2][b == k], real[0][c == k])
        for o, g, f in zip(out, got, (a, a, b, b, c)):
            o[f == k] = g
    return tuple(out)


def apply_thresholds(thr, t_spec, z, s, zf, sf, s_real) -> tuple:
    """(rep: vùng vượt ngưỡng, không xét specialist; rep: vùng được nêu; fake gốc: vùng được nêu; fake gốc bị báo; real bị báo)."""
    return (z >= thr).astype(int), name_regions(z, thr, s >= t_spec), name_regions(zf, thr, sf >= t_spec), sf >= t_spec, s_real >= t_spec


def sample_f1(y, p) -> np.ndarray:
    """F1 từng ảnh, bỏ vùng -1; NaN nếu ảnh không có vùng dương."""
    pos, q = y == 1, (p == 1) & (y >= 0)
    n = q.sum(1) + pos.sum(1)
    return np.where(pos.any(1), 2 * (q & pos).sum(1) / np.maximum(1, n), np.nan)


def conditional_auc(y, s, min_cell: int = MIN_CELL) -> dict[str, float]:
    """AUC của vùng a khi nhãn vùng b cố định ở 0 hoặc 1. Điểm các vùng sụp thành một thì các số này về gần 0.5 hoặc thấp hơn."""
    out = {}
    for a in range(y.shape[1]):
        for b in range(y.shape[1]):
            for v in (0, 1):
                q = (y[:, a] >= 0) & (y[:, b] == v)
                if a != b and min((y[q, a] == 1).sum(), (y[q, a] == 0).sum()) >= min_cell:
                    out[f"{REGIONS[a]}|{REGIONS[b]}={v}"] = _auc(y[q, a], s[q, a])
    return out


def bacc_f1(y, p) -> dict:
    """bACC trung bình 4 vùng; F1 theo ảnh và mốc luôn đoán 4 vùng (bỏ vùng -1, bỏ ảnh không có vùng dương)."""
    ba = [((p[y[:, j] == 1, j] == 1).mean() + (p[y[:, j] == 0, j] == 0).mean()) / 2
          if (y[:, j] == 1).any() and (y[:, j] == 0).any() else np.nan for j in range(y.shape[1])]
    full = (y >= 0).all(1)
    return {"part_bacc": _nanmean(ba), "f1": _nanmean(sample_f1(y, p)), "f1_all4": _nanmean(sample_f1(y, np.ones_like(y))),
            "exact": float((p[full] == y[full]).all(1).mean()) if full.any() else float("nan")}


def gate(m: dict) -> dict[str, bool]:
    """Cổng Pha 2 bản 3 trên FF++ val. NaN -> không đạt."""
    lo = lambda meth, k: m["fake_by_method"].get(meth, {}).get(k, [float("nan")])[0] > 0  # noqa: E731
    return {f"Part-AUC trong method >= {GATE['part_auc']}": m["part_auc"] >= GATE["part_auc"],
            f"Part-bACC >= {GATE['part_bacc']}": m["part_bacc"] >= GATE["part_bacc"],
            f"AUC từng vùng khi cố định vùng khác >= {GATE['cond_auc']} (nhỏ nhất)": m["cond_auc_min"] >= GATE["cond_auc"],
            f"Đối chứng real <= {GATE['control_max']}": m["control_part_auc"] <= GATE["control_max"],
            f"Ảnh real bị nêu vùng (specialist báo nhầm) < {GATE['real_flagged']}": m["real_flagged"] < GATE["real_flagged"],
            **{f"Patch-AUC fake gốc {x} vượt đối chứng vị trí và mask trung bình của method (cận dưới CI > 0)":
               lo(x, "diff_ctrl_ci") and lo(x, "diff_prior_ci") for x in PARTIAL_METHODS},
            "F1 vùng trên fake gốc NT vượt luôn đoán mouth, cùng điều kiện specialist (cận dưới CI > 0)": lo("NT", "f1_vs_mouth_ci")}


def evaluate(rep: pd.DataFrame, fake: pd.DataFrame, thresholds: tuple | None = None, n_boot: int = 500,
             min_cell: int = MIN_CELL) -> dict:
    """thresholds None: val, dùng ngưỡng cross-fit cho bACC/F1. Có giá trị (ngưỡng vùng, ngưỡng specialist): chấm với ngưỡng đã chốt."""
    g = lambda d, p: d[[f"{p}_{r}" for r in REGIONS]].to_numpy(float)  # noqa: E731
    y, z, ctrl, real = rep[LAB].to_numpy(int), g(rep, "z"), g(rep, "ctrl"), g(rep, "real")
    meth, tid = rep.method.to_numpy(), rep.tid.to_numpy()
    use = cells(y, meth, min_cell)
    auc, tab = within_auc(y, z, meth, use)
    old = np.array([[r in parse_gt_regions(v) for r in REGIONS] for v in rep.regions], int)
    vis = rep[VIS].to_numpy(int)
    rho = np.array([[spearmanr(z[:, i], z[:, j])[0] for j in range(4)] for i in range(4)])
    one = ~rep.duplicated(["tid", "frame_idx"]).to_numpy()  # nhiều rep chung một ảnh real
    vf, zf, mf, tf = fake[VIS].to_numpy(int), g(fake, "z"), fake.method.to_numpy(), fake.tid.to_numpy()
    sr, sf, s0 = rep.spec.to_numpy(float), fake.spec.to_numpy(float), rep.spec_real.to_numpy(float)[one]
    if thresholds is None:
        thr, t_spec = calibrate(y, z, vf, zf, s0)
        raw, pred, pf, on, on0 = crossfit((y, z, sr, tid), (vf, zf, sf, tf), (s0, tid[one]))
    else:
        thr, t_spec = np.asarray(thresholds[0]), float(thresholds[1])
        raw, pred, pf, on, on0 = apply_thresholds(thr, t_spec, z, sr, zf, sf, s0)
    cond = conditional_auc(y, z, min_cell)
    out = {"n_rep": len(rep), "n_tid": int(rep.tid.nunique()), "part_auc": auc, "cells": tab,
           "part_auc_ci95": boot_ci(lambda i: within_auc(y[i], z[i], meth[i], use)[0], tid, n_boot),
           "control_part_auc": within_auc(y, ctrl, meth, use)[0],
           "pooled_auc": dict(zip(REGIONS, pooled_auc(y, z))), "pooled_auc_macro": _nanmean(pooled_auc(y, z)),
           "part_auc_old_labels": within_auc(old, z, meth, cells(old, meth, min_cell))[0],
           "part_auc_vis_labels": within_auc(vis, z, meth, cells(vis, meth, min_cell))[0],
           "part_auc_by_r": {f"{r:g}": _nanmean(pooled_auc(y[rep.r == r], z[rep.r == r])) for r in sorted(rep.r.unique())},
           "max_spearman": float(np.max(rho[np.triu_indices(4, 1)])), "cond_auc": cond,
           "cond_auc_min": min(cond.values()) if cond else float("nan"), **bacc_f1(y, pred),
           "part_bacc": bacc_f1(y, raw)["part_bacc"], "f1_no_spec": bacc_f1(y, raw)["f1"],
           "thresholds": dict(zip(REGIONS, thr.tolist())),
           "spec_threshold": t_spec, "real_flagged": float(on0.mean()), "real_head_flagged": float((real[one] >= thr).any(1).mean()),
           "patch_rep": _nanmean(rep.patch_auc), "patch_rep_ctrl": _nanmean(rep.patch_auc_ctrl)}
    ci = lambda v, t: boot_ci(lambda i: _nanmean(v[i]), t, n_boot)  # noqa: E731
    by, mouth = {}, np.array([int(r == "mouth") for r in REGIONS]) * on[:, None]  # mốc cũng chỉ nêu khi specialist báo fake
    for x in METHODS:
        q = mf == x
        if not q.any():
            continue
        pa, pc, pp = (fake[c].to_numpy(float)[q] for c in ("patch_auc", "patch_auc_ctrl", "patch_auc_prior"))
        f1, f1m = sample_f1(vf[q], pf[q]), sample_f1(vf[q], mouth[q])
        s = bacc_f1(vf[q], pf[q])
        by[x] = {"n": int(q.sum()), "patch": _nanmean(pa), "patch_ctrl": _nanmean(pc), "patch_prior": _nanmean(pp),
                 "diff_ctrl_ci": ci(pa - pc, tf[q]), "diff_prior_ci": ci(pa - pp, tf[q]),
                 "f1": s["f1"], "f1_all4": s["f1_all4"], "f1_mouth": _nanmean(f1m), "recall": float(on[q].mean()),
                 "f1_flagged": _nanmean(f1[on[q]]), "f1_mouth_flagged": _nanmean(f1m[on[q]]), "f1_vs_mouth_ci": ci(f1 - f1m, tf[q]),
                 "exact": s["exact"], "named": dict(zip(REGIONS, pf[q].mean(0).tolist())),
                 "changed": {r: _nanmean((vf[q][:, j] == 1)[vf[q][:, j] >= 0]) for j, r in enumerate(REGIONS)}}
    out |= {"n_fake": len(fake), "patch_fake": _nanmean(fake.patch_auc), "patch_fake_ctrl": _nanmean(fake.patch_auc_ctrl),
            "fake_by_method": by, "fake_region_auc": within_auc(vf, zf, mf, cells(vf, mf, min_cell))[1]}
    return out


def _markdown(split: str, m: dict, meta: dict) -> str:
    f = lambda v: "-" if v is None or not np.isfinite(v) else f"{v:.4f}"  # noqa: E731
    L = [f"# Đầu vùng `{meta['name']}`, FF++ {split}", "", f"**{meta['verdict']}**", ""]
    if meta.get("gates"):
        L += [f"- [{'x' if v else ' '}] {k}" for k, v in meta["gates"].items()] + [""]
    if not meta["same_data"]:
        L += ["> manifest_raw khác lúc train specialist: dừng lại kiểm dữ liệu.", ""]
    L += [f"{m['n_rep']} rep / {m['n_tid']} tid, {m['n_fake']} fake gốc. Nhãn E0, bỏ vùng -1. CI bootstrap theo tid. Exploratory.", "",
          "| Chỉ số | Đầu vùng | Đối chứng / mốc |", "|---|---:|---:|",
          f"| Part-AUC trong method (số chính) | {f(m['part_auc'])} [{f(m['part_auc_ci95'][0])}, {f(m['part_auc_ci95'][1])}] | {f(m['control_part_auc'])} |",
          f"| Part-AUC gộp mọi method | {f(m['pooled_auc_macro'])} | - |",
          f"| Part-AUC trong method, nhãn cũ `regions` | {f(m['part_auc_old_labels'])} | - |",
          f"| Part-AUC trong method, nhãn thấy được `vis` | {f(m['part_auc_vis_labels'])} | - |",
          f"| Part-bACC | {f(m['part_bacc'])} | 0.5000 |",
          f"| F1 theo ảnh (qua specialist) | {f(m['f1'])} | {f(m['f1_all4'])} (đoán 4 vùng) |",
          f"| F1 theo ảnh, bỏ qua specialist, chỉ vùng vượt ngưỡng | {f(m['f1_no_spec'])} | {f(m['f1_all4'])} (đoán 4 vùng) |",
          f"| Đúng cả tập vùng (ảnh rõ 4 vùng) | {f(m['exact'])} | - |",
          f"| AUC từng vùng khi cố định vùng khác, nhỏ nhất | {f(m['cond_auc_min'])} | - |",
          f"| Spearman lớn nhất giữa hai vùng (không còn là cổng) | {f(m['max_spearman'])} | - |",
          f"| Ảnh real bị nêu vùng (specialist báo nhầm) | {f(m['real_flagged'])} | - |",
          f"| Ảnh real có vùng vượt ngưỡng nếu bỏ qua specialist | {f(m['real_head_flagged'])} | - |",
          f"| Patch-AUC trên rep | {f(m['patch_rep'])} | {f(m['patch_rep_ctrl'])} |",
          f"| Patch-AUC trên fake gốc | {f(m['patch_fake'])} | {f(m['patch_fake_ctrl'])} |",
          "", f"Part-AUC theo method × vùng (ô dưới {MIN_CELL} ảnh mỗi lớp để trống):", "",
          "| method | " + " | ".join(REGIONS) + " |", "|---|" + "---:|" * len(REGIONS)]
    L += [f"| {k} | " + " | ".join(f(v.get(r)) for r in REGIONS) + " |" for k, v in m["cells"].items()]
    L += ["", "Part-AUC theo độ đậm r: " + ", ".join(f"r={k}: {f(v)}" for k, v in m["part_auc_by_r"].items()), "",
          "## Fake gốc (nhãn ΔE)", "", "Định vị (patch-AUC); hiệu là đầu vùng trừ mốc, CI 95%:", "",
          "| method | n | đầu vùng | đối chứng vị trí | mask trung bình method | hiệu với đối chứng | hiệu với mask trung bình |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    c = lambda v: f"[{f(v[0])}, {f(v[1])}]"  # noqa: E731
    L += [f"| {k} | {v['n']} | {f(v['patch'])} | {f(v['patch_ctrl'])} | {f(v['patch_prior'])} | {c(v['diff_ctrl_ci'])} | "
          f"{c(v['diff_prior_ci'])} |" for k, v in m["fake_by_method"].items()]
    L += ["", "Nêu vùng, chỉ khi specialist báo fake (mốc mouth chịu cùng điều kiện; mốc 4 vùng thì không):", "",
          "| method | specialist bắt được | F1 | luôn mouth | hiệu với mouth | F1 trên ảnh bắt được | luôn mouth trên ảnh đó | luôn 4 vùng | đúng cả tập |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    L += [f"| {k} | {f(v['recall'])} | {f(v['f1'])} | {f(v['f1_mouth'])} | {c(v['f1_vs_mouth_ci'])} | {f(v['f1_flagged'])} | "
          f"{f(v['f1_mouth_flagged'])} | {f(v['f1_all4'])} | {f(v['exact'])} |"
          for k, v in m["fake_by_method"].items()]
    L += ["", "Tỉ lệ ảnh được nêu / thật sự đổi, và AUC vùng (ô đủ mẫu):", "", "| method | " + " | ".join(REGIONS) + " |",
          "|---|" + "---:|" * len(REGIONS)]
    L += [f"| {k} | " + " | ".join(f"{v['named'][r]:.2f} / {v['changed'][r]:.2f} (AUC {f(m['fake_region_auc'].get(k, {}).get(r))})"
                                   for r in REGIONS) + " |" for k, v in m["fake_by_method"].items()]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- lưu, nạp, chạy
def save_heads(path: Path, heads, prior: torch.Tensor, thresholds, spec_threshold: float, tap_layers, specialist: dict,
               config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state": {k: v.cpu() for k, v in heads.state_dict().items()}, "head_cfg": heads["main"].cfg,
                "loc_cfg": heads["loc_main"].cfg if "loc_main" in heads else None, "spec_threshold": float(spec_threshold),
                "method_prior": prior.cpu(), "thresholds": [float(t) for t in thresholds], "regions": list(REGIONS), "tap_layers": list(tap_layers),
                "specialist": specialist, "config": config}, tmp)
    tmp.replace(path)


def load_heads(path, device="cpu") -> tuple[nn.ModuleDict, dict]:
    """(ModuleDict như `build_heads` ở eval(), metadata gồm thresholds, spec_threshold, method_prior, tap_layers, specialist)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["regions"] != list(REGIONS):
        raise ValueError(f"thứ tự vùng của checkpoint khác code: {ck['regions']}")
    heads = build_heads(ck["head_cfg"], ck.setdefault("loc_cfg", None))  # hai lần train đầu không có lora_loc
    heads.load_state_dict(ck.pop("state"))
    ck.setdefault("method_prior", torch.full((len(METHODS), ck["head_cfg"]["grid"] ** 2), float("nan")))  # bản train đầu
    ck.setdefault("spec_threshold", float("nan"))
    return heads.to(device).eval().requires_grad_(False), ck


def _write(out: Path, split: str, rep, fake, m: dict, meta: dict) -> dict:
    res = {**meta, "split": split, "metrics": m}
    io_utils.write_parquet_atomic(rep, out / f"scores_rep_{split}.parquet")
    io_utils.write_parquet_atomic(fake, out / f"scores_fake_{split}.parquet")
    io_utils.atomic_write_bytes(out / f"result_{split}.md", _markdown(split, m, meta).encode("utf-8"))
    io_utils.write_json_atomic(res, out / f"result_{split}.json")
    return res


def run_train(spec: FrozenSpecialist, data_root, out_dir, *, epochs: int = 6, per_epoch: int = 24000, batch_size: int = 32,
              fake_per_batch: int = 16, lr: float = 5e-4, weight_decay: float = 1e-2, seed: int = 0, loc_layers: int = LOC_LAYERS,
              loc_rank: int = LOC_RANK, loc_lr: float = LOC_LR, device="cpu", num_workers: int = 0,
              specialist_raw_sha: str | None = None, max_train: int | None = None, max_val: int | None = None,
              n_boot: int = 500, force: bool = False) -> dict:
    out = Path(out_dir)
    if (out / "head.pt").exists() and not force:
        raise FileExistsError(f"{out} đã có head.pt: đổi --out hoặc thêm --force")
    if not spec.tap_layers:
        raise ValueError("specialist phải có tap_layers")
    tr, va, fk = load_rep(data_root, "train"), load_rep(data_root, "val"), load_fake(data_root, "val")
    ft = load_fake(data_root, "train") if fake_per_batch > 0 else None
    if (set(tr.tid) | (set(ft.tid) if ft is not None else set())) & (set(va.tid) | set(fk.tid)):
        raise LeakageError("tid trùng giữa train và val")
    cut = lambda d, n: d if n is None or n >= len(d) else d.sample(n=n, random_state=seed).reset_index(drop=True)  # noqa: E731
    tr, va, fk = cut(tr, max_train), cut(va, max_val), cut(fk, max_val)
    hashes = ffpp.data_hashes(data_root)
    config = dict(epochs=epochs, per_epoch=per_epoch, batch_size=batch_size, fake_per_batch=fake_per_batch, lr=lr,
                  weight_decay=weight_decay, seed=seed, n_fake_train=0 if ft is None else len(ft), fake_weight=FAKE_WEIGHT,
                  loc_layers=loc_layers, loc_rank=loc_rank, loc_lr=loc_lr,
                  real_budget=REAL_BUDGET, max_train=max_train, max_val=max_val, tap_layers=list(spec.tap_layers), data_root=str(data_root),
                  map_weight=MAP_WEIGHT, real_weight=REAL_WEIGHT, max_cell_weight=MAX_CELL_WEIGHT, min_cell=MIN_CELL)
    kw = dict(batch_size=batch_size, device=device, num_workers=num_workers)
    heads, log, prior = fit(spec, tr, ft, epochs=epochs, per_epoch=per_epoch, fake_per_batch=fake_per_batch, lr=lr,
                            weight_decay=weight_decay, seed=seed, loc_layers=loc_layers, loc_rank=loc_rank, loc_lr=loc_lr, **kw)
    # lưu trước khi chấm: lỗi lúc chấm không làm mất kết quả train (ngưỡng ghi lại sau)
    save_heads(out / "head.pt", heads, prior, [float("nan")] * len(REGIONS), float("nan"), spec.tap_layers, spec.provenance, config)
    io_utils.atomic_write_bytes(out / "train_log.csv", pd.DataFrame(log).to_csv(index=False).encode("utf-8"))
    rep, fake = predict_rep(spec, heads, va, **kw), predict_fake(spec, heads, fk, prior, **kw)
    m = evaluate(rep, fake, n_boot=n_boot)
    save_heads(out / "head.pt", heads, prior, list(m["thresholds"].values()), m["spec_threshold"], spec.tap_layers, spec.provenance, config)
    gates = {k: bool(v) for k, v in gate(m).items()}
    small = len(tr) < MIN_TRAIN or len(va) < MIN_VAL
    verdict = ("too_small: chạy thử, không kết luận" if small else "PASS: qua cổng Pha 2" if all(gates.values())
               else "FAIL: chưa qua cổng Pha 2")
    return _write(out, "val", rep, fake, m, {
        "name": out.name, "verdict": verdict, "gates": gates, "gate_thresholds": GATE, "n_train": len(tr), "config": config,
        "same_data": hashes["manifest_sha256"]["raw"] == specialist_raw_sha, "data_hashes": hashes,
        "specialist": spec.provenance, "train_log": log})


def run_eval(spec: FrozenSpecialist, heads, ck: dict, data_root, out_dir, split: str, *, batch_size: int = 32, device="cpu",
             num_workers: int = 0, specialist_raw_sha: str | None = None, n_boot: int = 500) -> dict:
    """Chấm `split` với đầu và ngưỡng đã lưu; không fit gì thêm."""
    if tuple(ck["tap_layers"]) != tuple(spec.tap_layers):
        raise ValueError(f"tap_layers của specialist {spec.tap_layers} khác lúc train {ck['tap_layers']}")
    if not np.isfinite([*ck["thresholds"], ck["spec_threshold"]]).all():
        raise ValueError("head.pt chưa đủ ngưỡng vùng và ngưỡng specialist: train chưa chấm xong trên val, hoặc là bản trước lora_loc")
    kw = dict(batch_size=batch_size, device=device, num_workers=num_workers)
    rep = predict_rep(spec, heads, load_rep(data_root, split), **kw)
    fake = predict_fake(spec, heads, load_fake(data_root, split), ck["method_prior"], **kw)
    m = evaluate(rep, fake, thresholds=(np.array(ck["thresholds"]), ck["spec_threshold"]), n_boot=n_boot)
    hashes = ffpp.data_hashes(data_root)
    return _write(Path(out_dir), split, rep, fake, m, {
        "name": Path(out_dir).name, "verdict": "Chỉ báo cáo: ngưỡng lấy từ FF++ val, không dùng số này để chọn gì.",
        "same_data": hashes["manifest_sha256"]["raw"] == specialist_raw_sha, "data_hashes": hashes,
        "specialist": spec.provenance, "config": ck["config"]})


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m mllm.region_head", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t, e = sub.add_parser("train"), sub.add_parser("eval")
    t.add_argument("--run", required=True, help="thư mục run specialist (best.pt + run_info.json)")
    t.add_argument("--out", default=None, help="mặc định: checkpoints/region_head/<tên run>_fake<K>_loc<L>")
    t.add_argument("--layers", default="12,18,24")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--per-epoch", type=int, default=24000, help="số rep mỗi epoch (mỗi rep đi kèm một ảnh real)")
    t.add_argument("--fake-per-batch", type=int, default=16, help="số fake gốc FF++ train mỗi batch; 0 = chỉ rep và real")
    t.add_argument("--loc-layers", type=int, default=LOC_LAYERS, help="số tầng cuối có lora_loc; 0 = token đóng băng như hai lần đầu")
    t.add_argument("--loc-rank", type=int, default=LOC_RANK)
    t.add_argument("--loc-lr", type=float, default=LOC_LR)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--weight-decay", type=float, default=1e-2)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--max-train", type=int, default=None, help="chạy thử")
    t.add_argument("--max-val", type=int, default=None, help="chạy thử")
    t.add_argument("--force", action="store_true", help="ghi đè head.pt trong --out")
    e.add_argument("--head", required=True, help="thư mục có head.pt")
    e.add_argument("--split", choices=("val", "test"), default="test")
    e.add_argument("--run", default=None, help="mặc định: run specialist ghi trong head.pt")
    for s in (t, e):
        s.add_argument("--data-root", default=None, help="mặc định: data_root trong run_info.json")
        s.add_argument("--batch-size", type=int, default=32)
        s.add_argument("--num-workers", type=int, default=4)
        s.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    if a.cmd == "eval":
        out = Path(a.head)
        heads, ck = load_heads(out / "head.pt", a.device)
        run, layers = Path(a.run or ck["specialist"]["specialist_run"]), tuple(ck["tap_layers"])
    else:
        run, layers = Path(a.run), tuple(int(v) for v in a.layers.split(","))
        out = Path(a.out) if a.out else Path("checkpoints/region_head") / (
            f"{run.resolve().name}_fake{a.fake_per_batch}" + (f"_loc{a.loc_layers}" if a.loc_layers else ""))
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    root = a.data_root or info["config"]["data_root"]
    spec = FrozenSpecialist(run, tap_layers=layers, data_root=root, device=a.device)
    kw = dict(batch_size=a.batch_size, device=a.device, num_workers=a.num_workers,
              specialist_raw_sha=info.get("data_hashes", {}).get("manifest_sha256", {}).get("raw"))
    if a.cmd == "eval":
        if spec.provenance["specialist_config_hash"] != ck["specialist"].get("specialist_config_hash"):
            raise ValueError("specialist khác lúc train đầu vùng")
        run_eval(spec, heads, ck, root, out, a.split, **kw)
    else:
        run_train(spec, root, out, epochs=a.epochs, per_epoch=a.per_epoch, fake_per_batch=a.fake_per_batch, lr=a.lr,
                  weight_decay=a.weight_decay, seed=a.seed, loc_layers=a.loc_layers, loc_rank=a.loc_rank, loc_lr=a.loc_lr, max_train=a.max_train, max_val=a.max_val, force=a.force, **kw)
    print((out / f"result_{a.split if a.cmd == 'eval' else 'val'}.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
