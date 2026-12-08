"""Transform ảnh train/eval: resize về 224x224, JPEG (xác suất p_jpeg), lật ngang, BGR->RGB, thang [0, 1].
Chuẩn hóa mean/std theo backbone nằm trong model (`ffd.backbone.Normalize`, khóa `image_mean`/`image_std`).

Preprocessing lưu crop ở độ phân giải gốc (JPEG q95, không vuông). `to_size` kéo thẳng về 224x224, không giữ tỉ lệ.
INTER_AREA khi thu nhỏ cả hai chiều, INTER_CUBIC trong mọi trường hợp còn lại
(`thiet_ke_preprocessing_v2_2026-11-26.md` mục 7). Ảnh đã 224x224 đi qua nguyên vẹn.
JPEG lúc train áp **sau** resize.
JPEG gọi qua `ffd.io_utils.jpeg` (tra tên lúc gọi, để test đếm được tại một điểm).
Trạng thái: chưa chạy thử trên dữ liệu thật.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .. import io_utils as _io

SIZE = 224


def to_size(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Kéo ảnh (H, W[, C]) về size x size. Đã đúng kích thước -> trả nguyên ảnh."""
    h, w = img.shape[:2]
    if (h, w) == (size, size):
        return img
    interp = cv2.INTER_AREA if h >= size and w >= size else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interp)


def _to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    if img_bgr.shape != (SIZE, SIZE, 3):
        raise ValueError(f"Ảnh phải {SIZE}x{SIZE}x3 sau to_size, nhận {img_bgr.shape}")
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)


def strong_aug(img_bgr: np.ndarray, rng: np.random.Generator, p: float = 0.5) -> np.ndarray:
    """StrongAug (Arm 1, 06/12/2026): ba bước độc lập, mỗi bước xác suất p, theo thứ tự blur-hoặc-nhiễu ->
    down-up scale -> JPEG (nén sau cùng như ảnh thật). Blur Gauss k∈{3,5}, σ∈[0.1,1.5] hoặc nhiễu Gauss nhẹ
    (σ∈[1,5] mức xám), 50/50; down-up: thu về s∈[0.5,1] rồi phóng lại; JPEG QF∈[50,95]. Ảnh vào/ra uint8 BGR cùng
    kích thước. Mọi tham số lấy từ rng nên cùng rng -> cùng ảnh."""
    img = img_bgr
    h, w = img.shape[:2]
    if rng.random() < p:
        if rng.random() < 0.5:
            k, sigma = int(rng.choice([3, 5])), float(rng.uniform(0.1, 1.5))
            img = cv2.GaussianBlur(img, (k, k), sigma)
        else:
            noise = rng.normal(0.0, float(rng.uniform(1.0, 5.0)), img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < p:
        s = float(rng.uniform(0.5, 1.0))
        small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < p:
        img = _io.jpeg(img, int(rng.integers(50, 96)))
    return img


def train_transform(img_bgr: np.ndarray, rng: np.random.Generator, p_jpeg: float,
                    q: int, strong: bool = False) -> tuple[torch.Tensor, bool, bool]:
    """Resize về 224, JPEG chất lượng q với xác suất p_jpeg, rồi lật ngang p=0.5.
    Trả (Tensor 3x224x224, đã JPEG?, đã lật?).
    Luôn bốc rng.random() cho JPEG để chuỗi ngẫu nhiên không phụ thuộc p_jpeg.
    `strong=True` (Arm 1+): bỏ bước JPEG p_jpeg/q (StrongAug đã có JPEG, tránh nén hai lần; cờ JPEG trả False)
    và áp `strong_aug` sau to_size, trước lật; rng chỉ bị dùng thêm khi strong=True nên ảnh cũ giữ nguyên."""
    img_bgr = to_size(img_bgr)
    if strong:
        did = False
        img_bgr = strong_aug(img_bgr, rng)
    else:
        did = bool(rng.random() < p_jpeg)
        if did:
            img_bgr = _io.jpeg(img_bgr, q)
    flipped = bool(rng.random() < 0.5)
    if flipped:
        img_bgr = img_bgr[:, ::-1]
    return _to_tensor(img_bgr), did, flipped


def eval_transform(img_bgr: np.ndarray) -> torch.Tensor:
    return _to_tensor(to_size(img_bgr))
