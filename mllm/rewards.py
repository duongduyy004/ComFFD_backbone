"""Hệ thống thưởng phân cấp & chống ảo giác cho Stage 2 GRPO (`detector/mllm`).

Các thành phần thưởng:
1. `r_fmt` (Format & Logic Gate): khớp đúng 3 thẻ `<think>...</think><regions>[...]</regions><answer>Yes|No</answer>`,
   tên vùng hợp lệ thuộc `VALID_REGIONS = ("eyes", "nose", "mouth", "skin")`, và nhất quán một chiều:
   `No` => `regions=[]`. `Yes` được phép kèm `regions=[]` (FF++ fake gốc không có GT vùng, ép nêu vùng sẽ dạy
   mô hình đoán bừa); việc khoanh vùng được khuyến khích qua `r_part` trên `rep_filt` (Yes + [] -> IoU = 0).
2. `r_acc` (Continuous Outcome Reward): `1 - |y - p_g|` với `p_g = sigmoid(z_Yes - z_No)` tại vị trí `<answer>`
   (rơi về `0/1` nếu không có `p_g`).
3. `r_part` (Asymmetric Anti-Hallucination Region Reward — chỉ trên `rep_filt` và `I_real`):
   - Hợp nhất tập vùng từ thẻ `<regions>` VÀ các mệnh đề tố cáo dấu vết giả trong `<think>` (chống reward hacking).
   - Phạt bất đối xứng `halluc_alpha > 1` khi bịa dấu vết trên vùng thật chưa đụng chạm `¬R` hoặc trên ảnh `I_real`.
4. `r_cf` (Counterfactual Pair Consistency Reward): thưởng thêm khi cặp đồng khung hình `(I_real, I_rep(R))` đảo nhãn
   đúng (`No -> Yes`), nêu đúng vùng thuộc `R`, và không bịa vùng thuộc `¬R`.
5. Gộp phân cấp: `r = r_fmt * (1 + beta * (w_acc*r_acc + w_part*r_part + w_cf*r_cf))` (học từ `2605.31192`: khi còn mẫu
   sai format trong nhóm G, gradient ưu tiên tuyệt đối sửa format; khi cả G mẫu đúng format, hằng số 1 và `beta` tự
   triệt tiêu sau phép chuẩn hóa nhóm GRPO).

Trạng thái: chưa chạy thử trên GPU/dữ liệu thật (chỉ có unit test với mô hình tí hon trên CPU).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import torch

VALID_REGIONS: tuple[str, ...] = ("eyes", "nose", "mouth", "skin")
_VALID_SET = frozenset(VALID_REGIONS)

_STRUCT_RE = re.compile(
    r"^\s*<think>(.*?)</think>\s*<regions>\s*\[(.*?)\]\s*</regions>\s*<answer>\s*(Yes|No)\s*</answer>\s*$",
    re.DOTALL | re.IGNORECASE,
)

_REGION_PATTERNS: dict[str, re.Pattern] = {
    "eyes": re.compile(r"\b(eyes?|eyebrows?|eyelids?|gaze|pupils?|irises?|lashes?|eyelashes?|ocular)\b", re.I),
    "nose": re.compile(r"\b(nose|nostrils?|nasal)\b", re.I),
    "mouth": re.compile(r"\b(mouth|lips?|teeth|tooth|jaw|chin|oral|smile)\b", re.I),
    "skin": re.compile(r"\b(skin|cheeks?|forehead|complexion|pores?|facial\s+surface)\b", re.I),
}

# Tách mệnh đề: dấu câu mạnh và liên từ tương phản (các mệnh đề này có thể mang cực khác nhau).
_CLAUSE_SPLIT_RE = re.compile(
    r"[.;:!?\n]|\b(?:while|whereas|but|however|although|though|yet|except|unlike)\b", re.I,
)
# Tách đoạn trong một mệnh đề theo dấu phẩy và "and the/its/..." ; đoạn "trung tính" (chỉ nêu tên vùng) thừa hưởng
# cực của đoạn kề ("the eyes and the mouth show blending" -> cả hai bị tố cáo).
_SEGMENT_SPLIT_RE = re.compile(r",|\band\s+(?=(?:the|its|his|her|their)\s)", re.I)

# Từ tố cáo dấu vết giả. Chỉ khớp nguyên từ/biến thể đã liệt kê để tránh khớp nhầm ("alternatively", "seamless",
# "forget", "editor"...).
_ANOM_WORD = (
    r"(?:artifacts?|artefacts?|blurr?(?:y|ed|ing|iness)?|blurs|over[- ]?smooth(?:ed|ing|ness)?|"
    r"mismatch(?:es|ed|ing)?|inconsisten(?:t|cy|cies)|unnatural(?:ly|ness)?|blend(?:ed|ing|s)?|seams?|seam-lines?|"
    r"distort(?:ed|ion|ions)?|warp(?:ed|ing)?|manipulat(?:ed|ion|ions)|fake|faked|forged|forger(?:y|ies)|"
    r"swap(?:ped|ping)?|ghost(?:ing|ly)?|asymmetr(?:y|ic|ical)|abnormal(?:ity|ities|ly)?|flicker(?:s|ing)?|"
    r"smudg(?:e|ed|es|ing)|discolou?r(?:ed|ation|ations)?|altered|alteration|edited|editing|tampered|tampering|"
    r"synthetic|synthesi[sz]ed|spliced|splicing|irregular(?:ity|ities)?|anomal(?:y|ies|ous)|halos?|haloing)"
)
_ANOMALY_RE = re.compile(rf"\b{_ANOM_WORD}\b", re.I)
_ASEQ = rf"{_ANOM_WORD}(?:\s+{_ANOM_WORD})*"

# Phủ định tiền tố: từ phủ định + tối đa 5 từ + chuỗi từ tố cáo (+ chuỗi nối bằng or/nor, hoặc "and" + từ tố cáo
# liền sau). Không nối "and" + mệnh đề mới để "no blur and the mouth shows blending" vẫn tố cáo mouth.
# Ví dụ: "no visible manipulation or blending artifacts", "no signs of manipulation", "not blurred",
# "free of artifacts", "without any seams", "lacks blending".
_NEG_PREFIX_RE = re.compile(
    rf"\b(?:no|not(?!\s+only)|never|nor|without|lacks?|lacking|free\s+(?:of|from)|"
    rf"absence\s+of|absent\s+of|devoid\s+of|neither)\b(?!\s+(?:any\s+)?(?:doubt|question)\b)"
    rf"(?:\s+[\w'-]+){{0,5}}?\s+{_ASEQ}\b"
    rf"(?:\s+(?:or|nor)\s+(?:[\w'-]+\s+){{0,2}}?{_ASEQ}\b|\s+and\s+{_ASEQ}\b)*",
    re.I,
)
# Phủ định hậu tố: "blending artifacts are absent", "no ... " đã xử lý ở trên; "seams are not visible".
_NEG_SUFFIX_RE = re.compile(
    rf"\b{_ASEQ}\b(?:\s+[\w'-]+){{0,5}}?\s+(?:absent|not\s+(?:present|visible|observed|detected|seen|found|evident))\b",
    re.I,
)
_CLEAN_RE = re.compile(
    r"\b(natural|consistent|authentic|clean|intact|unchanged|untouched|unaltered|unmodified|normal|genuine|"
    r"realistic|seamless|plausible|coherent)\b",
    re.I,
)


def _segment_polarity(seg: str) -> str:
    """'anom' nếu đoạn còn từ tố cáo sau khi bỏ cụm phủ định; 'clean' nếu có cụm phủ định/từ sạch; '' nếu trung tính."""
    stripped = _NEG_SUFFIX_RE.sub(" ", _NEG_PREFIX_RE.sub(" ", seg))
    if _ANOMALY_RE.search(stripped):
        return "anom"
    if _ANOMALY_RE.search(seg) or _CLEAN_RE.search(seg):
        return "clean"
    return ""


def _segment_regions(seg: str) -> set[str]:
    return {reg for reg, pat in _REGION_PATTERNS.items() if pat.search(seg)}


@dataclass(frozen=True)
class ParsedResponse:
    valid_format: bool
    logic_consistent: bool
    think: str
    tag_regions: frozenset[str]
    think_anomaly_regions: frozenset[str]
    pred_regions: frozenset[str]
    answer: str | None  # "Yes" | "No" | None

    @property
    def format_ok(self) -> bool:
        return self.valid_format and self.logic_consistent


def extract_think_anomaly_regions(think_text: str) -> frozenset[str]:
    """Trích các bộ phận khuôn mặt bị TỐ CÁO là có dấu vết giả trong `<think>`.

    Mỗi mệnh đề (tách theo dấu câu và liên từ tương phản) được chia tiếp theo dấu phẩy. Mỗi đoạn được gán cực
    `anom` / `clean` / trung tính (bỏ cụm phủ định như "no signs of manipulation", "not blurred", "free of
    artifacts" trước khi tìm từ tố cáo). Đoạn trung tính (vd chỉ liệt kê "nose") thừa hưởng cực của đoạn có cực gần
    nhất phía trước trong cùng mệnh đề, nếu không có thì của đoạn phía sau. Vùng thuộc đoạn `anom` bị tính là tố cáo.
    """
    found: set[str] = set()
    for clause in _CLAUSE_SPLIT_RE.split(think_text or ""):
        segs = [x.strip() for x in _SEGMENT_SPLIT_RE.split(clause or "")]
        segs = [x for x in segs if x]
        if not segs:
            continue
        pols = [_segment_polarity(x) for x in segs]
        resolved = list(pols)
        last = ""
        for i, pol in enumerate(pols):
            if pol:
                last = pol
            elif last:
                resolved[i] = last
        nxt = ""
        for i in range(len(pols) - 1, -1, -1):
            if pols[i]:
                nxt = pols[i]
            elif not resolved[i]:
                resolved[i] = nxt
        for seg, pol in zip(segs, resolved):
            if pol == "anom":
                found |= _segment_regions(seg)
    return frozenset(found)


def parse_response(text: str) -> ParsedResponse:
    m = _STRUCT_RE.match(text or "")
    if not m:
        return ParsedResponse(False, False, "", frozenset(), frozenset(), frozenset(), None)
    think = m.group(1).strip()
    reg_raw = m.group(2).strip()
    ans = "Yes" if m.group(3).strip().lower() == "yes" else "No"

    tag_regs: set[str] = set()
    if reg_raw:
        for tok in reg_raw.split(","):
            r = tok.strip().strip("'\"").lower()
            if not r:
                continue
            if r not in _VALID_SET:
                return ParsedResponse(False, False, think, frozenset(), frozenset(), frozenset(), ans)
            tag_regs.add(r)

    think_regs = extract_think_anomaly_regions(think)
    pred_regs = frozenset(tag_regs) | think_regs

    # Nhất quán logic (một chiều, có chủ đích): No => thẻ <regions> rỗng. Yes + [] hợp lệ (fake gốc không có GT vùng);
    # trên rep, Yes + [] tự bị thiệt qua r_part (IoU = 0). <think> phải không rỗng.
    if ans == "No":
        logic_ok = (len(tag_regs) == 0) and (len(think) > 0)
    else:
        logic_ok = len(think) > 0

    return ParsedResponse(
        valid_format=True,
        logic_consistent=logic_ok,
        think=think,
        tag_regions=frozenset(tag_regs),
        think_anomaly_regions=think_regs,
        pred_regions=pred_regs,
        answer=ans,
    )


def parse_gt_regions(val) -> frozenset[str]:
    """Chuyển cột `regions` trong `manifest_aug` (vd. `'eyes+mouth'`) sang `frozenset[str]`."""
    if val is None or (isinstance(val, float) and val != val):
        return frozenset()
    if isinstance(val, (set, frozenset, list, tuple)):
        return frozenset(str(x).strip().lower() for x in val if str(x).strip().lower() in _VALID_SET)
    s = str(val).strip()
    if not s:
        return frozenset()
    parts = re.split(r"[+,;\s]+", s)
    return frozenset(p.lower() for p in parts if p.lower() in _VALID_SET)


def region_metrics_single(pred_regions: frozenset[str], gt_regions: frozenset[str],
                          *, is_real: bool) -> dict[str, float]:
    """Tính `iou`, `f1`, `ur_hr` (tỉ lệ ảo giác trên vùng thật ¬R hoặc trên ảnh real) cho một mẫu."""
    if is_real:
        halluc_any = 1.0 if len(pred_regions) > 0 else 0.0
        halluc_frac = len(pred_regions) / len(VALID_REGIONS)
        return {"iou": 1.0 - halluc_any, "f1": 1.0 - halluc_any, "ur_hr": halluc_frac, "real_halluc_any": halluc_any}
    untouched = _VALID_SET - gt_regions
    inter = len(pred_regions & gt_regions)
    union = len(pred_regions | gt_regions)
    iou = inter / union if union > 0 else 0.0
    denom = len(pred_regions) + len(gt_regions)
    f1 = (2.0 * inter / denom) if denom > 0 else 0.0
    ur_hr = (len(pred_regions & untouched) / len(untouched)) if untouched else 0.0
    return {"iou": iou, "f1": f1, "ur_hr": ur_hr, "real_halluc_any": 0.0}


def score_single_rollout(text: str, *, label: int, source: str, gt_regions: frozenset[str],
                         answer_prob: float | None = None, mode: str = "counterfactual",
                         beta: float = 0.05, w_acc: float = 1.0, w_part: float = 1.0,
                         halluc_alpha: float = 1.5, r_cf: float = 0.0, w_cf: float = 0.5) -> dict:
    """Chấm điểm 1 rollout đơn lẻ; trả dict gồm `reward` cuối và các thành phần để log/ablation."""
    p = parse_response(text)
    r_fmt = 1.0 if p.format_ok else 0.0
    if r_fmt == 0.0:
        return {"reward": 0.0, "r_fmt": 0.0, "r_acc": 0.0, "r_part": 0.0, "r_cf": 0.0, "parsed": p}

    y = 1.0 if int(label) == 1 else 0.0
    if answer_prob is not None:
        r_acc = float(1.0 - abs(y - float(answer_prob)))
    else:
        pred_y = 1.0 if p.answer == "Yes" else 0.0
        r_acc = 1.0 if pred_y == y else 0.0

    r_part = 0.0
    if mode == "counterfactual":
        if source == "rep" and len(gt_regions) > 0:
            rm = region_metrics_single(p.pred_regions, gt_regions, is_real=False)
            r_part = rm["iou"] - float(halluc_alpha) * rm["ur_hr"]
        elif int(label) == 0:
            rm = region_metrics_single(p.pred_regions, frozenset(), is_real=True)
            r_part = 1.0 if len(p.pred_regions) == 0 else -float(halluc_alpha) * rm["ur_hr"]
        # source == "raw" và label == 1 (FF++ fake gốc không có GT vùng): giữ r_part = 0.0
        task = w_acc * r_acc + w_part * r_part + w_cf * float(r_cf)
    else:
        # outcome_only (baseline 2605.31192)
        task = w_acc * r_acc

    reward = r_fmt * (1.0 + float(beta) * task)
    return {"reward": float(reward), "r_fmt": r_fmt, "r_acc": r_acc, "r_part": r_part,
            "r_cf": float(r_cf), "parsed": p}


def counterfactual_pair_bonus(real_parsed: ParsedResponse, rep_parsed: ParsedResponse,
                              gt_regions: frozenset[str]) -> tuple[float, float]:
    """Tính thưởng nhất quán cặp phản thực `(r_cf_real, r_cf_rep)` cho cặp đồng khung hình `(I_real, I_rep(R))`.
    - Thưởng +1.0 khi I_real đoán `No` sạch vùng (`pred_regions == ∅`) VÀ I_rep đoán `Yes`, chỉ đúng ≥ 1 vùng thuộc R,
      không bịa vùng nào thuộc `¬R`.
    - Thưởng một phần +0.5 khi đảo nhãn đúng (`No -> Yes`) và không bịa vùng nào trên cả `I_real` lẫn `¬R`."""
    if not (real_parsed.format_ok and rep_parsed.format_ok):
        return 0.0, 0.0
    untouched = _VALID_SET - gt_regions
    real_clean = (real_parsed.answer == "No") and (len(real_parsed.pred_regions) == 0)
    rep_yes = rep_parsed.answer == "Yes"
    rep_no_halluc = len(rep_parsed.pred_regions & untouched) == 0
    rep_hits_gt = len(rep_parsed.pred_regions & gt_regions) > 0
    if real_clean and rep_yes and rep_no_halluc and rep_hits_gt:
        return 1.0, 1.0
    if real_clean and rep_yes and rep_no_halluc:
        return 0.5, 0.5
    return 0.0, 0.0


def group_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Chuẩn hóa lợi thế theo nhóm GRPO trên `rewards` [B, G]. Nhóm hằng số (std < eps) trả advantage 0."""
    if rewards.ndim != 2:
        raise ValueError(f"rewards phải dạng [B, G], nhận {tuple(rewards.shape)}")
    r = rewards.float()
    mean = r.mean(dim=1, keepdim=True)
    std = r.std(dim=1, unbiased=False, keepdim=True)
    adv = (r - mean) / std.clamp_min(eps)
    return torch.where(std > eps, adv, torch.zeros_like(adv))
