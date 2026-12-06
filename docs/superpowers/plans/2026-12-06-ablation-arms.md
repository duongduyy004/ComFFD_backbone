# Ablation Arms 1–5 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add Arms 1–5 of `CompFFD/ablation_arms_design.md` on top of Arm 0 (`raw_rep_filt`) as config flags in `detector/ffd`, one YAML per arm, plus a `rep_blend` generator in `preprocessing/`.

**Architecture:** New `TrainConfig` keys (hash-neutral at defaults, via `NEW_DEFAULTS`) switch the sampler, per-sample target/weight, transform, mask head, PEFT mode and patch stress inside the existing train loop. Arm 5 is a zero-GPU post-processing step reading the `scores_*.parquet` that `evaluate_run` already writes. Arms are cumulative: each YAML inherits the previous arm's keys.

**Tech Stack:** Python (`py`), PyTorch, transformers `CLIPVisionModel`, peft, OpenCV, pandas, pytest. All new code is "chưa chạy thử" on GPU/real FF++; tests use `tests/synth_ffpp.py` (MINH HỌA data) and a tiny random CLIP via `vision_config`.

**Spec:** `CompFFD/ablation_arms_design.md` and `CompFFD/ablation_arms_implementation_2026-12-06.md`.

## Global Constraints

- Real set = 100% FF++ real; no `seam`, no DFDC, no external data.
- Backbone fixed: CLIP ViT-L/14 + LoRA (`q_proj`,`v_proj`, r=16); 224×224 → 16×16=256 patches, D=1024.
- Arm 1: batch 32 = 16 real / 8 FF++ fake / 8 `rep_filt`; `rep_label=0.9`; StrongAug p=0.5 on all classes: JPEG QF∈[50,95], Gaussian blur (k∈{3,5}, σ∈[0.1,1.5]) or light Gaussian noise, down-up scale 0.5→1.0.
- Arm 2: mask blur σ∈[3,9]; 50% of samples via `cv2.seamlessClone(NORMAL_CLONE)`; drop if area(M)/area(face) < 0.05; 80% sharp (w=1.0, y=0.9) + 20% soft-edge (w=0.5, y=0.85).
- Arm 3: `Conv2d(1024,256,1)→GELU→Conv2d(256,1,1)`; loss = cls + 0.3·(BCE+Dice); GT = AvgPool 16×16 of soft mask; real → zeros; FF++ fake → mask weight 0; head off at inference.
- Arm 4: LoRA + all `nn.LayerNorm` trainable; lr_LoRA 1e-4, lr_LN 2e-5; stress p=0.5, top 35% patches by cosine to CLS, fake samples only, train only.
- Arm 5: temperature T and threshold τ* (Youden J) fitted on **FF++ val only**; video score = mean of top ceil(0.3·N_v) frame probabilities.
- Arm 1+ epoch length = Arm 0's: `ceil(N_train_arm0 / 32)` batches (N_train_arm0 = raw + filtered rep), so optimizer steps, cosine schedule, `patience` and validation cadence match Arm 0. Every batch keeps the 16/8/8 composition throughout the epoch (groups cycle with fresh permutations).
- Augment seed must differ per occurrence: a frame repeated within an epoch gets new augment parameters.
- Arm 2 trains on exactly the same source frames as Arm 0/1 (`filter_aug` applied before blending: `filter_min_r=0.75`, `mask_frac_final >= median rep`).
- Backbone class is `LoraTrunk` (`ffd/backbone.py`); transformers 5.22.2: `CLIPEncoderLayer.forward(hidden_states, attention_mask, **kwargs)` returns a Tensor.
- Anti-leakage: nothing is tuned on Celeb-DF. New config keys equal to default must not change `config_hash`.
- Commit messages in English. Run tests from `detector/`: `.venv\Scripts\python -m pytest <path> -v`.

## Review Focus

1. Old runs resume/evaluate unchanged: `config_hash` of a pre-existing config is identical after adding keys.
2. Balanced sampler with an empty or too-small group (arm `raw` has no rep; fewer rep than quota): clear `ValueError` / sample with replacement, never silent skew.
3. Image flip and mask flip stay consistent (asymmetric box in `synth_ffpp` makes this checkable).
4. Calibration degenerate inputs: val with one class, constant logits, a video with 1 frame (k ≥ 1), tied probabilities.
5. `rep_blend` degenerate inputs: empty mask, mask touching the border (`seamlessClone` raises), tiny area → dropped, not crashed.

---

### Task 1: Config keys (hash-neutral)

**Files:**
- Modify: `ffd/config.py` (TrainConfig fields, `NEW_DEFAULTS`, `PEFTS`, validation)
- Test: `tests/test_config.py`

**Interfaces:**
- Produces new `TrainConfig` fields with defaults: `sampler: str = "epoch"` (`"epoch"|"balanced"`), `rep_label: float = 1.0`, `strong_aug: bool = False`, `aug_manifest: str = "manifest_aug"` (`"manifest_aug"|"manifest_aug_blend"`), `mask_loss: bool = False`, `lambda_seg: float = 0.3`, `lr_ln: float = 2e-5`, `p_stress: float = 0.0`, `stress_k: float = 0.35`; `PEFTS` gains `"lora+ln"`. All new keys added to `NEW_DEFAULTS`.

- [ ] **Step 1: Write failing tests** in `tests/test_config.py`: `test_new_keys_default_do_not_change_hash` (hash of a config built with explicit defaults == hash of one built without the keys, and equals the value recorded for an existing YAML `backbones/clip_vit_l14/lora/config.yaml`); `test_new_key_changes_hash` (`sampler="balanced"` ≠ default); `test_invalid_values_rejected` (`sampler="x"`, `rep_label=1.5`, `p_stress=1.2`, `stress_k=0`, `aug_manifest="x"`, `mask_loss`/`strong_aug` non-bool, checked with `type(v) is bool` so `1` is rejected → `ValueError`).
- [ ] **Step 2: Run** `pytest tests/test_config.py -v`; expected FAIL (unknown keys).
- [ ] **Step 3: Implement** fields + validation in `load_train_config` (ranges: `rep_label∈(0,1]`, `p_stress∈[0,1]`, `stress_k∈(0,1)`, `lambda_seg≥0`, `lr_ln>0`).
- [ ] **Step 4: Run** the same tests plus full `tests/test_config.py`; expected PASS.
- [ ] **Step 5: Commit** `feat(config): add ablation arm keys, hash-neutral at defaults`.

### Task 2: Arm 1 — BalancedEpochBatchSampler

**Files:**
- Modify: `ffd/train.py` (new class beside `EpochBatchSampler`; choose by `cfg.sampler`)
- Test: `tests/test_train.py`

**Interfaces:**
- Produces `BalancedEpochBatchSampler(groups: np.ndarray, bs: int, seed: int, quota: dict[str, float], n_batches: int)` with the same API as `EpochBatchSampler` (`set_epoch(e)`, `__len__ == n_batches`, `.batches`: list of lists of dataset indices). `__iter__` yields lists of `(epoch, i, occ)` where `occ` = how many times index `i` was already drawn earlier in this epoch (0 on first draw). `groups[i] ∈ {"real","fake","rep"}`; quotas `{"real":.5,"fake":.25,"rep":.25}` → 16/8/8 at bs=32.
- Each group is consumed through a cycling stream of fresh permutations (generator seeded `seed*100_003+epoch`, advanced per cycle), so the last batch of an epoch is also exactly 16/8/8 and the composition holds from the first to the last batch (e.g. 20,861 real: the 1,304th pass wraps into a new permutation instead of shrinking the batch).
- Consumes in `train()`: `groups` derived from `ds.items` (`label==0`→real; `source=="rep"`→rep; else fake). `n_batches = ceil(len(arm0_list) / batch_size)` where `arm0_list` = raw + filtered rep (same N as Arm 0; with `rep_blend` use the same N, see Task 5). Per-group count = `round(bs * q)`; `ValueError` if any group gets < 1 or the counts do not sum to `bs` (small `bs` in tests must pick quotas that divide). `TrainList.__getitem__` keeps accepting a plain `int` (uses `self.epoch`, as today), `(epoch, i)` and `(epoch, i, occ)` (branch on `isinstance(key, tuple)` and `len`); old tests calling `ds[0]` must pass unchanged. For `(epoch, i, occ)`: seed = `item_seed(seed, epoch, i)` when `occ == 0` (identical to today), `item_seed(seed, epoch, i, occ)` otherwise.

- [ ] **Step 1: Failing tests:** `test_balanced_batch_composition` (every batch incl. the last has exactly 16/8/8; deterministic for same `(seed, epoch)`, different across epochs); `test_balanced_len_equals_arm0_batches`; `test_balanced_real_cycles_uniformly` (each real index drawn ⌊·⌋ or ⌈·⌉ times, early/late halves of the epoch both ≈50% real); `test_balanced_occ_increments_and_seeds_differ` (repeated index → `occ>0` → different `rng` draws in `TrainList`, `occ==0` bit-exact with old key); `test_quota_rounding_and_invalid_quota_raise`; `test_trainlist_int_key_unchanged`; `test_balanced_empty_group_raises` (no rep → `ValueError` naming the group); `test_balanced_small_group_resamples` (3 rep, quota 8 → valid indices only); `test_train_uses_balanced_sampler` (tiny run: `frac_real≈0.5` in `train_log.csv`, `total_steps == max_epochs * n_batches`).
- [ ] **Step 2: Run** `pytest tests/test_train.py -k balanced -v`; expected FAIL.
- [ ] **Step 3: Implement** the class and wire `train()`: `per_epoch = len(sampler)`; `total = max_epochs * per_epoch`; `frac_real`/`frac_rep` computed from the sampler's actual batches (use drawn indices, not `ds.items` totals). `patience`, `max_epochs`, `warmup_frac` stay as Arm 0.
- [ ] **Step 4: Run** `pytest tests/test_train.py -v`; expected PASS (old tests unchanged).
- [ ] **Step 5: Commit** `feat(train): balanced 16/8/8 batch sampler for arm 1`.

### Task 3: Arm 1 — soft targets, per-sample weights, StrongAug, YAML

**Files:**
- Modify: `ffd/heads/binary.py` (`loss`), `ffd/data/transforms.py` (`strong_aug`), `ffd/data/trainset.py` (`__getitem__`), `ffd/train.py` (use `batch["target"]`, `batch["weight"]`)
- Create: `backbones/clip_vit_l14/lora/arm1_rep_filt_bal.yaml`
- Test: `tests/test_model.py`, `tests/test_data.py`

**Interfaces:**
- `BinaryHead.loss(pred, targets)`: `targets["L0"]` may be soft; optional `targets["W"]` per-sample weights → weighted mean `sum(w·bce)/sum(w)`; no `W` → identical to current output.
- `strong_aug(img_bgr: np.ndarray, rng: np.random.Generator, p: float = 0.5) -> np.ndarray` in `transforms.py`: independently applies (each with prob `p`) JPEG QF∈[50,95], blur-or-noise, down-up scale; applied after `to_size`. When `strong_aug=True` the legacy `p_jpeg` JPEG step in `train_transform` is skipped (StrongAug already contains JPEG; avoids double compression — call of the plan); `rng` is consumed only when `strong_aug=True`, so old seeds/images stay bit-exact. Flip stays as is.
- `TrainList.__getitem__` returns extra keys `target` (0.0 real, 1.0 FF++ fake, `cfg.rep_label` rep) and `weight` (1.0). `TrainList.__init__` gains `rep_label: float = 1.0, strong_aug: bool = False`.

- [ ] **Step 1: Failing tests:** `test_head_loss_weighted_matches_manual`, `test_head_loss_without_w_unchanged`; `test_strong_aug_deterministic_and_shape`, `test_strong_aug_off_keeps_old_images_bitexact` (default `TrainList` output equals pre-change pixels); `test_trainlist_targets` (rep rows get 0.9, raw fake 1.0, real 0.0).
- [ ] **Step 2: Run** the tests; expected FAIL.
- [ ] **Step 3: Implement** the signatures above; train loop passes `{"L0": batch["target"], "W": batch["weight"]}` and keeps `batch["label"]` for logging/metrics.
- [ ] **Step 4: Create** the YAML = L14 lora config + `arm: raw_rep_filt`, `sampler: balanced`, `rep_label: 0.9`, `strong_aug: true`, `run_name: arm1_rep_filt_bal`.
- [ ] **Step 5: Run** `pytest tests -v -x`; expected PASS. Commit `feat(arm1): soft rep label, weighted loss, StrongAug, config`.

### Task 4: Arm 2 — `build_rep_blend.py` (preprocessing)

**Files:**
- Create: `preprocessing/build_rep_blend.py`, `preprocessing/test_build_rep_blend.py`

**Interfaces:**
- `color_match(src: np.ndarray, dst: np.ndarray, mask: np.ndarray) -> np.ndarray`: shift/scale LAB mean/std of `src` inside `mask>0.5` to those of `dst` in the same region; uint8 BGR out.
- Pipeline order inside `blend()`: `fake = color_match(fake, real, mask_bin)` runs first, for **both** branches (design: color matching precedes pasting; call of the plan), then clone or alpha blend. A test asserts `color_match` is called once per blend.
- `build(write=True)` also writes `ffpp/rep_blend_report.json` with `n_rep_before_filter`, `tau_m`, `n_rep` (rows kept by `filter_aug`), `n_rep_before_blend_drop` (= `n_rep`), `n_rep_after_blend_drop`, drop counts per reason. Task 5's `synth_ffpp(blend=True)` writes the same file.
- `color_match` clamps `std_src = max(std_src, 1e-6)` and the ratio `std_dst/std_src` to `[0.2, 5.0]` per LAB channel.
- `blend(real: np.ndarray, fake: np.ndarray, mask_bin: np.ndarray, rng, *, use_clone: bool) -> tuple[np.ndarray, np.ndarray]`: returns `(image, soft_mask)`; soft mask = Gaussian blur of binary mask with σ ~ U(3,9). `use_clone` → `cv2.seamlessClone(fake, real, mask_u8, p, cv2.NORMAL_CLONE)` where `mask_u8` is the **binary** 0/255 uint8 mask (never the blurred one) and `p = (x + w//2, y + h//2)` from `cv2.boundingRect(mask_u8)`. Fallback to alpha blend `M̃·fake + (1−M̃)·real` when the mask is empty, when the bounding box is closer than 2 px to any border (`x<2`, `y<2`, `x+w>W-2`, `y+h>H-2`), or on `cv2.error`. Returned `soft_mask` is the blurred mask in both paths (it is the Arm 3 GT).
- `build(root: Path, write: bool, seed: int = 0) -> dict`: input rows = `rep` rows of `manifest_aug.parquet` **after `ffd.data.augfilter.filter_aug`** (same Arm 0 set; import it, do not reimplement), then for each row: real = `raw` row (`method=="real"`, same `tid`, `frame_idx`); fake = `raw` row (`method==row.method`, same `tid`, `frame_idx`); binary mask from `mask_path` (>127); drop if `mask.mean() < 0.05` (reason `small_area`); `rng` seeded by `item_seed(seed, path)`; 50% `use_clone`; 20% flagged `soft=True` (w=0.5, y=0.85) else w=1.0, y=0.9. Writes `ffpp/aug_blend/train/rep/*.jpg`, soft masks `ffpp/aug_blend/train/masks/*.png` (uint8, 0–255 = M̃), `ffpp/manifest_aug_blend.parquet` = original columns + `soft: bool`, `weight: float`, `target: float`; drops go to `drops_blend.parquet`. Dry-run (default) only reports counts.
- Assumption to verify on real data (not testable on synthetic): the source fake crop for a rep row is the `raw` frame with the same `(method, tid, frame_idx)`. `--check` flag: re-pastes with a hard mask and reports mean abs diff vs the existing rep image; must be small (< 3 gray levels) or the assumption is wrong and the script stops.

- [ ] **Step 1: Failing tests:** `test_build_uses_only_filtered_rep_rows` (rows failing `r>=0.75` or `mask_frac_final>=median` never appear in the output); `test_blend_clone_center_uses_boundingrect` (off-center mask keeps content at the mask location); `test_blend_clone_never_receives_soft_mask`; `test_blend_calls_color_match_once`; `test_build_write_emits_report_json`; `test_blend_margin_under_2px_falls_back`; `test_color_match_constant_channel_no_blowup`; `test_color_match_moves_stats_toward_dst`; `test_blend_soft_mask_range_and_sigma` (values in [0,1], transition width grows with σ); `test_blend_empty_mask_returns_real`; `test_blend_border_mask_falls_back` (no exception); `test_build_dryrun_writes_nothing`; `test_build_write_ratios` (≈20% soft, ≈50% clone over many rows, tiny-area rows dropped, manifest has `soft/weight/target`); `test_build_deterministic`.
- [ ] **Step 2: Run** `pytest test_build_rep_blend.py -v` (preprocessing venv); expected FAIL.
- [ ] **Step 3: Implement** per interfaces (reuse `preprocess_ffpp.paste` / `save_mask`/atomic writers by import, no copy).
- [ ] **Step 4: Run** tests; expected PASS. Commit `feat(preprocessing): build rep_blend with color matching and soft blending`.

### Task 5: Arm 2 — trainset reads `rep_blend`, YAML

**Files:**
- Modify: `ffd/data/ffpp.py` (`aug_frames(data_root, manifest="manifest_aug")`), `ffd/data/trainset.py`, `ffd/data/augfilter.py` (not applied to blend manifest), `ffd/train.py`
- Create: `backbones/clip_vit_l14/lora/arm2_rep_filt_blend.yaml`
- Test: `tests/test_data.py`, `tests/synth_ffpp.py` (option `blend=True` writes `manifest_aug_blend.parquet` with `soft/weight/target`)

**Interfaces:**
- `TrainList(..., aug_manifest="manifest_aug")`: with `"manifest_aug_blend"`, rep rows take `target`/`weight` from the manifest (overriding `rep_label`), skip `filter_aug` (the blend manifest was already built from the filtered set in Task 4, so N equals Arm 0's; the area drop `<0.05` may remove a few rows — `n_batches` still uses Arm 0's N, taken from `aug_stats["n_rep_before_blend_drop"]` written by the builder), and `source` stays `"rep"`; `aug_stats` in `run_info` is always set (`n_rep`, `n_rep_before_filter`, `tau_m` read from the builder's report file `ffpp/rep_blend_report.json`) so downstream code never hits a missing key; `manifest_sha256.aug` in `run_info` must hash the blend file.
- Arm 2 YAML = Arm 1 + `aug_manifest: manifest_aug_blend`, `run_name: arm2_rep_filt_blend`.

- [ ] **Step 1: Failing tests:** `test_trainlist_blend_targets_and_weights` (soft rows 0.85/0.5, others 0.9/1.0); `test_blend_manifest_missing_raises_clear_error`; `test_run_info_hashes_blend_manifest`.
- [ ] **Step 2–4:** run → implement → run `pytest tests -v -x`; expected PASS.
- [ ] **Step 5: Commit** `feat(arm2): train on rep_blend manifest with soft weights`.

### Task 6: Arm 3 — patch-token mask head

**Files:**
- Modify: `ffd/backbone.py` (trunk returns `"patch_last"`), `ffd/model.py` (`mask_head` when `cfg.mask_loss`), `ffd/data/trainset.py` (mask target), `ffd/data/transforms.py` (flip mask with image), `ffd/train.py`
- Create: `ffd/heads/mask.py`, `backbones/clip_vit_l14/lora/arm3_rep_filt_mask.yaml`
- Test: `tests/test_model.py`, `tests/test_data.py`, `tests/test_train.py`

**Interfaces:**
- `LoraTrunk.forward` always adds `"patch_last": Tensor[B, N, D]` (last-layer tokens without CLS, from `last_hidden_state[:, 1:]`).
- `MaskHead(dim: int, hidden: int = 256)`: `forward(patch_last) -> Tensor[B, g, g]` logits with `g = sqrt(N)`; `Detector.forward` adds `"mask_logit"` only when `cfg.mask_loss` and in training mode (`self.training`).
- `mask_loss(logit, gt, w, lam) -> Tensor`: `lam * (BCEWithLogits + Dice)`; BCE averaged over samples with `w>0`; **Dice is batch-level (micro-averaged)**: `1 − (2·Σp·g + ε)/(Σp + Σg + ε)` summed over all `w>0` samples in the batch (per-sample Dice is degenerate for real images with `g=0`); zero when no sample has `w>0`.
- `TrainList.__getitem__` adds `mask` (float32 `[16,16]`, AvgPool of the soft mask resized to 224; zeros for real) and `mask_w` (1.0 for real and rep, 0.0 for FF++ fake). `train_transform` returns the flip flag already; the dataset flips `mask` identically.
- Mask path is read from `aug.mask_path` (PNG 0–255 → /255).

- [ ] **Step 1: Failing tests:** `test_trunk_returns_patch_last_shape`; `test_mask_head_shape`; `test_mask_loss_ignores_zero_weight_and_handles_all_zero`; `test_dice_is_batch_level_real_images_contribute_bce_only`; `test_dataset_mask_flip_consistent` (using the asymmetric box: flipped image ↔ flipped mask); `test_dataset_mask_weights` (real → zeros, w=1; FF++ fake → w=0; rep → nonzero); `test_mask_head_not_in_eval_forward`; `test_train_step_with_mask_loss_runs` (tiny CLIP, 1 epoch).
- [ ] **Step 2–4:** run (FAIL) → implement → run `pytest tests -v -x` (PASS). The "only LoRA/LN and head trainable" assertion in `Detector.__init__` must accept `mask_head.` parameters.
- [ ] **Step 5: YAML** `arm3_rep_filt_mask.yaml` = Arm 2 + `mask_loss: true`, `lambda_seg: 0.3`, `run_name: arm3_rep_filt_mask`. Commit `feat(arm3): auxiliary patch mask head and loss`.

### Task 7: Arm 4a — LoRA + LayerNorm with separate lr

**Files:**
- Modify: `ffd/backbone.py` (`peft == "lora+ln"`: LoRA wrap then unfreeze every `nn.LayerNorm`), `ffd/model.py` (`no_decay_names`, assertion), `ffd/train.py` (param groups: LoRA + head + `mask_head` at `cfg.lr` with weight decay, except biases at wd 0; LN at `cfg.lr_ln`, wd 0; add an assertion that the number of parameters across all groups equals the number of `requires_grad` parameters of the `Detector`, so `mask_head` can never be dropped)
- Test: `tests/test_model.py`, `tests/test_train.py`

**Interfaces:**
- `LoraTrunk.ln_param_names()` returns LN param names also for `"lora+ln"`. Existing `"lora"` and `"ln"` behaviour and optimizer groups unchanged (resume of old runs must still load).

- [ ] **Step 1: Failing tests:** `test_lora_ln_trainables_are_lora_plus_ln_plus_head`; `test_lora_ln_optimizer_groups_lrs` (three groups with lr 1e-4 / 2e-5, wd 0.01 / 0 for LN); `test_lora_only_groups_unchanged` (also: with `peft="lora"` and no mask head the groups are exactly as today so old `last.pt` resumes); `test_mask_head_in_lr_group_and_param_count_matches` (`peft="lora+ln"`, `mask_loss=True`: mask_head params at `lr`, not `lr_ln`; group param total == trainable total).
- [ ] **Step 2–4:** run (FAIL) → implement → run (PASS). Note: with peft wrapping, LN modules are reached via `self.base` modules; verify the names resolve with `ln_param_names()` after wrapping.
- [ ] **Step 5: Commit** `feat(arm4): LoRA + LayerNorm tuning with separate lr`.

### Task 8: Arm 4b — Selective Patch Stress

**Files:**
- Modify: `ffd/backbone.py`, `ffd/model.py`, `ffd/train.py`
- Create: `backbones/clip_vit_l14/lora/arm4_rep_filt_stress.yaml`
- Test: `tests/test_model.py`

**Interfaces:**
- `LoraTrunk.forward_stress(x, stress_mask: Tensor[B] bool, k: float, generator) -> dict` (same output keys as `forward`): runs the encoder with `output_hidden_states=True`, takes `h = hidden_states[-2]` (input of the last layer), and for rows where `stress_mask` is true computes `s_j = cos(h_j, h_cls)` over patches, replaces the top `ceil(k·N)` patches with standard-normal noise scaled to the row's patch std (call of the plan; drop-token is the alternative, not implemented), then applies the last encoder layer as `out = last_layer(h, None)` (transformers 5.22.2 signature; accept Tensor or tuple: `out[0] if isinstance(out, tuple) else out`) and `post_layernorm` to the CLS token. Returns the **full dict** like `forward` (`"cls"`, `"patch"`, `"patch_last"`), so `MaskHead` never hits a `KeyError`; all three keys go through the same post-processing as `LoraTrunk.forward` (with an all-false `stress_mask` each key matches `forward` exactly). Start from `h = hidden_states[-2].clone()` before overwriting patches (in-place write on an autograd intermediate breaks `backward`). Noise scale = per-sample scalar std of that row's patch tokens (`h[row, 1:].std()`). Rows with `stress_mask` false must equal the normal forward output. Noise comes from `torch.Generator(device=x.device)` (or CPU noise moved with `.to(h.device, h.dtype)`). Locate the last layer and `post_layernorm` through a helper that works for the peft-wrapped and the plain model.
- `Detector.forward(x, stress_mask=None)`; `train()` draws `stress_mask = (rand(B) < cfg.p_stress) & (is fake or rep)` (FF++ fake and rep only; never real); stress is skipped in eval. **Rows with `stress_mask=True` get `mask_w = 0`** in the mask loss (their `patch_last` contains injected noise exactly on the patches the mask GT marks as fake).
- YAML = Arm 3 + `peft: lora+ln`, `lr_ln: 2.0e-5`, `p_stress: 0.5`, `stress_k: 0.35`, `run_name: arm4_rep_filt_stress`.

- [ ] **Step 1: Failing tests:** `test_stress_off_equals_normal_forward` (all-false mask → same `cls` as `forward`, atol 1e-5, tiny CLIP); `test_stress_changes_only_selected_rows`; `test_stress_replaces_exactly_ceil_kN_top_patches` (spy on indices); `test_stress_never_applied_in_eval`; `test_real_rows_never_stressed_in_train_step`; `test_stress_returns_patch_last_and_mask_loss_runs`; `test_stressed_rows_have_zero_mask_weight`; `test_stress_generator_device_matches_input` (CPU in CI; asserts the generator is built from `x.device`).
- [ ] **Step 2–4:** run (FAIL) → implement → run `pytest tests -v -x` (PASS).
- [ ] **Step 5: Commit** `feat(arm4): selective patch stress`.

### Task 9: Arm 5 — calibration and top-k video pooling

**Files:**
- Create: `ffd/calib.py`, `tests/test_calib.py`
- Modify: `ffd/cli.py` (command `calib`)

**Interfaces:**
- `fit_calibration(val_logits: np.ndarray, val_labels: np.ndarray) -> dict`: returns `{"T": float, "tau": float, "youden_j": float}`; `T` minimizes val BCE of `logit/T` with `T ∈ [0.05, 20.0]` (bounded 1-D search; separable val must not push T→0); `tau` maximizes Youden J over probabilities `sigmoid(logit/T)`; ties broken deterministically by the `tau` closest to 0.5 (then the smaller `tau`). `result_calib.json` stores `T`, `tau`, `val_youden_j`. Raises `ValueError` if one class only or logits are constant.
- `apply_calibration(logits, cal) -> np.ndarray` probabilities.
- `video_topk(df: pd.DataFrame, k: float = 0.3) -> pd.DataFrame`: columns `video_id,label,p_video`; mean of top `ceil(k·N_v)` (≥1) frame probabilities per video; input needs `video_id,label,prob`.
- `calibrate_run(run: Path) -> Path`: reads `scores_val.parquet` (fit) and `scores_ffpp_test.parquet`/`scores_celebdf.parquet` (apply only), writes `result_calib.json` with ACC/PREC/RECALL/F1 at `tau`, AUC frame, AUC video (mean and top-k) per dataset, and copies `n_videos_dropped` from `result.json` so video counts match `evaluate_run` (group by the `video_id` column of `scores_*.parquet`; check it exists first). Celeb-DF is never passed to `fit_calibration` (tested). CLI: `python -m ffd.cli calib --run <dir>`.

- [ ] **Step 1: Failing tests:** `test_fit_calibration_recovers_known_temperature` (synthetic logits scaled by 3 → T≈3); `test_tau_maximizes_youden`; `test_tau_tie_breaks_toward_half`; `test_fit_raises_on_single_class_and_constant_logits`; `test_video_topk_ceil_and_single_frame`; `test_video_topk_ties_deterministic`; `test_calibrate_run_uses_only_val_for_fit` (patch `fit_calibration` to assert its input equals `scores_val`); `test_calibrate_run_writes_json` (tiny fixture run dir with fake score parquets).
- [ ] **Step 2–4:** run (FAIL) → implement (`scipy`/`sklearn` only if already in `requirements-*.txt`; otherwise numpy grid search) → run (PASS).
- [ ] **Step 5: Commit** `feat(arm5): val-fitted temperature/threshold and top-k video pooling`.

### Task 10: Run matrix and docs

**Files:**
- Modify: `README.md` (detector), `CompFFD/ablation_arms_design.md` (results table stays empty; add the exact commands)
- Test: `tests/test_cli.py`

- [ ] **Step 1: Failing test** `test_all_arm_yamls_load_and_chain` (Arms 1–4 only; Arm 5 has no training YAML): each `arm[1-4]_*.yaml` loads via `load_train_config`, differs from the previous arm only by the keys that arm introduces, and all have distinct `config_hash`.
- [ ] **Step 2–3:** run (FAIL) → fix YAMLs/README with the per-arm commands (`python -m ffd.cli train --config backbones/clip_vit_l14/lora/armN_*.yaml`, `python -m ffd.cli eval --run <dir>`, `python -m ffd.cli calib --run <dir>`) and the order: `build_rep_blend.py --check` → dry-run → `--write` before Arm 2.
- [ ] **Step 4:** `pytest tests -v` full suite; expected PASS.
- [ ] **Step 5: Commit** `docs: arm run matrix and commands`.

## Self-review notes

- Spec coverage: Arm 1 → T2,T3; Arm 2 → T4,T5; Arm 3 → T6; Arm 4 → T7,T8; Arm 5 → T9; YAML/run matrix → T10; Review Focus items 1–5 are tested in T1, T2, T6, T9, T4.
- Types used across tasks: `target`/`weight`/`mask`/`mask_w` batch keys (T3→T5→T6→T8), `forward(x, stress_mask)` (T8), `ln_param_names` (T7→T8).
- Risks stated, not hidden: T4's source-fake-crop assumption and T8's HF layer-call signature can only be verified on real data / the installed transformers version.
