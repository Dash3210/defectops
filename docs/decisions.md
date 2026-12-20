# Architecture Decision Records (ADRs)

This document records the foundational engineering decisions for `defectops`.

---

## ADR-001: Keep PyTorch in the `[train]` Optional Extra

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option B (`confidence=0.9666`, `P(B)=0.9833` vs `P(A)=0.0167`).

### Context

`defectops` spans lightweight workflows (configuration validation, procedural fixture verification, metadata inspection, and future ONNX Runtime serving) alongside GPU/CPU model training. Bundling `torch` and `torchvision` in core `[project.dependencies]` would force multi-gigabyte framework installs and CUDA/CPU wheel conflicts in environments that never train models.

### Decision

Keep core `[project.dependencies]` minimal (`numpy`, `pillow`, `pydantic`). Declare `torch` and `torchvision` exclusively under `[project.optional-dependencies].train`. Non-training modules (including `defectops.train.config` and CLI commands outside `smoke`/`train`) must not import `torch` at module import time; training entry points lazy-import `torch`.

### Consequences

- Base installs and future `[serve]` / `[export]` environments remain lightweight and fast.
- Developers and CI training runs install `pip install -e ".[dev,train]"` (or `make install` / `make install-cuda`).
- Importing `defectops.train.config` is tested to guarantee `torch` is not loaded into `sys.modules`.

---

## ADR-002: Procedural Fixture Engine with Canonical Raw-Array SHA-256 Manifest

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option B (`confidence=0.9914`, `P(B)=0.9957` vs `P(A)=0.0043`).

### Context

End-to-end verification of anomaly detection pipelines requires deterministic normal and defective samples with pixel-accurate masks across categories (`pcb_micro`, `metal_nut`, `tile_surface`) and splits (`train`, `cal`, `val`, `test`). Committing raw binary PNG files to git bloats repository history and introduces cross-platform PNG encoder/metadata hash drift.

### Decision

Generate fixtures procedurally via `defectops.data.fixtures` using isolated per-sample `PCG64` generators seeded from SHA-256 digests of `(seed, category, split, index, label)`. Track only `tests/fixtures/manifest.json` in git, storing canonical raw-array SHA-256 digests (`shape:dtype:` + contiguous raw bytes) for every image and mask.

### Consequences

- Zero binary image blobs are committed to git; `tests/fixtures/manifest.json` stays compact and diff-friendly.
- `verify_fixture_manifest` validates bit-exact procedural regeneration hashes across platforms and also validates on-disk PNG round-trips when images are materialized locally.
- Tampering with either the manifest or materialized PNGs is detected immediately via `make fixture-integrity`.

---

## ADR-003: Pydantic v2 Frozen `BaseModel` Configs & Hard Colab Compute-Unit Caps

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option A (`confidence=0.9775`, `P(A)=0.9887` vs `P(B)=0.0113`).

### Context

Training experiments must be reproducible, strictly validated at configuration boundaries, and protected against accidental cloud GPU overspend on Google Colab.

### Decision

Define training, hardware, and budget schemas as immutable Pydantic v2 `BaseModel` classes (`frozen=True`, `extra="forbid"`). Enforce hard Colab Compute Unit (CU) caps in code before execution:

- **Total project cap:** `<= 350` CU
- **Phase P3 (training) cap:** `<= 250` CU
- **Phase P4 (export/benchmark) cap:** `<= 100` CU
- **Local hardware (`local_cpu`, `local_rtx3080`):** always `0.0` CU

### Consequences

- Configuration typos and post-construction mutations fail fast with `ValidationError`.
- Exceeding total or phase CU caps raises `BudgetExceededError` before compute is consumed.
- Smoke runs project 10-epoch Colab L4 CU usage directly from measured step latency.

---

## ADR-004: POSIX-First Cross-Platform `Makefile`

- **Status:** Accepted

### Context

Development runs on Windows 11 (GNU Make 4.4.1 with `cmd.exe` or POSIX shells) while CI and container workflows run on Linux (`/bin/sh`). Platform-specific shell idioms (such as unquoted Windows paths, backslashes, or `cmd.exe`-only builtins) break portability.

### Decision

Author a single POSIX-first `Makefile` that switches only interpreter defaults via `ifeq ($(OS),Windows_NT)` (`PY ?= .venv/Scripts/python.exe`, `PYTHON ?= python` on Windows; `PY ?= .venv/bin/python`, `PYTHON ?= python3` on POSIX), always uses forward-slash paths, always double-quotes `"$(PY)"` and `"$(PYTHON)"`, and delegates portable bootstrap/cleanup logic to inline Python commands.

### Consequences

- The same `make install`, `make smoke`, and `make check` commands work identically across Windows and Linux without maintaining duplicate script suites.

---

## ADR-005: Pre-Commit Review Scope

- **Status:** Accepted

### Context

Automated multi-step implementation runs can leave partial artifacts or unverified edits if git history is mutated prematurely.

### Decision

Keep pre-commit verification and code review scoped to the local working tree. Do not create git commits or push to remotes during automated build/verification loops; commit and push only after all quality gates (`make check`, `make smoke`) pass and explicit approval is given.

### Consequences

- Working tree diffs remain clean and reviewable prior to commit.
- Unverified code or generated caches never enter git history.

---

## ADR-006: Benchmark Dataset Scope & Fail-Closed SHA-256 Manifest Policy

- **Status:** Accepted
- **Decision Method:** Engineering rationale recorded directly (the CLM MCP tool was unavailable in the post-restart toolset during Phase P1).

### Context

Phase P1 introduces automated dataset archive ingestion for real industrial anomaly detection benchmarks alongside the procedural fixture suite. Downloading large third-party archives introduces licensing, provenance, transport security, and tar-extraction supply-chain risks. Fabricating placeholder SHA-256 hashes or silently skipping integrity checks would undermine reproducibility and security.

### Decision

Scope the initial benchmark manifest (`src/defectops/data/manifest.json`, packaged via `tool.setuptools.package-data`) to two complementary industrial datasets and six representative surface/electronics categories:

- **`mvtec_ad`** (`metal_nut`, `capsule`, `cable`, `tile`; license: `CC BY-NC-SA 4.0`, non-commercial research/benchmarking only)
- **`visa`** (`pcb1`, `pcb2`; license: `CC BY 4.0`, AWS Open Data Registry)

Enforce a fail-closed integrity and transport policy in `defectops.data.fetch`:

- Store `sha256: null` in the checked-in manifest until the first verified fetch is observed; never fabricate hashes.
- Refuse to download any entry with `sha256: null` (`ChecksumNotPinnedError`) unless the caller explicitly passes `--allow-unpinned` / `allow_unpinned=True`.
- Require `https://` URLs by default (`InsecureUrlError`), restrict `http://` to explicit local loopback testing (`127.0.0.1` / `localhost` with `allow_local_http=True`), and block `HTTPS -> HTTP` protocol downgrades during redirects via `SecureRedirectHandler`.
- Stream downloads to `.part` files with retry/backoff, verify SHA-256 before atomic `os.replace`, and pre-validate every `TarInfo` member (rejecting path traversal, absolute paths, drive letters, symlinks/hardlinks, and device/FIFO entries) before writing any extracted bytes to disk.

### Consequences

- Running `defectops fetch` against any unpinned manifest entry fails safely with `ChecksumNotPinnedError` unless `--allow-unpinned` is passed explicitly.
- Malicious or corrupted archives cannot overwrite local files or escape `<raw-dir>/<dataset>`.
- License metadata (`CC BY-NC-SA 4.0` vs `CC BY 4.0`) is explicit and machine-readable in the manifest.

### Amendment: Verified Upstream SHA-256 Pinning

During live upstream download verification into gitignored `data/raw/`, the legacy `mydrive.ch` URL for MVTec AD returned `HTTP 404`. The `mvtec_ad` manifest entry was switched to the HuggingFace CDN LFS mirror (`https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/resolve/main/mvtec_anomaly_detection.tar.xz`), whose Git LFS `oid` matches the computed archive SHA-256 bit-for-bit.

Both upstream archives were downloaded, verified, and pinned in `src/defectops/data/manifest.json`:

| Dataset | Filename | Verified Bytes | Pinned SHA-256 |
|---------|----------|----------------|----------------|
| `mvtec_ad` | `mvtec_anomaly_detection.tar.xz` | `5264982680` | `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d` |
| `visa` | `VisA_20220922.tar` | `1929840640` | `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362` |

`defectops fetch` / `make fetch` now downloads and verifies both benchmark archives by default and skips re-downloading existing archives idempotently once their on-disk SHA-256 matches the pinned digest, while the fail-closed `ChecksumNotPinnedError` guard remains active for any unpinned custom manifest entries.

---

## ADR-007: Zero-Leakage Dataset Split Builder with Configurable Perceptual `dHash`

- **Status:** Accepted
- **Decision Method:** Engineering rationale recorded directly (the CLM MCP tool was unavailable in the post-restart toolset during Phase P1).

### Context

Industrial anomaly detection trains on normal-only samples while calibrating thresholds (`cal`), tuning hyperparameters (`val`), and reporting final performance (`test`) on mixed normal and defective samples. Naive random splitting can leak defective specimens into `train`, split multiple views of the same physical specimen across partitions, or allow exact/near-duplicate images to inflate evaluation metrics.

### Decision

Implement `defectops.data.splits` to partition `SampleRecord` entries deterministically into `train`, `cal`, `val`, and `test` using SHA-256 group keys over `(seed, category, specimen_id)` and enforce five strict anti-leakage invariants in `verify_no_leakage` (raising `DataLeakageError` on any violation):

1. No duplicate `sample_id` anywhere in the manifest.
2. Train-only-normal enforcement (`split == "train"` requires `label == 0`).
3. Specimen-group isolation: all samples sharing `(category, specimen_id)` reside in a single split.
4. Exact content isolation: identical `image_sha256` digests may not cross split boundaries.
5. Configurable 64-bit perceptual difference hash (`compute_dhash64`) isolation across splits with `max_hamming: int | None = 4` by default for real imagery.

For `build_splits_from_fixtures`, default `max_hamming=None` because centered procedural fixture templates share identical 9x8 macro-luminance gradients by construction (causing intentional `dHash` collisions despite distinct pixel-level seeds and SHA-256 digests).

### Consequences

- Real-dataset split manifests (`build_splits`) automatically catch specimen leakage, exact duplicates, and perceptual near-duplicates across splits.
- Synthetic fixture splits (`defectops split --source fixtures`) remain deterministic, verifiable, and free of false-positive perceptual collisions while preserving exact SHA-256 and specimen isolation.
- Split manifests serialize deterministically via `save_split_manifest` / `load_split_manifest` with explicit `schema_version = "1.0"`.

---

## ADR-008: Deterministic Factory OOD Corruption Suite & Contact-Sheet Grid Renderer

- **Status:** Accepted
- **Decision Method:** Engineering rationale recorded directly (the CLM MCP tool was unavailable in the post-restart toolset during Phase P1).

### Context

Factory inspection cameras experience optical defocus, dim illumination, part orientation drift, lossy JPEG transport, downscaling of small defects, and simultaneous combinations of these degradations. Evaluating robustness in Phase P2+ requires deterministic, reproducible corruptions that preserve image/mask spatial alignment and never silently drop ground-truth defect masks.

### Decision

Implement `defectops.data.ood` with six factory corruptions (`gaussian_blur`, `low_light`, `rotation`, `jpeg_compression`, `downscale_small_defect`, and `compound`) across two severity tiers (`S1` mild, `S2` harsh):

- Derive an isolated `numpy.random.Generator(PCG64(...))` per call from `SHA-256(f"{seed}:{sample_id}:{corruption}:{severity}")`, keeping global RNG state untouched and ensuring cross-platform determinism.
- Keep caller RGB and mask buffers immutable and preserve strictly binary `{0, 255}` uint8 masks.
- Apply geometric rotation to RGB with `PIL.Image.Resampling.BILINEAR` and to masks with `PIL.Image.Resampling.NEAREST`, paired with a mask-survival guard (trying `-requested_angle`, then `0.0` if a non-empty defect mask would rotate completely out of frame).
- Record provenance (`params`, `input_defect_pixels`, `output_defect_pixels`, `output_image_sha256`, `output_mask_sha256`) in frozen `OODTransformMetadata`.
- Provide `render_ood_grid` and the `defectops ood-grid` CLI command (`make ood-grid`) to render a labeled PNG contact sheet with 1-pixel defect-mask contours for rapid visual alignment spot-checks.

### Consequences

- OOD robustness benchmarks are bit-exact for fixed `(seed, sample_id)` and independent of execution order.
- Defective evaluation samples never silently degrade into empty ground-truth masks under rotation.
- Engineers can visually inspect all 6 corruptions across `S1`/`S2` with a single command (`make ood-grid`) without requiring PyTorch.

---

## ADR-009: ResNet-18 PatchCore Baseline (`models/baseline.py`)

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option A (`confidence=0.5497`, `P(A)=0.7748` vs `P(B)=0.2252`); `clm_verify` confirmed baseline integrity (`VERIFIED`, `probability_true=0.9079`, `confidence=0.8158`).

### Context

Phase P2 requires a fast, deterministic, normal-only anomaly detection baseline that produces both image-level anomaly scores and dense pixel-level anomaly maps without gradient training. At the same time, the baseline must act as an honest reference ruler so that architectural improvements in Phase P3 (such as SAHI high-resolution tiling for microscopic PCB defects) are measured against a realistic non-tiled baseline rather than an artificially tuned heuristic.

### Decision

Implement `ResNet18PatchCore` in `defectops.models.baseline` using multi-scale spatial features extracted from ResNet-18 `layer2` and `layer3`:

- Align `layer3` features to `layer2` spatial resolution via bilinear interpolation, concatenate along channels, apply local neighborhood smoothing with `avg_pool2d(kernel_size=3, stride=1, padding=1)`, and L2-normalize patch descriptors.
- Subsample the normal training patch memory bank via deterministic greedy k-center coreset selection (`10%` retention ratio).
- Score test patches using `k=3` nearest-neighbor Euclidean distance against the coreset memory bank, upsample the resulting patch-distance grid to `(H, W)` for the dense anomaly map, and aggregate the image anomaly score from the top-k spatial map activations.
- Keep the baseline un-hacked (`clm_verify`: `VERIFIED`, `probability_true=0.9079`, `confidence=0.8158`) even where stride-8/16 downsampling loses `3x3` microscopic `pcb_micro` defects, preserving the exact failure mode Phase P3 `SAHI` tiling is designed to solve.

### Consequences

- Baseline fitting and inference run deterministically on CPU or CUDA with zero fine-tuning loops and lazy PyTorch imports (`import defectops.models` stays torch-free).
- `pcb_micro` microscopic-defect sensitivity remains an honest, un-gamed benchmark floor for measuring Phase P3 `SAHI` gains.

---

## ADR-010: Validation-Only Isotonic PAVA Calibration & `<=5% FPR` Thresholds (`eval/calibrate.py`)

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option B (`confidence=0.9536`, `P(B)=0.9768` vs `P(A)=0.0232`).

### Context

Raw PatchCore nearest-neighbor distances are unbounded, scale-dependent across categories, and not directly interpretable as defect probabilities. Fitting calibration curves or operating thresholds on `train` (normal-only) or `test` (held-out evaluation) introduces severe data leakage and invalidates Expected Calibration Error (ECE) and operating-point recall claims.

### Decision

Implement `IsotonicCalibrator` and `fit_calibrator` in `defectops.eval.calibrate` using a pure-NumPy weighted Pool Adjacent Violators Algorithm (PAVA) for monotone isotonic regression:

- Strictly restrict calibration inputs to `cal` and `val` splits; raise `CalibrationLeakageError` immediately if any record comes from `train`, `test`, or any unrecognized split.
- Map raw anomaly scores monotonically into calibrated probabilities in `[0, 1]` using piecewise-constant/interpolated PAVA steps without adding external ML dependencies (such as `scikit-learn`) to core installs.
- Select the operating threshold strictly on `cal`/`val` normal samples to enforce `FPR <= 0.05` (`Recall@5%FPR` operating point).

### Consequences

- Core calibration remains pure-NumPy, fast, deterministic, and completely torch-free.
- Leakage of `train` or `test` records into calibration fails closed with `CalibrationLeakageError`.
- Calibrated probabilities support direct ECE measurement and predictable false-alarm budgets (`<= 5%` FPR) on held-out evaluation splits.

---

## ADR-011: Pre-Registered External Evaluation Gates (`eval/run.py`)

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option B (`confidence=0.8385`, `P(B)=0.9193` vs `P(A)=0.0807`) for `PRODUCTION_BENCHMARK_THRESHOLDS`; `clm_verify` grounded `OFFLINE_CI_BASELINE_THRESHOLDS` (`VERIFIED`, `probability_true=0.5765`).

### Context

Without pre-registered numeric acceptance gates and negative controls, model quality regressions, silent heatmap degradation, or uncalibrated probability outputs can slip through CI undetected. Furthermore, offline CI runs execute `pretrained=False` random-weight ResNet-18 backbones on small procedural fixtures without downloading external weights, requiring an explicit distinction between offline CI regression gates and full production benchmark gates.

### Decision

Pre-register two immutable `GateThresholds` profiles in `defectops.eval.run` alongside three mutation-precondition negative controls (`run_negative_gate_controls` / `defectops gate-negative`):

1. **`PRODUCTION_BENCHMARK_THRESHOLDS`** (pretrained / real benchmark targets, `clm_decide` Option B):
   - Clean Image AUROC `>= 0.90`
   - Clean Pixel AUPRO `>= 0.75`
   - Clean `Recall@5%FPR` `>= 0.75`
   - Clean ECE `<= 0.20`
   - S1 OOD Image AUROC `>= 0.80` (`ood_s1_compound` gate regime)
   - Phase P3 Teacher promotion margins over the P2 baseline: `+0.02` Clean Image AUROC, `+0.03` Pixel AUPRO, and `+0.05` PCB `Recall@5%FPR`.
   - Phase P4 Student INT8 Pareto targets: `>= 97%` FP32 metric retention, `>= 2.5x` inference speedup, and `<= 0.03` micro-defect recall drop.
2. **`OFFLINE_CI_BASELINE_THRESHOLDS`** (strictly grounded on `val` for offline `pretrained=False` random-weight CI checks before touching held-out `test`, `clm_verify` `VERIFIED`, `probability_true=0.5765`):
   - Clean Image AUROC `>= 0.75`
   - Clean Pixel AUPRO `>= 0.55`
   - Clean `Recall@5%FPR` `>= 0.60`
   - Clean ECE `<= 0.25`
   - S1 OOD Image AUROC `>= 0.52`
3. **Negative Gate Controls (`inverted_scores`, `zeroed_heatmaps`, `overconfident_uncalibrated`):** verify both that each sabotage mutation materially degrades the targeted metric (`precondition_passed`) and that `evaluate_gate` rejects the degraded run on the corresponding check (`gate_rejected`).

### Consequences

- `defectops eval` and `defectops gate-negative` return non-zero exit status (`1`) whenever a gate check or negative control fails, making quality enforcement actionable in CI.
- Held-out `test` splits remain untouched during threshold calibration and offline CI validation on `val`.
- Future Phase P3 Teacher and Phase P4 Student models are judged against pre-registered numeric promotion bars rather than ad-hoc post-hoc thresholds.

---

## ADR-012: DINOv2 Backbone Variant (`models/dinov2_head.py`)

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option A (`confidence=0.9835`, `P(A)=0.9918` vs `P(B)=0.0082`).

### Context

Phase P3 requires a stronger visual representation than the Phase P2 ResNet-18 PatchCore baseline while staying well within the hard `<= 250` CU Colab training budget, supporting dense spatial localization of small industrial surface defects, and remaining 100% testable in offline CI without downloading external model weights.

### Decision

Adopt a frozen `DINOv2 ViT-S/14` backbone (`dinov2_vits14`, ~21M parameters, 384-dim patch tokens, patch size 14) paired with a trainable multi-scale FPN anomaly adapter head (`MultiScaleAnomalyAdapter` inside `DINOv2AnomalyNet` / `DINOv2DefectPredictor`), plus a deterministic `offline_tiny_vit` backend matching DINOv2's `get_intermediate_layers(x, n=2, reshape=True)` contract:

- Keep backbone parameters frozen (`requires_grad=False`) and locked in `eval()` mode even when `DINOv2AnomalyNet.train(True)` is called.
- Fuse the last two intermediate patch-token feature maps through 1x1 projections, a residual 3x3 refinement block, a progressive upsampling mask decoder `(B, 1, H, W)`, and a max/top-k/avg pooled image-level anomaly head `(B, 1)`.
- Save and load checkpoints with adapter weights and config JSON only (`save_checkpoint` / `load_checkpoint`) via atomic writes and `torch.load(..., weights_only=True)`.
- Keep `import defectops.models` strictly torch-free by lazy-loading all DINOv2 symbols via `__getattr__`.

### Consequences

- Training updates only the compact adapter head, reducing GPU memory footprint and Colab CU consumption while preserving pretrained self-supervised patch semantics.
- Offline CI runs execute full end-to-end forward, backward, checkpoint, and CLI tests deterministically via `offline_tiny_vit` with zero network access.
- Checkpoints stay small, auditable via SHA-256, and safe to load without arbitrary pickle execution.

---

## ADR-013: High-Resolution Overlapping Tiling (`SAHI`, `models/tiling.py`)

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option A (`confidence=0.9874`, `P(A)=0.9937` vs `P(B)=0.0063`).

### Context

Downscaling high-resolution industrial inspection frames directly to a single `224x224` network input attenuates or erases `3x3`-pixel microscopic PCB defects — the exact failure mode documented against the Phase P2 baseline in ADR-009. Meanwhile, tiling logic must also run in future lightweight ONNX/CPU serving environments without importing PyTorch.

### Decision

Implement SAHI-style overlapping sliding-window tiling and feather stitching in pure NumPy + Pydantic (`defectops.models.tiling`):

- Compute deterministic row-major `TileBox` grids (`compute_tile_grid`, `slice_image_tiles`) with configurable `tile_size` (default `224`), default `25%` overlap (`overlap_ratio=0.25`), and flush boundary clamping so every image pixel is covered without out-of-bounds padding artifacts.
- Blend overlapping tile anomaly maps (`stitch_tile_maps`) using a raised-cosine interior feather mask (`make_feather_weight`, clamped to `[1e-3, 1.0]`) that tapers smoothly across interior overlap margins while preserving weight `1.0` on outer image borders so edge defects are never attenuated.
- Wrap any `DefectPredictor` in `TiledDefectPredictor` (`TilingConfig`) with optional full-image global context fusion supporting `"max"` (default) and `"weighted"` (`global_weight`) modes.
- Export all tiling primitives eagerly from `defectops.models` with zero PyTorch dependency.

### Consequences

- Microscopic surface defects retain native pixel resolution inside overlapping tiles while global-plus-tiled fusion preserves macro-defect context.
- Interior tile seam artifacts are suppressed without losing sensitivity along outer frame boundaries.
- Tiling and stitching reuse the exact same pure-NumPy implementation across PyTorch evaluation and future ONNX Runtime serving.

---

## ADR-014: P3 Training Objective & 1-Epoch CU Pre-Flight Guard (`train/runner.py`, `notebooks/colab_train_dinov2.ipynb`)

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option A (`confidence=0.7611`, `P(A)=0.8806` vs `P(B)=0.1194`).

### Context

Industrial anomaly datasets provide normal-only `train` splits (ADR-007), while pixel-level defect regions occupy a tiny fraction of each image. Training a pixel decoder with naive unweighted BCE collapses toward all-background predictions, and running unguarded multi-epoch Colab GPU loops risks breaching the `<= 250` CU Phase P3 cap (ADR-003).

### Decision

Implement the Phase P3 training runner in `defectops.train.runner` and expose it through `defectops train` and the thin Colab notebook `notebooks/colab_train_dinov2.ipynb`:

- Train strictly on normal-only training images paired with deterministic per-epoch online synthetic defect augmentations (`synthesize_training_anomaly`: bright/dark microscopic patches, hairline line strokes, and shifted local cut-paste patches) seeded via isolated `PCG64` RNGs.
- Optimize the composite `compute_anomaly_loss` objective combining Focal pixel BCE (`focal_gamma=2.0`), soft Dice loss, hard-negative top-k background pixel mining (`hard_negative_ratio=0.15`), and image-level BCE.
- Enforce a mandatory Epoch-1 CU pre-flight check via `estimate_from_smoke(..., phase_cap_cu=config.budget.p3_cap_cu, enforce=True)` before Epoch 2 begins, raising `BudgetExceededError` if projected full-run CU exceeds the `<= 250` CU Phase P3 cap (or stopping cleanly after Epoch 1 when `--preflight-only` is set).
- Persist adapter checkpoints (`weights_only=True`-safe) and `TrainRunSummary` JSON telemetry atomically via temp-file + `os.replace`, while keeping `import defectops.train` strictly torch-free via lazy `__getattr__` exports.

### Consequences

- Training preserves strict train-only-normal split hygiene with zero test or validation leakage.
- Hard-negative background mining and Focal + Dice terms keep pixel localization sharp on tiny defects without inflating false alarms on normal backgrounds.
- Cloud GPU training fails closed after a single measured epoch if projected CU exceeds the `<= 250` CU Phase P3 cap.

---

## ADR-015: Compact Student Model Family (`models/distill.py`)

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option C (`confidence=0.9952`, `P(C)=0.9968`).

### Context

Phase P3 delivers a high-accuracy frozen DINOv2 ViT-S/14 + SAHI teacher, which is well suited for offline inspection and knowledge distillation but heavier than required for low-latency CPU and edge ONNX Runtime serving. Phase P4 requires a compact, deterministic student architecture that exports cleanly to static ONNX opset 17, quantizes reliably under static QDQ INT8 PTQ without unsupported transformer operators, and trains within the hard `<= 100` CU Phase P4 cap.

### Decision

Implement a MobileNetV4-style Universal Inverted Bottleneck (UIB) CNN encoder-decoder (`StudentDefectNet` built from `InvertedBottleneckBlock` and wrapped by `StudentDefectPredictor`) in `defectops.models.distill`:

- Restrict every layer to static ONNX opset-17 and QDQ-INT8-safe operators (`Conv2d`, `BatchNorm2d`, `ReLU`, depthwise 3x3 convolutions, bilinear `interpolate`, `AdaptiveAvgPool2d`, `amax`, `Linear`) with dual outputs `(image_logits[B, 1], mask_logits[B, 1, H, W])`.
- Distill from the Phase P3 teacher using `compute_distillation_loss` and `run_distillation`, combining temperature-scaled image-logit KD, spatial-heatmap KD, and supervised BCE + Dice loss on normal-only training splits with deterministic online synthetic defect augmentations.
- Enforce the mandatory Epoch-1 CU pre-flight check against the hard `<= 100` CU Phase P4 cap (`config.budget.p4_cap_cu`) before Epoch 2 starts, persist atomic `weights_only=True`-safe checkpoints, and lazy-load all distillation symbols from `defectops.models` via `__getattr__` so `import defectops.models` remains strictly torch-free.

### Consequences

- Student models stay compact, deterministic, and directly exportable to ONNX opset 17 with zero custom ops or dynamic transformer control flow.
- Both image-level anomaly scoring and dense pixel-level defect localization transfer from the DINOv2 teacher under the `<= 100` CU Phase P4 budget.

---

## ADR-016: ONNX Export, FP16 Packing & `cal`-Only Static QDQ INT8 PTQ (`export/onnx_export.py`, `export/quantize.py`)

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_verify`) returned **`VERIFIED`** (`probability_true=0.9763`, `confidence=0.9526`).

### Context

Production inference in Phase P5+ must execute without importing PyTorch while guaranteeing that exported ONNX graphs match PyTorch outputs, FP16 artifacts execute cleanly on both CPU and GPU ORT providers, and INT8 Post-Training Quantization (PTQ) neither leaks held-out evaluation splits nor silently degrades microscopic defect recall.

### Decision

Implement the PyTorch-free ONNX export, serving predictor, and quantization pipeline in `defectops.export.onnx_export` and `defectops.export.quantize`:

- Provide a strictly PyTorch-free `OnnxDefectPredictor` backed by ONNX Runtime with optional SHA-256 verification and `DefectPredictor` protocol compliance.
- Export FP32 models to ONNX opset 17 (`export_model_to_onnx`) with mandatory atomic writes, `onnx.checker.check_model`, and strict PyTorch-vs-ONNX numerical parity verification (`atol=1e-4`, raising `OnnxParityError` on divergence).
- Convert FP32 graphs to weight-packed FP16 (`convert_onnx_to_fp16`) using IEEE `FLOAT16` initializers cast at graph boundaries so FP32 graph I/O remains `CPUExecutionProvider`-safe.
- Perform static QDQ INT8 PTQ (`quantize_onnx_int8_static`) calibrated strictly on `split == "cal"` records (`QuantizationCalSample`), failing closed with `CalibrationLeakageError` if `cal_samples` is empty or contains any non-`cal` split.
- Enforce automated small-defect collapse auditing via `verify_int8_no_collapse`, requiring `auroc_retention >= 0.97` and `micro_recall_drop <= 0.03` (raising `QuantizationCollapseError` on violation) and setting `needs_qat = True` whenever `auroc_retention < 0.98`.

### Consequences

- `import defectops.export` and ONNX Runtime inference run completely free of `torch` and `torchvision`.
- Split leakage into INT8 PTQ calibration and silent quantization collapse on microscopic defects fail closed automatically in code and CI.

---

## ADR-017: Hardware-Tagged Pareto Benchmarker (`eval/benchmark.py`)

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option A (`confidence=0.9381`, `P(A)=0.9691`).

### Context

Latency and memory claims for FP32, FP16, and INT8 ONNX models are meaningless unless measured with explicit warmup, repeatable timed passes, process memory tracking, artifact content digests, and explicit host hardware provenance.

### Decision

Implement a PyTorch-free hardware-tagged Pareto benchmarker in `defectops.eval.benchmark` (`BenchmarkConfig`, `VariantBenchmarkRow`, `ParetoBenchmarkReport`, `detect_hardware_tag`, `benchmark_onnx_variant`, `run_onnx_benchmark`, `run_fixture_pareto_benchmark`, `format_benchmark_markdown`) exposed through `defectops.eval` and `defectops bench` (`make bench`):

- Execute explicit unmeasured warmup passes (`warmup_runs`) followed by `N` timed inference runs (`timed_runs`) per variant across `student_fp32`, `student_fp16`, and `student_int8`.
- Record `p50_ms`, `p95_ms`, `fps`, `model_size_mb`, `peak_rss_mb` (OS-native working set / `rusage` with `tracemalloc` fallback), `onnx_sha256`, and pure-stdlib `hardware_tag` (`<OS>-<Arch>-<Accelerator>`) in frozen Pydantic v2 report schemas.
- Emit machine-readable JSON (`--json`) or GitHub-flavored Markdown tables (`format_benchmark_markdown`) while keeping `import defectops.eval` strictly torch-free.

### Consequences

- Every benchmark table is tied to exact ONNX SHA-256 digests and hardware provenance, preventing apples-to-oranges comparisons across CPU and GPU hosts.
- `make bench` and `defectops bench` provide one-command reproducible FP32 vs FP16 vs INT8 Pareto telemetry locally and in Colab.

---

## ADR-018: FastAPI + ONNX Runtime CPU Serving & Zero-CDN `/masterui` Workbench (`serve.py`, `static/index.html`)

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option A (`confidence=0.4225`, `P(A)=0.7112` vs `P(B)=0.2888`).

### Context

Phase P5 requires a production-ready inference service and operator inspection console that executes exported `student_fp32`, `student_fp16`, and `student_int8` ONNX models on CPU without importing PyTorch, exposes Prometheus telemetry and hot-reloadable artifact manifests, rejects malformed or abusive uploads fail-closed, and deploys identically across local Uvicorn, Docker containers, and HuggingFace Spaces without external CDN dependencies.

### Decision

Implement a single-process, PyTorch-free FastAPI + ONNX Runtime CPU service in `defectops.serve` paired with a self-contained zero-CDN `/masterui` Operate inspection workbench packaged at `src/defectops/static/index.html`:

- Expose `GET /` (zero-CDN `/masterui` workbench HTML), `GET /health`, `GET /ready`, `GET /metrics`, `GET /eval`, `GET /samples`, `POST /inspect`, and `POST /reload`.
- Pin ONNX filenames, SHA-256 digests, `cal`-only isotonic calibration parameters, and Pareto benchmark telemetry inside a verified `serve_manifest.json` (`ServeManifest`), executing a dummy-tensor self-check per variant before marking the service ready.
- Harden `POST /inspect` with a streaming 10 MB upload cap (`max_upload_bytes`), PNG/JPEG/WEBP magic-byte validation, Pillow pixel-count decompression-bomb checks (`max_image_pixels`), calibrated confidence + connected-component defect bounding boxes, PNG heatmap overlay generation, and input quality warnings.
- Gate `POST /reload` behind `DEFECTOPS_RELOAD_TOKEN` (fail-closed `503` when unset) using constant-time `hmac.compare_digest` verification via `Authorization: Bearer <token>` or `X-Reload-Token`, keeping live state atomic on rejected reloads.
- Bound Prometheus metric label cardinality strictly to manifest-loaded model variants and fixed outcomes (`normal`, `defect`) across `defectops_inspections_total`, `defectops_defect_rate`, `defectops_inspection_latency_seconds`, and `defectops_eval_metric`.
- Keep `import defectops.serve` and `import defectops.cli` strictly PyTorch-free, lazy-importing PyTorch only inside `prepare_default_serve_artifacts` when bootstrapping default demo artifacts (`--auto-prepare` / `--prepare-only`).

### Consequences

- A single lightweight process serves both the machine API and the `/masterui` optical inspection workbench identically on local Uvicorn, Docker, and HuggingFace Spaces with zero CDN calls and zero PyTorch runtime dependency.
- Tampered ONNX files, unauthenticated reload attempts, oversized uploads, decompression bombs, and non-image payloads fail closed without poisoning live inference state or Prometheus cardinality.
- Operators and engineers can start a full local inspection loop in one command via `make serve` (`defectops serve --auto-prepare`).

---

## ADR-019: 3-Stage Digest-Pinned Non-Root Container & Hash-Pinned `requirements.lock` (`Dockerfile`, `.dockerignore`, `requirements.lock`)

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option A (`confidence=0.9575`, `P(A)=0.9788` vs `P(B)=0.0212`).

### Context

Containerizing the Phase P5 serving layer requires shipping a reproducible, small, PyTorch-free ONNX Runtime CPU image without committing binary `.onnx` files to git, without shipping build tools or PyTorch into the runtime image, and without running the container process as `root`.

### Decision

Package the service with a 3-stage `Dockerfile`, a strict `.dockerignore`, and a hash-pinned PyTorch-free `requirements.lock`:

- **`serve-builder` stage:** Install the PyTorch-free serving dependency closure into `/opt/venv` using `pip install --require-hashes --no-deps -r requirements.lock`, then install `defectops` without re-resolving transitive dependencies. Before the stage ends, remove `pip`, `setuptools`, and `wheel` from `/opt/venv` so no package-installer or build tooling is copied into the runtime image.
- **`artifact-builder` stage (ephemeral):** Run `defectops serve --prepare-only` to generate seeded, reproducible FP32/FP16/INT8 ONNX artifacts and `serve_manifest.json` into `/artifacts/serve` during the image build, discarding PyTorch and export-only dependencies when the stage ends. The stage pins `onnx` and constrains `.[export,serve]` against `requirements.lock` so its dependency versions cannot skew from those installed in `serve-builder`.
- **`runtime` stage:** Start from a digest-pinned `python:3.10-slim` base image, create and run as non-root `UID 10001:10001`, copy only the already-stripped `/opt/venv` (from `serve-builder`, without `pip`, `setuptools`, or `wheel`) and `/artifacts/serve` as root-owned, read-only directories that the unprivileged `USER 10001:10001` can read and execute but not modify, and launch `defectops serve` with automatic startup SHA-256 verification against `serve_manifest.json`.
- **Build context hygiene:** Exclude `.git`, `.venv`, local caches, datasets, and temporary artifacts via `.dockerignore`.

### Consequences

- Git stays 100% free of binary ONNX files while `make docker` (`docker build -t defectops:local .`) produces a self-contained runnable image.
- The final runtime image contains zero PyTorch packages, runs as unprivileged `UID 10001:10001`, pins base-image digests and wheel SHA-256 hashes, and verifies ONNX integrity automatically on startup.

---

## ADR-020: Four-Job SHA-Pinned CI Gate & Deliberate Failing-Gate PR (`.github/workflows/ci.yml`)

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option A (`confidence=0.7268`, `P(A)=0.8634` vs `P(B)=0.1366`).

### Context

A single monolithic CI job blurs code-quality failures (lint, types, unit tests) with model-quality evaluation gate failures, making it hard to demonstrate that pre-registered metric gates independently block regressions even when code checks pass. CI workflows must also minimize supply-chain exposure.

### Decision

Implement `.github/workflows/ci.yml` on `ubuntu-latest` with least-privilege permissions (`contents: read`), third-party GitHub Actions pinned to full commit SHAs, and four independent jobs:

- **`check`:** Runs linting (`ruff`), static typing (`mypy`), unit tests with coverage (`pytest`), and fixture manifest integrity checks.
- **`eval-gate`:** Runs the zero-leakage PatchCore evaluation suite (`defectops eval`), exiting non-zero if any pre-registered Clean or OOD metric gate fails.
- **`gate-negative`:** Runs the mutation-precondition negative controls (`defectops gate-negative`) to verify that degraded runs cannot pass the gate.
- **`docker-smoke`:** Builds `defectops:local`, confirms the runtime container executes as non-root `UID 10001` without PyTorch installed, and probes live HTTP endpoints.

Separating these four jobs is designed to let a deliberate Failing-Gate PR on branch `demo/failing-eval-gate`, to be opened once `main` CI is active, display green `check` alongside red `eval-gate` directly in GitHub PR Checks. That PR does not exist yet.

### Consequences

- Every pull request enforces code quality, model evaluation gates, negative gate controls, and container runtime invariants independently under `contents: read` and SHA-pinned actions.
- Once the planned `demo/failing-eval-gate` PR is opened against an active `main` CI, PR Checks are expected to separate green `check` from red `eval-gate`, providing concrete proof that the evaluation gate blocks model regressions.
