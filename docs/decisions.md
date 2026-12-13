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
