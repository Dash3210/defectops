# DefectOps

[![CI](https://github.com/Dash3210/defectops/actions/workflows/ci.yml/badge.svg)](https://github.com/Dash3210/defectops/actions/workflows/ci.yml)

Industrial surface-defect anomaly detection on MVTec AD and VisA, with a PyTorch-free ONNX CPU inference service.
Every claim ships with a pre-registered gate, a negative control that proves the gate can fail, and a logged failure analysis.

## Start here

- **Report:** [GitHub Pages report](https://Dash3210.github.io/defectops/) (static, zero-CDN, source in `docs/index.html`). The URL resolves once Pages is enabled on `docs/` or a `gh-pages` branch.
- **Failing gate, live:** [PR #1](https://github.com/Dash3210/defectops/pull/1) deliberately breaks the evaluation. `Check`, `Gate Negative Controls`, and `Docker Smoke` are green. `Eval Gate` is red.
- **Model card:** [MODEL_CARD.md](MODEL_CARD.md).
- **Failure log:** [docs/failures.md](docs/failures.md). It lists the 50 worst real-data failures out of 627 total.
- **Design record:** [docs/decisions.md](docs/decisions.md) (`ADR-001`–`ADR-020`).

## Results on real held-out data

Source: `artifacts/colab_p3_p4/real_eval.json`, produced on Google Colab with an NVIDIA L4. Logged P3 training cost totaled `0.0777` Compute Units (CUs) (`0.0032` CU for the 1-epoch pre-flight smoke plus `0.0745` CU for 6-category training) against the `350.0` CU combined P3 + P4 budget; evaluation CU was not separately metered.

- **Data:** 4 MVTec AD categories (`metal_nut`, `capsule`, `cable`, `tile`) and 2 VisA categories (`pcb1`, `pcb2`).
- **Protocol:** `cal` and `test` splits are disjoint. Calibration and thresholds use `cal` only. Each category has `n = 46–56` test images, so one image moves recall by 2–4 points. Treat differences under about 0.05 as noise.
- **Models:** `patch adapter` is the frozen DINOv2 ViT-S/14 plus multi-scale adapter. `tiled SAHI` is the same model over overlapping tiles.
- **Regimes:** `Clean`, `S1` (compound OOD corruption, mild tier), and `S2` (same compound corruption, harsh tier). Corruption recipes live in `ood-grid` and `docs/decisions.md`.

Headline numbers: `metal_nut` tiled SAHI reaches clean pixel AUPRO `0.9749`. `pcb2` tiled SAHI is the weakest clean AUPRO at `0.5006`. Across all 36 category × model × regime runs there are `627` misclassified test images.

### Image AUROC and pixel AUPRO

| Dataset | Category | n cal / test | Model | Clean AUROC | Clean AUPRO | S1 AUROC | S1 AUPRO | S2 AUROC | S2 AUPRO |
|---|---|---|---|---|---|---|---|---|---|
| MVTec AD | `metal_nut` | 11 / 46 | patch adapter | 1.0000 | 0.9695 | 0.9722 | 0.9130 | 0.8274 | 0.6779 |
| MVTec AD | `metal_nut` | 11 / 46 | tiled SAHI | 1.0000 | 0.9749 | 0.9702 | 0.9425 | 0.8155 | 0.6892 |
| MVTec AD | `capsule` | 11 / 47 | patch adapter | 0.7462 | 0.7403 | 0.4981 | 0.5430 | 0.5526 | 0.0629 |
| MVTec AD | `capsule` | 11 / 47 | tiled SAHI | 0.6466 | 0.8033 | 0.4643 | 0.6875 | 0.3816 | 0.1710 |
| MVTec AD | `cable` | 14 / 56 | patch adapter | 0.8291 | 0.4967 | 0.5727 | 0.5085 | 0.4554 | 0.1925 |
| MVTec AD | `cable` | 14 / 56 | tiled SAHI | 0.7832 | 0.5111 | 0.6084 | 0.5462 | 0.5153 | 0.2632 |
| MVTec AD | `tile` | 13 / 55 | patch adapter | 1.0000 | 0.9666 | 0.9907 | 0.9257 | 0.7526 | 0.3150 |
| MVTec AD | `tile` | 13 / 55 | tiled SAHI | 1.0000 | 0.9733 | 0.9828 | 0.9503 | 0.6614 | 0.3226 |
| VisA | `pcb1` | 14 / 56 | patch adapter | 0.8699 | 0.8838 | 0.8839 | 0.9263 | 0.5599 | 0.0064 |
| VisA | `pcb1` | 14 / 56 | tiled SAHI | 0.8559 | 0.8792 | 0.8533 | 0.9242 | 0.3916 | 0.3329 |
| VisA | `pcb2` | 14 / 56 | patch adapter | 0.6339 | 0.3182 | 0.6327 | 0.2808 | 0.6199 | 0.1607 |
| VisA | `pcb2` | 14 / 56 | tiled SAHI | 0.6709 | 0.5006 | 0.6441 | 0.3721 | 0.6097 | 0.2602 |

### Recall at 5% FPR and ECE

| Dataset | Category | n cal / test | Model | Clean R@5%FPR | Clean ECE | S1 R@5%FPR | S1 ECE | S2 R@5%FPR | S2 ECE |
|---|---|---|---|---|---|---|---|---|---|
| MVTec AD | `metal_nut` | 11 / 46 | patch adapter | 1.0000 | 0.0372 | 0.8571 | 0.1063 | 0.3571 | 0.2047 |
| MVTec AD | `metal_nut` | 11 / 46 | tiled SAHI | 1.0000 | 0.0293 | 0.9286 | 0.0741 | 0.2143 | 0.1971 |
| MVTec AD | `capsule` | 11 / 47 | patch adapter | 0.2857 | 0.0909 | 0.0714 | 0.2974 | 0.0000 | 0.4043 |
| MVTec AD | `capsule` | 11 / 47 | tiled SAHI | 0.2500 | 0.2259 | 0.1786 | 0.4030 | 0.0000 | 0.4043 |
| MVTec AD | `cable` | 14 / 56 | patch adapter | 0.5714 | 0.2419 | 0.3214 | 0.3959 | 0.0357 | 0.5000 |
| MVTec AD | `cable` | 14 / 56 | tiled SAHI | 0.5000 | 0.2835 | 0.3214 | 0.3670 | 0.0357 | 0.5000 |
| MVTec AD | `tile` | 13 / 55 | patch adapter | 1.0000 | 0.0000 | 0.9643 | 0.0532 | 0.3571 | 0.4909 |
| MVTec AD | `tile` | 13 / 55 | tiled SAHI | 1.0000 | 0.0000 | 0.9643 | 0.0577 | 0.2143 | 0.4909 |
| VisA | `pcb1` | 14 / 56 | patch adapter | 0.2143 | 0.0797 | 0.3929 | 0.2801 | 0.0357 | 0.5000 |
| VisA | `pcb1` | 14 / 56 | tiled SAHI | 0.4286 | 0.2227 | 0.4286 | 0.3402 | 0.0357 | 0.5000 |
| VisA | `pcb2` | 14 / 56 | patch adapter | 0.1429 | 0.2918 | 0.0357 | 0.1943 | 0.0000 | 0.3333 |
| VisA | `pcb2` | 14 / 56 | tiled SAHI | 0.1786 | 0.2270 | 0.1429 | 0.2708 | 0.0357 | 0.5000 |

Reading the tables:

- `metal_nut` and `tile` are solved on clean data (image AUROC `1.0000`) and degrade gracefully under `S1`.
- `capsule`, `cable`, and `pcb2` are weak even on clean data. Tiling helps pixel AUPRO on `capsule` but hurts image AUROC (`0.7462` to `0.6466`).
- `S2` collapses calibration: `capsule`, `cable`, `tile`, and `pcb1` sit at ECE `0.40`–`0.50` and most runs flag every test image as defective (FPR `1.0`, F1 `0.6667`–`0.7467`). Calibrating on clean `cal` data does not transfer to harsh corruption.
- `pcb2` clean `defect_f1` is `0.0` for the patch adapter: the calibrated threshold (`0.8333`) never fires on the test split.

## ONNX FP32 / FP16 / INT8 Pareto

Source: `artifacts/colab_p3_p4/p3_p4_summary.json`. Hardware tag `Linux-x86_64-CPU` (Colab host CPU, ONNX Runtime), input `224x224`, `5` warmup runs and `30` timed runs per variant.

| Variant | Size (MB) | p50 (ms) | p95 (ms) | Throughput (FPS) | Peak RSS (MB) |
|---|---|---|---|---|---|
| FP32 | 0.223 | 6.531 | 6.664 | 153.01 | 2549.2 |
| FP16 | 0.123 | 6.435 | 6.603 | 155.13 | 2549.2 |
| INT8 (static QDQ, `cal`-only) | 0.115 | 6.213 | 6.359 | 160.93 | 2549.2 |

Caveats:

- **The student was distilled on a 4-sample `metal_nut` smoke run (`distill_cu = 0.0`).** These rows measure size and latency of the compact UIB student graph. They say nothing about its detection accuracy. Do not compare them with the teacher table above.
- **`peak_rss_mb` is one Colab process high-water mark** (`2549.2`), shared by all three variants because they ran in the same process. It is dominated by the earlier PyTorch/DINOv2 work, not by ONNX Runtime serving. Measure the container for a serving RSS figure.
- FP16 and INT8 save size (`0.123` MB and `0.115` MB vs `0.223` MB) but latency gains are small (p50 `6.435` and `6.213` ms vs `6.531` ms), because the graph is tiny and overhead-bound on this CPU.

## Offline synthetic CI baseline

`make eval` runs the ResNet-18 PatchCore baseline on procedural synthetic fixtures with no downloads: clean `AUROC=0.8611`, `AUPRO=0.6870`, `R@5%FPR=0.8333`, `ECE=0.1661`, and `S1 AUROC=0.5556`.
These numbers exist to gate regressions in CI. They are a different model on different data and are not comparable with the MVTec AD and VisA results above.

## Phase Status

| Phase | Scope | Status |
|-------|-------|--------|
| **P0** | Repository scaffold, procedural fixtures & manifest verification, config/budget schemas, 1-epoch PyTorch smoke check | Shipped |
| **P1** | Verified dataset ingestion (`fetch`), zero-leakage dataset splitting (`split`), and deterministic OOD corruption suite (`ood-grid`) | Shipped |
| **P2** | ResNet-18 PatchCore baseline, split-isolated isotonic calibration, evaluation suite (`eval`), and negative-gate verification (`gate-negative`) | Shipped |
| **P3** | Frozen DINOv2 ViT-S/14 + multi-scale anomaly adapter, pure-NumPy SAHI tiling, CU-guarded training runner (`train`), and Colab notebook (`notebooks/colab_train_dinov2.ipynb`) under `<= 250` CU cap | Shipped. Real MVTec AD + VisA evaluation on Colab L4 recorded above |
| **P4** | MobileNetV4-style UIB student distillation (`models/distill.py`), parity-verified ONNX FP32/FP16/`cal`-only static QDQ INT8 export (`export`), hardware-tagged Pareto benchmarking (`bench`), and Colab notebook (`notebooks/colab_distill_quantize.ipynb`) under `<= 100` CU cap | Shipped. Student distilled on a 4-sample smoke run only; Pareto table measures size and latency |
| **P5** | PyTorch-free FastAPI + ONNX Runtime CPU inference service, Prometheus metrics, token-gated hot reload, and zero-CDN `/masterui` inspection workbench (`serve`) | Shipped |
| **P6** | 3-stage digest-pinned non-root ONNX CPU container (`docker`), hash-pinned `requirements.lock`, and 4-job SHA-pinned GitHub Actions CI gate (`.github/workflows/ci.yml`), plus live Failing-Gate [PR #1](https://github.com/Dash3210/defectops/pull/1) | Shipped |
| **P7** | Release package: this README, [MODEL_CARD.md](MODEL_CARD.md), [docs/failures.md](docs/failures.md), static report `docs/index.html`, and `tests/test_p7_docs.py` doc checks | Shipped. GitHub Pages goes live once Pages is enabled on `docs/` or `gh-pages`. HuggingFace Spaces deploy is pending the owner's HF account and token |

Not done: distilling the student on the full 6-category set, drift monitoring, and an accuracy-vs-latency Pareto for the student.

## Prerequisites

- **Python:** `>= 3.10`
- **Make:** GNU Make (tested on Windows 11 with GNU Make 4.4.1 and POSIX Linux/macOS)
- **GPU (optional):** NVIDIA CUDA GPU (for example, local RTX 3080) via `make install-cuda`
- **Docker (optional):** Docker Engine / Docker Desktop for `make docker`

## Quickstart

### 1. Install into `.venv`

Standard CPU / default PyTorch install:

```bash
make install
```

Optional custom PyTorch wheel index:

```bash
make install TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
```

Local NVIDIA CUDA install (for example, RTX 3080; defaults to `cu124`):

```bash
make install-cuda
```

To target a different CUDA wheel index:

```bash
make install-cuda TORCH_CUDA_INDEX_URL=https://download.pytorch.org/whl/cu121
```

> **Windows & Linux `make` notes**
> - On Windows (`OS=Windows_NT`), the `Makefile` defaults to `PYTHON=python` and `PY=.venv/Scripts/python.exe`.
> - On Linux/macOS, it defaults to `PYTHON=python3` and `PY=.venv/bin/python`.
> - Override either interpreter on any platform if needed, e.g. `make install PYTHON=C:/Path/To/python.exe`.

### 2. Run the Smoke Check, Data/Eval Utilities, Training, Export/Bench, Serving, and Quality Gate

Activate the virtual environment created by `make install` so `python -m defectops ...` resolves on every platform:

```bash
# Linux / macOS
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Then run the finite steps:

```bash
make smoke
make split
make ood-grid
make eval
make gate-negative
python -m defectops train --preflight-only --json
python -m defectops export --json
make bench
make check
```

`make check` runs `lint` (`ruff`), `typecheck` (`mypy`), `test` (`pytest --cov`), and `fixture-integrity`.

Finally, start the server. This command runs in the foreground until you stop it with `Ctrl+C`:

```bash
make serve
```

`make serve` starts the FastAPI + ONNX Runtime server on `http://127.0.0.1:8000` with `--auto-prepare` (bootstrapping default FP32/FP16/INT8 ONNX artifacts and `serve_manifest.json` into `artifacts/serve/` if missing).

### 3. Colab GPU Training & Distillation Notebooks (Phases P3–P4)

- **Phase P3 Teacher Training:** Open [notebooks/colab_train_dinov2.ipynb](notebooks/colab_train_dinov2.ipynb) for full 6-category `dinov2_vits14` adapter training on Google Colab (L4/T4/A100). It delegates training to `defectops.train.runner`, enforces the mandatory Epoch-1 CU pre-flight projection against the hard `<= 250` CU Phase P3 cap, tracks cumulative CU across categories, and writes atomic `weights_only=True`-safe adapter checkpoints alongside `TrainRunSummary` JSON artifacts.
- **Phase P4 Distillation, ONNX Export & INT8 Quantization:** Open [notebooks/colab_distill_quantize.ipynb](notebooks/colab_distill_quantize.ipynb) to distill the compact UIB student (`StudentDefectNet`) from the P3 DINOv2+SAHI teacher under the hard `<= 100` CU Phase P4 cap, export parity-verified FP32 ONNX artifacts, convert to FP16, run strictly `cal`-only static QDQ INT8 PTQ with `verify_int8_no_collapse` auditing, and generate the hardware-tagged Pareto latency/size/RSS benchmark table.

## Makefile Targets

| Target | Description |
|--------|-------------|
| `make help` | List available targets |
| `make install` | Create `.venv` (if missing) and install `defectops[dev,train,export,serve]` |
| `make install-cuda` | Create `.venv`, install CUDA `torch`/`torchvision`, and install `defectops[dev,train,export,serve]` |
| `make smoke` | Run 1-epoch PyTorch smoke training and emit JSON result |
| `make fetch` | Download and SHA-256-verify MVTec AD and VisA archives using pinned checksums in `src/defectops/data/manifest.json` (verifies existing archives idempotently; fails closed on unpinned custom entries) |
| `make split` | Build deterministic zero-leakage fixture splits and emit `SplitManifest` JSON |
| `make ood-grid` | Render deterministic OOD corruption contact-sheet PNG (`artifacts/eval_tmp/ood_grid.png`) |
| `make eval` | Run zero-leakage ResNet-18 PatchCore evaluation across Clean and OOD regimes with pre-registered gate verification |
| `make gate-negative` | Run the three mutation-precondition negative controls verifying that degraded runs are rejected by the gate |
| `make bench` | Export FP32/FP16/INT8 ONNX artifacts and run the hardware-tagged Pareto latency, size, and RSS benchmark |
| `make serve` | Start the PyTorch-free FastAPI + ONNX Runtime inference server and `/masterui` workbench UI (`--auto-prepare`) |
| `make test` | Run `pytest` with terminal coverage report (`>= 85%` required) |
| `make lint` | Run `ruff check src tests` |
| `make typecheck` | Run `mypy` across `src/` and `tests/` |
| `make fixture-integrity` | Verify `tests/fixtures/manifest.json` integrity |
| `make check` | Run `lint`, `typecheck`, `test`, and `fixture-integrity` |
| `make clean` | Remove cache, build, and coverage artifacts (preserves `.venv`) |
| `make docker` | Build multi-stage non-root ONNX CPU container image (`defectops:local`) |

## CLI Reference

Run via `.venv/Scripts/python.exe -m defectops` (Windows), `.venv/bin/python -m defectops` (Linux/macOS), or the installed `defectops` console script.

### Implemented in P0–P5

| Command | Description |
|---------|-------------|
| `defectops version` | Print the installed `defectops` version |
| `defectops smoke [OPTIONS]` | Run the synthetic PyTorch smoke training loop (`--epochs`, `--batch-size`, `--image-size`, `--seed`, `--device`, `--hardware`, `--json`) |
| `defectops fixtures [OPTIONS]` | Generate procedural fixtures (`--output-dir`, `--seed`, `--image-size`) or verify a manifest (`--verify`, `--manifest`) |
| `defectops fetch [OPTIONS]` | Download, verify SHA-256 checksums, and optionally extract datasets (`--manifest`, `--raw-dir`, `--dataset`, `--force`, `--extract`, `--allow-unpinned`, `--json`) |
| `defectops split [OPTIONS]` | Build deterministic zero-leakage `train/cal/val/test` splits (`--source`, `--seed`, `--image-size`, `--output`, `--json`) |
| `defectops ood-grid [OPTIONS]` | Render a labeled OOD corruption contact-sheet PNG across `S1`/`S2` (`--output`, `--seed`, `--image-size`) |
| `defectops eval [OPTIONS]` | Run zero-leakage PatchCore evaluation across Clean and OOD regimes (`--split`, `--seed`, `--image-size`, `--pretrained`, `--json`, `--output`); exits `0` on gate pass and `1` on gate failure |
| `defectops gate-negative [OPTIONS]` | Run mutation-precondition negative controls against the evaluation gate (`--split`, `--seed`, `--image-size`, `--json`); exits `0` when all controls pass and `1` otherwise |
| `defectops train [OPTIONS]` | Train the DINOv2 multi-scale anomaly adapter on normal-only splits with deterministic synthetic defects and a mandatory Epoch-1 CU pre-flight guard (`--category`, `--epochs`, `--batch-size`, `--image-size`, `--seed`, `--backbone-mode`, `--device`, `--hardware`, `--checkpoint-dir`, `--preflight-only`, `--json`) |
| `defectops export [OPTIONS]` | Export `StudentDefectNet` (fresh or via `--checkpoint`) to parity-verified ONNX opset-17 FP32, plus FP16 and strictly `cal`-calibrated static QDQ INT8 artifacts unless `--skip-quantize` is set (`--output-dir`, `--image-size`, `--seed`, `--base-channels`, `--checkpoint`, `--skip-quantize`, `--json`) |
| `defectops bench [OPTIONS]` | Export FP32/FP16/INT8 ONNX student variants and run the hardware-tagged Pareto latency, throughput, size, and peak RSS benchmark (`--output-dir`, `--warmup`, `--runs`, `--image-size`, `--seed`, `--json`) |
| `defectops serve [OPTIONS]` | Start the PyTorch-free FastAPI + ONNX Runtime CPU inference service and zero-CDN `/masterui` inspection workbench (`--host`, `--port`, `--artifacts-dir`, `--default-variant`, `--auto-prepare`, `--prepare-only`) |

## Inference Service & `/masterui` Inspection Workbench (Phase P5)

Start the service locally (auto-preparing default `student_fp32`, `student_fp16`, and `student_int8` ONNX artifacts into `artifacts/serve/` when missing):

```bash
make serve
```

Or prepare artifacts without starting Uvicorn:

```bash
defectops serve --prepare-only --artifacts-dir artifacts/serve
```

### HTTP API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | `GET` | Zero-CDN `/masterui` Operate optical inspection workbench (`src/defectops/static/index.html`) for drag-and-drop image upload, fixture sample presets, variant switching (`student_int8` / `student_fp16` / `student_fp32`), heatmap overlay opacity control, defect bounding-box inspection, and live Pareto telemetry |
| `/health` | `GET` | Liveness status (`ok` or `degraded`), package version, `cpu` device, readiness flag, default/loaded variants, and verified ONNX SHA-256 digests |
| `/ready` | `GET` | Readiness probe returning `200` with loaded variants and calibrated decision threshold, or `503` when artifacts are missing or failed verification |
| `/inspect` | `POST` | Multipart image inspection (`file` + optional `variant` form field) enforcing a 10 MB streaming upload cap, PNG/JPEG/WEBP magic-byte validation, and pixel-count decompression-bomb checks; returns `is_defect`, `anomaly_score`, `threshold`, `confidence_calibrated`, `variant`, `latency_ms`, `defect_boxes`, `heatmap_png_b64`, and `quality_warning` |
| `/eval` | `GET` | Verified Pareto benchmark summary (`eval_summary`) and its canonical `eval_sha256` digest (`503` when not ready) |
| `/samples` | `GET` | Built-in deterministic normal and defective fixture samples (`pcb_micro`, `metal_nut`, `tile_surface`) encoded as PNG base64 for one-click workbench testing |
| `/metrics` | `GET` | Prometheus text exposition (`defectops_inspections_total`, `defectops_defect_rate`, `defectops_inspection_latency_seconds`, `defectops_eval_metric`) with cardinality bounded strictly to manifest-loaded variants and `{normal, defect}` outcomes |
| `/reload` | `POST` | Atomic manifest and ONNX artifact hot-reload gated by `DEFECTOPS_RELOAD_TOKEN` |

### Hot-Reload Security (`DEFECTOPS_RELOAD_TOKEN`)

`POST /reload` is fail-closed: when `DEFECTOPS_RELOAD_TOKEN` is unset or blank, the endpoint returns `503`. Set `DEFECTOPS_RELOAD_TOKEN` in the server environment and authenticate reload requests with either `Authorization: Bearer <token>` or `X-Reload-Token: <token>` (verified with constant-time `hmac.compare_digest`). Rejected manifests or corrupted ONNX files return `422` without modifying active inference state.

## Container Packaging & CI Gate (Phase P6)

Build and run the multi-stage non-root ONNX CPU container locally:

```bash
make docker && docker run -p 8000:8000 defectops:local
```

> On Windows PowerShell 5.1, `&&` is not a valid statement separator. Use `;` instead: `make docker; docker run -p 8000:8000 defectops:local`.

Runtime guarantees:

- **Non-root execution:** Runs as unprivileged `UID 10001` (`10001:10001`) on a digest-pinned `python:3.10-slim` runtime stage.
- **PyTorch-free runtime:** Installs serving dependencies from hash-pinned `requirements.lock` (`--require-hashes --no-deps`); ONNX artifacts are generated in an ephemeral `artifact-builder` stage so git stays free of binary `.onnx` files and the final image contains no `torch` packages.
- **Startup SHA-256 verification:** On container boot, the service verifies every ONNX artifact digest against `serve_manifest.json` and runs a dummy-tensor self-check before `/ready` returns `200`.
- **Optional hot-reload token:** `POST /reload` stays fail-closed (`503`) unless `DEFECTOPS_RELOAD_TOKEN` is passed at runtime, e.g. `docker run -p 8000:8000 -e DEFECTOPS_RELOAD_TOKEN=<token> defectops:local`.

### CI Gate (`.github/workflows/ci.yml`)

GitHub Actions runs four independent SHA-pinned, least-privilege (`contents: read`) jobs on `ubuntu-latest`:

- `check`: `ruff`, `mypy`, `pytest --cov`, and fixture manifest integrity.
- `eval-gate`: zero-leakage PatchCore evaluation gate (`defectops eval`).
- `gate-negative`: mutation-precondition negative controls (`defectops gate-negative`).
- `docker-smoke`: builds `defectops:local` and checks non-root UID, PyTorch-free runtime, and live HTTP endpoints.

Separating `check` from `eval-gate` makes model-regression failures visible independently of code checks on pull requests — see the live deliberate Failing-Gate PR: [#1 (`demo/failing-eval-gate`)](https://github.com/Dash3210/defectops/pull/1) (green `check`, `gate-negative`, and `docker-smoke` alongside red `eval-gate`).

## Architecture Decisions

Key design choices — including optional PyTorch packaging, procedural SHA-256 fixture verification, frozen Pydantic v2 configs with hard Colab CU caps, cross-platform Make conventions, fail-closed dataset ingestion, zero-leakage splitting, deterministic OOD corruptions, the ResNet-18 PatchCore baseline, validation-only isotonic PAVA calibration, pre-registered evaluation gates, frozen DINOv2 ViT-S/14 + multi-scale anomaly adapter, pure-NumPy SAHI overlapping tiling, the CU-guarded synthetic-anomaly training objective, the compact UIB student family, ONNX opset-17 export with FP16/`cal`-only static QDQ INT8 PTQ and collapse auditing, the hardware-tagged Pareto benchmarker, the PyTorch-free FastAPI + ONNX Runtime CPU service with zero-CDN `/masterui` workbench, the 3-stage digest-pinned non-root container with hash-pinned `requirements.lock`, and the 4-job SHA-pinned CI gate (`ADR-001`–`ADR-020`) — are documented in [docs/decisions.md](docs/decisions.md).
