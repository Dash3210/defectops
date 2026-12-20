# DefectOps

[![CI](https://github.com/Dash3210/defectops/actions/workflows/ci.yml/badge.svg)](https://github.com/Dash3210/defectops/actions/workflows/ci.yml)

Industrial surface-defect anomaly detection and MLOps pipeline.

DefectOps is built incrementally across phases (`P0`–`P7`). This repository currently delivers **Phases P0–P6**: package scaffolding, deterministic procedural defect fixtures with raw-array SHA-256 verification, immutable Pydantic v2 configuration and Colab Compute Unit (CU) budget guards, a minimal PyTorch smoke-training check, fail-closed dataset archive fetching (`fetch`), zero-leakage dataset splitting (`split`), a deterministic factory OOD corruption suite (`ood-grid`), a ResNet-18 PatchCore baseline with split-isolated isotonic calibration, pre-registered evaluation gates (`eval`), mutation-precondition negative gate controls (`gate-negative`), a frozen DINOv2 ViT-S/14 + multi-scale anomaly adapter head with pure-NumPy SAHI overlapping tiling, a CU-guarded synthetic-anomaly training pipeline (`train` and `notebooks/colab_train_dinov2.ipynb`), a compact UIB student distillation, parity-verified ONNX opset-17 export, FP16/`cal`-only static QDQ INT8 quantization, and hardware-tagged Pareto benchmarking suite (`export`, `bench`, and `notebooks/colab_distill_quantize.ipynb`), a PyTorch-free FastAPI + ONNX Runtime CPU inference service with a zero-CDN `/masterui` optical inspection workbench (`serve`), and a 3-stage digest-pinned non-root ONNX CPU container (`docker`) backed by a 4-job SHA-pinned GitHub Actions CI gate.

## Phase Status

| Phase | Scope | Status |
|-------|-------|--------|
| **P0** | Repository scaffold, procedural fixtures & manifest verification, config/budget schemas, 1-epoch PyTorch smoke check | Complete |
| **P1** | Verified dataset ingestion (`fetch`), zero-leakage dataset splitting (`split`), and deterministic OOD corruption suite (`ood-grid`) | Complete |
| **P2** | ResNet-18 PatchCore baseline, split-isolated isotonic calibration, evaluation suite (`eval`), and negative-gate verification (`gate-negative`) | Complete |
| **P3** | Frozen DINOv2 ViT-S/14 + multi-scale anomaly adapter, pure-NumPy SAHI tiling, CU-guarded training runner (`train`), and Colab notebook (`notebooks/colab_train_dinov2.ipynb`) under `<= 250` CU cap | Complete |
| **P4** | MobileNetV4-style UIB student distillation (`models/distill.py`), parity-verified ONNX FP32/FP16/`cal`-only static QDQ INT8 export (`export`), hardware-tagged Pareto benchmarking (`bench`), and Colab notebook (`notebooks/colab_distill_quantize.ipynb`) under `<= 100` CU cap | Complete |
| **P5** | PyTorch-free FastAPI + ONNX Runtime CPU inference service, Prometheus metrics, token-gated hot reload, and zero-CDN `/masterui` inspection workbench (`serve`) | Complete |
| **P6** | 3-stage digest-pinned non-root ONNX CPU container (`docker`), hash-pinned `requirements.lock`, and 4-job SHA-pinned GitHub Actions CI gate (`.github/workflows/ci.yml`) | Complete |
| **P7** | Monitoring, drift checks, and release hardening | Planned |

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
