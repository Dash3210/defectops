# DefectOps

Industrial surface-defect anomaly detection and MLOps pipeline.

DefectOps is built incrementally across phases (`P0`–`P7`). This repository currently delivers **Phases P0–P4**: package scaffolding, deterministic procedural defect fixtures with raw-array SHA-256 verification, immutable Pydantic v2 configuration and Colab Compute Unit (CU) budget guards, a minimal PyTorch smoke-training check, fail-closed dataset archive fetching (`fetch`), zero-leakage dataset splitting (`split`), a deterministic factory OOD corruption suite (`ood-grid`), a ResNet-18 PatchCore baseline with split-isolated isotonic calibration, pre-registered evaluation gates (`eval`), mutation-precondition negative gate controls (`gate-negative`), a frozen DINOv2 ViT-S/14 + multi-scale anomaly adapter head with pure-NumPy SAHI overlapping tiling, a CU-guarded synthetic-anomaly training pipeline (`train` and `notebooks/colab_train_dinov2.ipynb`), and a compact UIB student distillation, parity-verified ONNX opset-17 export, FP16/`cal`-only static QDQ INT8 quantization, and hardware-tagged Pareto benchmarking suite (`export`, `bench`, and `notebooks/colab_distill_quantize.ipynb`).

## Phase Status

| Phase | Scope | Status |
|-------|-------|--------|
| **P0** | Repository scaffold, procedural fixtures & manifest verification, config/budget schemas, 1-epoch PyTorch smoke check | Complete |
| **P1** | Verified dataset ingestion (`fetch`), zero-leakage dataset splitting (`split`), and deterministic OOD corruption suite (`ood-grid`) | Complete |
| **P2** | ResNet-18 PatchCore baseline, split-isolated isotonic calibration, evaluation suite (`eval`), and negative-gate verification (`gate-negative`) | Complete |
| **P3** | Frozen DINOv2 ViT-S/14 + multi-scale anomaly adapter, pure-NumPy SAHI tiling, CU-guarded training runner (`train`), and Colab notebook (`notebooks/colab_train_dinov2.ipynb`) under `<= 250` CU cap | Complete |
| **P4** | MobileNetV4-style UIB student distillation (`models/distill.py`), parity-verified ONNX FP32/FP16/`cal`-only static QDQ INT8 export (`export`), hardware-tagged Pareto benchmarking (`bench`), and Colab notebook (`notebooks/colab_distill_quantize.ipynb`) under `<= 100` CU cap | Complete |
| **P5** | FastAPI + ONNX Runtime inference service (`serve`) | Planned |
| **P6** | Container packaging (`docker`) and deployment workflows | Planned |
| **P7** | Monitoring, drift checks, and release hardening | Planned |

## Prerequisites

- **Python:** `>= 3.10`
- **Make:** GNU Make (tested on Windows 11 with GNU Make 4.4.1 and POSIX Linux/macOS)
- **GPU (optional):** NVIDIA CUDA GPU (for example, local RTX 3080) via `make install-cuda`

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

### 2. Run the Smoke Check, Data/Eval Utilities, Training, Export/Bench, and Quality Gate

```bash
make smoke
make split
make ood-grid
make eval
make gate-negative
.venv/Scripts/python.exe -m defectops train --preflight-only --json
.venv/Scripts/python.exe -m defectops export --json
make bench
make check
```

`make check` runs `lint` (`ruff`), `typecheck` (`mypy`), `test` (`pytest --cov`), and `fixture-integrity`.

### 3. Colab GPU Training & Distillation Notebooks (Phases P3–P4)

- **Phase P3 Teacher Training:** Open [notebooks/colab_train_dinov2.ipynb](notebooks/colab_train_dinov2.ipynb) for full 6-category `dinov2_vits14` adapter training on Google Colab (L4/T4/A100). It delegates training to `defectops.train.runner`, enforces the mandatory Epoch-1 CU pre-flight projection against the hard `<= 250` CU Phase P3 cap, tracks cumulative CU across categories, and writes atomic `weights_only=True`-safe adapter checkpoints alongside `TrainRunSummary` JSON artifacts.
- **Phase P4 Distillation, ONNX Export & INT8 Quantization:** Open [notebooks/colab_distill_quantize.ipynb](notebooks/colab_distill_quantize.ipynb) to distill the compact UIB student (`StudentDefectNet`) from the P3 DINOv2+SAHI teacher under the hard `<= 100` CU Phase P4 cap, export parity-verified FP32 ONNX artifacts, convert to FP16, run strictly `cal`-only static QDQ INT8 PTQ with `verify_int8_no_collapse` auditing, and generate the hardware-tagged Pareto latency/size/RSS benchmark table.

## Makefile Targets

| Target | Description |
|--------|-------------|
| `make help` | List available targets |
| `make install` | Create `.venv` (if missing) and install `defectops[dev,train,export]` |
| `make install-cuda` | Create `.venv`, install CUDA `torch`/`torchvision`, and install `defectops[dev,train,export]` |
| `make smoke` | Run 1-epoch PyTorch smoke training and emit JSON result |
| `make fetch` | Download and SHA-256-verify MVTec AD and VisA archives using pinned checksums in `src/defectops/data/manifest.json` (verifies existing archives idempotently; fails closed on unpinned custom entries) |
| `make split` | Build deterministic zero-leakage fixture splits and emit `SplitManifest` JSON |
| `make ood-grid` | Render deterministic OOD corruption contact-sheet PNG (`artifacts/eval_tmp/ood_grid.png`) |
| `make eval` | Run zero-leakage ResNet-18 PatchCore evaluation across Clean and OOD regimes with pre-registered gate verification |
| `make gate-negative` | Run the three mutation-precondition negative controls verifying that degraded runs are rejected by the gate |
| `make bench` | Export FP32/FP16/INT8 ONNX artifacts and run the hardware-tagged Pareto latency, size, and RSS benchmark |
| `make test` | Run `pytest` with terminal coverage report (`>= 85%` required) |
| `make lint` | Run `ruff check src tests` |
| `make typecheck` | Run `mypy` across `src/` and `tests/` |
| `make fixture-integrity` | Verify `tests/fixtures/manifest.json` integrity |
| `make check` | Run `lint`, `typecheck`, `test`, and `fixture-integrity` |
| `make clean` | Remove cache, build, and coverage artifacts (preserves `.venv`) |
| `make serve`, `make docker` | Phase-gated stubs (`serve` P5, `docker` P6; exit code `2` with target phase message) |

## CLI Reference

Run via `.venv/Scripts/python.exe -m defectops` (Windows), `.venv/bin/python -m defectops` (Linux/macOS), or the installed `defectops` console script.

### Implemented in P0–P4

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

### Phase-Gated Stubs

The following subcommand exits with code `2` and prints its target roadmap phase until implemented:

- `defectops serve` (P5)

## Architecture Decisions

Key design choices — including optional PyTorch packaging, procedural SHA-256 fixture verification, frozen Pydantic v2 configs with hard Colab CU caps, cross-platform Make conventions, fail-closed dataset ingestion, zero-leakage splitting, deterministic OOD corruptions, the ResNet-18 PatchCore baseline, validation-only isotonic PAVA calibration, pre-registered evaluation gates, frozen DINOv2 ViT-S/14 + multi-scale anomaly adapter, pure-NumPy SAHI overlapping tiling, the CU-guarded synthetic-anomaly training objective, the compact UIB student family, ONNX opset-17 export with FP16/`cal`-only static QDQ INT8 PTQ and collapse auditing, and the hardware-tagged Pareto benchmarker (`ADR-001`–`ADR-017`) — are documented in [docs/decisions.md](docs/decisions.md).
