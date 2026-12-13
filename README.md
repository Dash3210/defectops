# DefectOps

Industrial surface-defect anomaly detection and MLOps pipeline.

DefectOps is built incrementally across phases (`P0`–`P7`). This repository currently delivers **Phases P0–P3**: package scaffolding, deterministic procedural defect fixtures with raw-array SHA-256 verification, immutable Pydantic v2 configuration and Colab Compute Unit (CU) budget guards, a minimal PyTorch smoke-training check, fail-closed dataset archive fetching (`fetch`), zero-leakage dataset splitting (`split`), a deterministic factory OOD corruption suite (`ood-grid`), a ResNet-18 PatchCore baseline with split-isolated isotonic calibration, pre-registered evaluation gates (`eval`), mutation-precondition negative gate controls (`gate-negative`), a frozen DINOv2 ViT-S/14 + multi-scale anomaly adapter head with pure-NumPy SAHI overlapping tiling, and a CU-guarded synthetic-anomaly training pipeline (`train` and `notebooks/colab_train_dinov2.ipynb`).

## Phase Status

| Phase | Scope | Status |
|-------|-------|--------|
| **P0** | Repository scaffold, procedural fixtures & manifest verification, config/budget schemas, 1-epoch PyTorch smoke check | Complete |
| **P1** | Verified dataset ingestion (`fetch`), zero-leakage dataset splitting (`split`), and deterministic OOD corruption suite (`ood-grid`) | Complete |
| **P2** | ResNet-18 PatchCore baseline, split-isolated isotonic calibration, evaluation suite (`eval`), and negative-gate verification (`gate-negative`) | Complete |
| **P3** | Frozen DINOv2 ViT-S/14 + multi-scale anomaly adapter, pure-NumPy SAHI tiling, CU-guarded training runner (`train`), and Colab notebook (`notebooks/colab_train_dinov2.ipynb`) under `<= 250` CU cap | Complete |
| **P4** | ONNX export (`export`) and inference benchmarking (`bench`) under `<= 100` CU cap | Planned |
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

### 2. Run the Smoke Check, Data/Eval Utilities, Training, and Quality Gate

```bash
make smoke
make split
make ood-grid
make eval
make gate-negative
.venv/Scripts/python.exe -m defectops train --preflight-only --json
make check
```

`make check` runs `lint` (`ruff`), `typecheck` (`mypy`), `test` (`pytest --cov`), and `fixture-integrity`.

### 3. Colab GPU Training Notebook (Phase P3)

For full 6-category `dinov2_vits14` adapter training on Google Colab (L4/T4/A100), open [notebooks/colab_train_dinov2.ipynb](notebooks/colab_train_dinov2.ipynb). The notebook delegates training and evaluation to `defectops.train.runner`, runs a mandatory Epoch-1 CU pre-flight projection against the hard `<= 250` CU Phase P3 cap before full training, tracks cumulative CU across categories, and writes atomic `weights_only=True`-safe adapter checkpoints alongside `TrainRunSummary` JSON artifacts.

## Makefile Targets

| Target | Description |
|--------|-------------|
| `make help` | List available targets |
| `make install` | Create `.venv` (if missing) and install `defectops[dev,train]` |
| `make install-cuda` | Create `.venv`, install CUDA `torch`/`torchvision`, and install `defectops[dev,train]` |
| `make smoke` | Run 1-epoch PyTorch smoke training and emit JSON result |
| `make fetch` | Download and SHA-256-verify MVTec AD and VisA archives using pinned checksums in `src/defectops/data/manifest.json` (verifies existing archives idempotently; fails closed on unpinned custom entries) |
| `make split` | Build deterministic zero-leakage fixture splits and emit `SplitManifest` JSON |
| `make ood-grid` | Render deterministic OOD corruption contact-sheet PNG (`artifacts/eval_tmp/ood_grid.png`) |
| `make eval` | Run zero-leakage ResNet-18 PatchCore evaluation across Clean and OOD regimes with pre-registered gate verification |
| `make gate-negative` | Run the three mutation-precondition negative controls verifying that degraded runs are rejected by the gate |
| `make test` | Run `pytest` with terminal coverage report (`>= 85%` required) |
| `make lint` | Run `ruff check src tests` |
| `make typecheck` | Run `mypy` across `src/` and `tests/` |
| `make fixture-integrity` | Verify `tests/fixtures/manifest.json` integrity |
| `make check` | Run `lint`, `typecheck`, `test`, and `fixture-integrity` |
| `make clean` | Remove cache, build, and coverage artifacts (preserves `.venv`) |
| `make bench`, `make serve`, `make docker` | Phase-gated stubs (exit code `2` with target phase message) |

## CLI Reference

Run via `.venv/Scripts/python.exe -m defectops` (Windows), `.venv/bin/python -m defectops` (Linux/macOS), or the installed `defectops` console script.

### Implemented in P0–P3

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

### Phase-Gated Stubs

The following subcommands exit with code `2` and print their target roadmap phase until implemented:

- `defectops export` (P4)
- `defectops bench` (P4)
- `defectops serve` (P5)

## Architecture Decisions

Key design choices — including optional PyTorch packaging, procedural SHA-256 fixture verification, frozen Pydantic v2 configs with hard Colab CU caps, cross-platform Make conventions, fail-closed dataset ingestion, zero-leakage splitting, deterministic OOD corruptions, the ResNet-18 PatchCore baseline, validation-only isotonic PAVA calibration, pre-registered evaluation gates, frozen DINOv2 ViT-S/14 + multi-scale anomaly adapter, pure-NumPy SAHI overlapping tiling, and the CU-guarded synthetic-anomaly training objective (`ADR-001`–`ADR-014`) — are documented in [docs/decisions.md](docs/decisions.md).
