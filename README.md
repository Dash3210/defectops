# DefectOps

[![CI](https://github.com/Dash3210/defectops/actions/workflows/ci.yml/badge.svg)](https://github.com/Dash3210/defectops/actions/workflows/ci.yml)

Factories inspect thousands of parts per hour for tiny scratches, dents, or missing components. Usually only *good* parts are available to learn from, and the line runs on cheap CPU PCs instead of expensive GPUs. DefectOps spots broken parts, highlights where the defect is, and blocks bad model updates automatically before they ship.

## How it works

- **Learn "normal":** Compare new photos against a reference library of good parts (`PatchCore`) instead of painting fake synthetic defects.
- **Stress-test for messy factories:** Evaluate clean photos first, then add mild (`S1`) and harsh (`S2`) blur, dim lighting, rotation, and compression noise.
- **Try shrinking for cheap CPUs:** Compress into a tiny `0.115 MB` CPU model (`ONNX INT8`) with zero PyTorch runtime overhead (`79.05 MB` RAM, `194.23` images/sec).
- **Prove the safety net works:** Automated CI checks block degraded models, demonstrated live in intentionally broken [PR #1](https://github.com/Dash3210/defectops/pull/1).

## What worked vs. what broke

**What worked:** Reference-memory models worked (`0.9022` mean Clean AUROC on `DINOv2PatchCore`, `0.990–1.000` on metal nuts and tiles, `0.9756` on cables with `ResNet-18 PatchCore`), and the PyTorch-free CPU server is fast (`194.23` images/sec in `79.05 MB` RAM).

**What broke:** Harsh `S2` factory noise still triggers false alarms, and shrinking to the tiny `0.115 MB` student collapsed accuracy to a coin flip (`0.33–0.52` AUROC) on 5 of 6 parts. We refuse to ship it.

## Start here

- **Report:** [GitHub Pages report](https://Dash3210.github.io/defectops/) (live, static, zero-CDN, source in `docs/index.html`).
- **Failing gate, live:** [PR #1](https://github.com/Dash3210/defectops/pull/1) deliberately breaks the evaluation. `Check`, `Gate Negative Controls`, and `Docker Smoke` are green. `Eval Gate` is red.
- **Model card:** [MODEL_CARD.md](MODEL_CARD.md).
- **Failure log:** [docs/failures.md](docs/failures.md). It lists the 50 worst real-data failures out of 627 total.
- **Design record:** [docs/decisions.md](docs/decisions.md) (`ADR-001`–`ADR-020`).

## v2 real held-out benchmark (Platt scaling, `cal`-only)

Source: `artifacts/v2_real/v2_real_eval.json`, evaluated on Google Colab NVIDIA L4 (`1634.16 s`). Total logged Colab spend across v1 + v2 is `0.2853 / 350.0` Compute Units (CUs): `0.0777` CU (v1 P3 training) + `0.2076` CU (v2 6-category distillation in `artifacts/v2_real/v2_distill_bench.json`: `metal_nut` `0.0356`, `capsule` `0.0344`, `cable` `0.0342`, `tile` `0.0347`, `pcb1` `0.0343`, `pcb2` `0.0344`).

- **Data:** 4 MVTec AD categories (`metal_nut`, `capsule`, `cable`, `tile`) and 2 VisA categories (`pcb1`, `pcb2`).
- **Protocol:** `cal` and `test` splits are disjoint. Platt scaling and thresholds use `cal` only. Each category has `n = 47–60` test images, so one image moves recall by about 2–4 points. Treat differences under about 0.05 as noise.
- **Models compared (3-way clean progression):**
  - `baseline_resnet18_patchcore` (v2): frozen ResNet-18 PatchCore memory bank.
  - `dinov2_patchcore` (v2): frozen DINOv2 ViT-S/14 PatchCore memory bank.
  - `dinov2_patch_adapter` / `dinov2_tiled_sahi` (prior v1): synthetic-rectangle adapter trained with PAVA calibration (`artifacts/colab_p3_p4/real_eval.json`).
- **Regimes:** `Clean`, `S1` (compound OOD corruption, mild tier), and `S2` (compound OOD corruption, harsh tier).

Key gains over v1 synthetic-rectangle training:

- `cable` clean AUROC rose `0.8291 -> 0.9756` (`baseline_resnet18_patchcore`) and AUPRO rose `0.4967 -> 0.9244` (`dinov2_patchcore`: `0.9500` AUROC, `0.8715` AUPRO).
- `pcb2` clean AUROC rose `0.6339 -> 0.8322` (`dinov2_patchcore`), and clean `defect_f1` rose `0.0000 -> 0.2778` (`baseline_resnet18_patchcore`; `dinov2_patchcore`: `0.2286`).
- `tile` held `1.0000` clean and `1.0000` S1 AUROC (`dinov2_patchcore`, clean AUPRO `0.9488`).
- `metal_nut` reached `0.9902` clean AUROC and `0.9695` AUPRO (`dinov2_patchcore`).
- Platt scaling moved teacher thresholds off PAVA's `1.0000` cliff into `0.5061–0.6639`.
- Balanced v2 failure log (`artifacts/v2_real/v2_failures_balanced.json`): `47` `dinov2_patchcore` errors (`24` FP, `23` FN). By category: `cable` `4 FP / 4 FN`, `capsule` `4 FP / 4 FN`, `metal_nut` `4 FP / 3 FN`, `pcb1` `4 FP / 4 FN`, `pcb2` `4 FP / 4 FN`, `tile` `4 FP / 4 FN`. All `24` FPs occur under `ood_s2_compound`; `20` of `23` FNs occur on `clean` (`3` on `ood_s1_compound`: `pcb1` `1`, `tile` `2`).

### How to read the numbers

- **AUROC:** `0.50` = random coin flip, `1.00` = perfect separation of good vs. broken parts.
- **AUPRO:** How accurately the heatmap pinpoints the exact defect area on the part (`0`–`1`, higher is better).
- **False Alarm (FP) / Missed Defect (FN):** Good part wrongly rejected vs. broken part wrongly passed.
- **ECE / RSS / p95:** Probability honesty error (lower is better), RAM used (`MB`), and 95th-percentile response time (`ms`).

### 3-way clean comparison (v2 PatchCore vs. prior v1 synthetic-rectangle models)

| Dataset | Category | v1 adapter AUROC / AUPRO / F1 | v1 SAHI AUROC / AUPRO / F1 | v2 ResNet-18 PatchCore AUROC / AUPRO / F1 | v2 DINOv2 PatchCore AUROC / AUPRO / F1 |
|---|---|---|---|---|---|
| MVTec AD | `metal_nut` | 1.0000 / 0.9695 / 0.9630 | 1.0000 / 0.9749 / 0.9630 | 0.9706 / 0.9571 / 0.9474 | 0.9902 / 0.9695 / 0.9474 |
| MVTec AD | `capsule` | 0.7462 / 0.7403 / 0.5500 | 0.6466 / 0.8033 / 0.5652 | 0.7574 / 0.8581 / 0.8197 | 0.7741 / 0.8296 / 0.7353 |
| MVTec AD | `cable` | 0.8291 / 0.4967 / 0.5263 | 0.7832 / 0.5111 / 0.4865 | 0.9756 / 0.9244 / 0.6364 | 0.9500 / 0.8715 / 0.5000 |
| MVTec AD | `tile` | 1.0000 / 0.9666 / 1.0000 | 1.0000 / 0.9733 / 1.0000 | 0.9973 / 0.9145 / 0.5366 | 1.0000 / 0.9488 / 0.8000 |
| VisA | `pcb1` | 0.8699 / 0.8838 / 0.4615 | 0.8559 / 0.8792 / 0.7692 | 0.8456 / 0.8902 / 0.2286 | 0.8667 / 0.8764 / 0.1818 |
| VisA | `pcb2` | 0.6339 / 0.3182 / 0.0000 | 0.6709 / 0.5006 / 0.5333 | 0.7733 / 0.5636 / 0.2778 | 0.8322 / 0.2882 / 0.2286 |

### v2 teacher metrics across Clean, S1, and S2 (Platt scaling)

| Dataset | Category | n cal / test | Model | Clean AUROC | Clean AUPRO | Clean F1 | Platt thr | S1 AUROC | S1 AUPRO | S2 AUROC | S2 AUPRO |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MVTec AD | `metal_nut` | 15 / 47 | `baseline_resnet18_patchcore` | 0.9706 | 0.9571 | 0.9474 | 0.6639 | 0.9608 | 0.9336 | 0.8020 | 0.5086 |
| MVTec AD | `metal_nut` | 15 / 47 | `dinov2_patchcore` | 0.9902 | 0.9695 | 0.9474 | 0.6589 | 0.7529 | 0.5277 | 0.6294 | 0.1222 |
| MVTec AD | `capsule` | 15 / 48 | `baseline_resnet18_patchcore` | 0.7574 | 0.8581 | 0.8197 | 0.6592 | 0.5833 | 0.5498 | 0.6815 | 0.1666 |
| MVTec AD | `capsule` | 15 / 48 | `dinov2_patchcore` | 0.7741 | 0.8296 | 0.7353 | 0.6547 | 0.5926 | 0.1843 | 0.4741 | 0.0058 |
| MVTec AD | `cable` | 20 / 60 | `baseline_resnet18_patchcore` | 0.9756 | 0.9244 | 0.6364 | 0.5061 | 0.9533 | 0.8667 | 0.5456 | 0.3379 |
| MVTec AD | `cable` | 20 / 60 | `dinov2_patchcore` | 0.9500 | 0.8715 | 0.5000 | 0.5189 | 0.6811 | 0.5921 | 0.4856 | 0.2413 |
| MVTec AD | `tile` | 18 / 55 | `baseline_resnet18_patchcore` | 0.9973 | 0.9145 | 0.5366 | 0.5953 | 0.9840 | 0.8421 | 0.3973 | 0.1025 |
| MVTec AD | `tile` | 18 / 55 | `dinov2_patchcore` | 1.0000 | 0.9488 | 0.8000 | 0.6258 | 1.0000 | 0.9220 | 0.4427 | 0.1570 |
| VisA | `pcb1` | 20 / 60 | `baseline_resnet18_patchcore` | 0.8456 | 0.8902 | 0.2286 | 0.5368 | 0.8322 | 0.8431 | 0.7089 | 0.3895 |
| VisA | `pcb1` | 20 / 60 | `dinov2_patchcore` | 0.8667 | 0.8764 | 0.1818 | 0.5601 | 0.8622 | 0.8536 | 0.2611 | 0.0239 |
| VisA | `pcb2` | 20 / 60 | `baseline_resnet18_patchcore` | 0.7733 | 0.5636 | 0.2778 | 0.5230 | 0.7511 | 0.3273 | 0.6400 | 0.3207 |
| VisA | `pcb2` | 20 / 60 | `dinov2_patchcore` | 0.8322 | 0.2882 | 0.2286 | 0.5126 | 0.7389 | 0.1364 | 0.2233 | 0.0381 |

Reading the v2 teacher results:

- Frozen PatchCore memory banks outperform the v1 synthetic-rectangle adapter on `cable`, `capsule`, and `pcb2` image AUROC without any gradient fine-tuning.
- `baseline_resnet18_patchcore` is more resilient than `dinov2_patchcore` under `ood_s1_compound` and `ood_s2_compound` on `metal_nut`, `cable`, `pcb1`, and `pcb2`.
- Harsh `S2` corruption still breaks clean-calibrated thresholds: every v2 teacher row hits `fpr_at_threshold = 1.0` on `ood_s2_compound`.

## PyTorch-free isolated ONNX Runtime CPU benchmark & student accuracy

Source: `artifacts/v2_real/local_isolated_ort_bench.json` (`Windows-x86_64-CPU-isolated-ORT`, `torch_loaded: false`). Each variant ran in a fresh process without PyTorch loaded, replacing the earlier shared-process Colab RSS measurement (`2549.2 MB` dominated by PyTorch/DINOv2).

| Variant | Size (MB) | p50 (ms) | p95 (ms) | Throughput (FPS) | Peak RSS (MB) | `torch_loaded` |
|---|---|---|---|---|---|---|
| `student_fp32` | 0.223 | 6.127 | 6.833 | 161.68 | 92.17 | `false` |
| `student_fp16` | 0.123 | 6.468 | 7.511 | 156.71 | 92.31 | `false` |
| `student_int8` (static QDQ, `cal`-only) | 0.115 | 5.204 | 5.717 | 194.23 | 79.05 | `false` |

### Honest real-image student accuracy disclosure

Distilling the compact `StudentDefectNet` (`0.115`–`0.223` MB) on `64` normal images per category for `12` epochs (`artifacts/v2_real/v2_distill_bench.json`) did **not** transfer teacher accuracy. On 5 of 6 categories the student collapsed to near-chance or inverted ranking (`clean` AUROC `0.3324–0.5153`), and on `pcb2` quantization dropped AUROC from `0.8200` (FP32) to `0.6667` (INT8). This is a capacity and supervision bottleneck (distilling a dense ViT memory bank into a tiny CNN using 64 normal images and no synthetic/real defect targets), not a silent runtime failure.

| Category | `student_fp32` Clean AUROC / AUPRO / F1 | `student_fp16` Clean AUROC / AUPRO / F1 | `student_int8` Clean AUROC / AUPRO / F1 |
|---|---|---|---|
| `metal_nut` | 0.4294 / 0.1422 / 0.0606 | 0.4314 / 0.1417 / 0.0606 | 0.3843 / 0.1409 / 0.3158 |
| `capsule` | 0.3463 / 0.1699 / 0.0606 | 0.3463 / 0.1709 / 0.0606 | 0.3324 / 0.1670 / 0.3600 |
| `cable` | 0.5067 / 0.1630 / 0.1714 | 0.5067 / 0.1625 / 0.1714 | 0.4622 / 0.1840 / 0.0000 |
| `tile` | 0.5093 / 0.2716 / 0.0000 | 0.5093 / 0.2717 / 0.0000 | 0.5153 / 0.2809 / 0.1250 |
| `pcb1` | 0.5067 / 0.2800 / 0.0000 | 0.5044 / 0.2807 / 0.0000 | 0.4667 / 0.2678 / 0.0000 |
| `pcb2` | 0.8200 / 0.1125 / 0.0000 | 0.8222 / 0.1124 / 0.0000 | 0.6667 / 0.1229 / 0.4348 |

Do not deploy the distilled student as a replacement for the PatchCore teachers until accuracy reaches teacher parity on held-out MVTec AD and VisA splits.

## Historical v1 reference (synthetic-rectangle adapter, PAVA)

Source: `artifacts/colab_p3_p4/real_eval.json` and `artifacts/colab_p3_p4/failures.json` (`0.0777` CU P3 training; `627` total misclassifications across 36 category × model × regime runs; `docs/failures.md` logs the 50 worst). Kept here for audit traceability against v2:

- `metal_nut` `dinov2_tiled_sahi`: clean pixel AUPRO `0.9749` (image AUROC `1.0000`).
- `pcb2` `dinov2_tiled_sahi`: weakest clean pixel AUPRO `0.5006` (image AUROC `0.6709`).
- PAVA set clean thresholds to `1.0000` on 11 of 12 runs (`0.8333` on `pcb2` patch adapter, producing `defect_f1 = 0.0000`).
- Prior v1 ONNX smoke benchmark (`artifacts/colab_p3_p4/p3_p4_summary.json`) ran on a 4-sample `metal_nut` smoke student (`0.223` MB FP32, `0.123` MB FP16, `0.115` MB INT8) inside the PyTorch process (`2549.2 MB` shared RSS). See the isolated table above for true PyTorch-free serving RSS.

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
| **P4** | MobileNetV4-style UIB student distillation (`models/distill.py`), parity-verified ONNX FP32/FP16/`cal`-only static QDQ INT8 export (`export`), hardware-tagged Pareto benchmarking (`bench`), and Colab notebook (`notebooks/colab_distill_quantize.ipynb`) under `<= 100` CU cap | Shipped. Full 6-category distillation ran (`0.2076` CU) with PyTorch-free isolated ORT CPU metrics above; student accuracy collapsed on 5/6 categories |
| **P5** | PyTorch-free FastAPI + ONNX Runtime CPU inference service, Prometheus metrics, token-gated hot reload, and zero-CDN `/masterui` inspection workbench (`serve`) | Shipped |
| **P6** | 3-stage digest-pinned non-root ONNX CPU container (`docker`), hash-pinned `requirements.lock`, and 4-job SHA-pinned GitHub Actions CI gate (`.github/workflows/ci.yml`), plus live Failing-Gate [PR #1](https://github.com/Dash3210/defectops/pull/1) | Shipped |
| **P7** | Release package: this README, [MODEL_CARD.md](MODEL_CARD.md), [docs/failures.md](docs/failures.md), static report `docs/index.html`, and `tests/test_p7_docs.py` doc checks | Shipped. GitHub Pages is live at [Dash3210.github.io/defectops](https://Dash3210.github.io/defectops/). HuggingFace Spaces deploy is pending the owner's HF account and token |

Not done: closing the student accuracy gap on 5/6 categories, OOD-resilient threshold calibration under `S2`, and online drift monitoring.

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
