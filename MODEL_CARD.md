# Model Card: defectops

Anomaly and defect detection for factory inspection images. This card covers five model variants, the data they were fit on, the compute spent, and what the numbers do and do not show. Dataset provenance comes from `src/defectops/data/manifest.json`; evaluation, failure, and Pareto benchmark numbers come from committed JSON artifacts (`artifacts/colab_p3_p4/real_eval.json`, `artifacts/colab_p3_p4/failures.json`, `artifacts/colab_p3_p4/p3_p4_summary.json`). Sections 3.1–3.2 training and distillation summaries come from the extracted Colab zip (`artifacts/checkpoints/p3_dinov2/*_train_summary.json` and `artifacts/colab_p3_p4/ckpt/metal_nut_distill_summary.json`), which are gitignored. Where a number comes from a synthetic CI fixture, the row says so.

> **Read this first.** Real-image evaluation covers only the two DINOv2 teacher variants (`dinov2_patch_adapter`, `dinov2_tiled_sahi`). The ResNet-18 PatchCore baseline has no real-image row. The distilled student was trained on 4 synthetic smoke samples and has no accuracy evaluation at all; its ONNX numbers are size and CPU latency only.

## 1. Model overview and intended use

| Variant | What it is | Real-image eval |
| :--- | :--- | :--- |
| `baseline_resnet18_patchcore` | ResNet-18 PatchCore memory-bank baseline with split-isolated isotonic calibration. Run through `make eval` on the offline synthetic `val` split. | No (synthetic CI fixture only) |
| `dinov2_patch_adapter` | Frozen DINOv2 ViT-S/14 (`dinov2_vits14`) plus a trainable multi-scale anomaly adapter head. | Yes, 6 categories |
| `dinov2_tiled_sahi` | Same adapter, run over overlapping tiles (SAHI-style, pure NumPy) and merged, to keep small defects from being downscaled away. | Yes, 6 categories |
| `student_distilled` (`FP32` / `FP16` / `INT8`) | Compact UIB-family student distilled from the teacher, exported to ONNX opset 17. `FP16` by conversion; `INT8` by static QDQ post-training quantization calibrated on `cal` only. | No. Latency and size only. |
| Serving container | FastAPI + ONNX Runtime CPU service, PyTorch-free, in a 3-stage digest-pinned image running as `10001:10001` (non-root). | Not applicable |

**Intended use.** Research and benchmarking of unsupervised (normal-only training) defect detection under camera degradation, and as a reference implementation of leakage-free splitting, split-isolated calibration, hardware-tagged benchmarking, and a CPU serving path. The system outputs an image-level anomaly probability, a thresholded defect decision, and an anomaly map.

**Out of scope.**
- Safety-critical use. This system is not certified for medical, aerospace, automotive, or any life-safety decision, and must not gate such decisions.
- Any deployment without per-line recalibration. Thresholds are fit on 11–14 labeled (normal + defective) calibration images per category (section 2; `calibrate.py` requires both classes). They do not transfer to other parts, lighting, or cameras.
- Commercial use of the MVTec AD-derived weights or results. MVTec AD is licensed `CC BY-NC-SA 4.0` (non-commercial; share-alike).
- Categories other than the six listed in section 2. Results for the other MVTec AD and VisA categories do not exist.

## 2. Datasets, provenance and licenses

Both archives are downloaded by the ingestion code and rejected unless the byte count and SHA-256 match `src/defectops/data/manifest.json`.

| Dataset | Categories used | Archive | Size (bytes) | SHA-256 | License (manifest field) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| MVTec AD | `metal_nut`, `capsule`, `cable`, `tile` | `mvtec_anomaly_detection.tar.xz` | 5,264,982,680 | `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d` | `CC BY-NC-SA 4.0` |
| VisA | `pcb1`, `pcb2` | `VisA_20220922.tar` | 1,929,840,640 | `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362` | `CC BY 4.0` |

- MVTec AD URL: `https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/resolve/main/mvtec_anomaly_detection.tar.xz`. This is a HuggingFace LFS mirror. The legacy `mydrive.ch` URL returned HTTP 404. The manifest records that the SHA-256 matches the HF LFS oid. Homepage: `https://www.mvtec.com/company/research/datasets/mvtec-ad`.
- VisA URL: `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar` (AWS Open Data Registry). Homepage: `https://github.com/amazon-science/spot-diff`.
- **License correction.** The VisA `license` field in `manifest.json` is `CC BY 4.0`, not Apache-2.0. No dataset in the manifest carries Apache-2.0. This card follows the manifest.
- The mirror is third-party. The pinned SHA-256 is what ties it to the upstream release; the mirror operator is not an authority on the license.

**Splits and leakage controls.**
- Model fitting (adapter training, PatchCore memory bank, student distillation) uses the `train` partition only. `train` contains normal images only.
- Calibration (isotonic, PAVA), thresholding, and INT8 static QDQ calibration statistics use the disjoint `cal` partition only. Reported metrics use the disjoint `test` partition. No image is in more than one partition.
- VisA images are selected through the official `split_csv/1cls.csv` file and filtered by it, so the normal-only training and mixed test membership follow the benchmark's published split rather than a directory listing.
- Real held-out sizes: `n_cal` = 11–14 and `n_test` = 46–56 per category (exact counts per category in section 4).
- Each adapter run used `num_train_samples: 64` normal training images.

**Degradation regimes.** `clean`, `S1` (mild) and `S2` (harsh), using the deterministic `compound` corruption from `defectops.data.ood` (ADR in `docs/decisions.md`), which keeps image and mask aligned. Thresholds and isotonic calibration come from `cal` only (code fails closed on any other split), so `S1`/`S2` rows measure how a calibration fit before the shift behaves after it.

## 3. Training and compute-unit ledger

**Environment.** Google Colab, NVIDIA L4, 22.03 GB VRAM, PyTorch `2.14.1+cu130`. Seed 42. Backbone `dinov2_vits14`, device `cuda`, hardware tag `colab_l4`. The GPU name, `22.03 GB` L4 VRAM, and `PyTorch 2.14.1+cu130` are session-observed Colab runtime metadata, not stored in any committed JSON (the per-run JSON files record `device`, `hardware`, and `seed` only).

### 3.1 P3 teacher adapter runs

Copied from `artifacts/checkpoints/p3_dinov2/<category>_train_summary.json`. All six runs completed `epochs_requested: 10`. `preflight_only: false` for all. Losses and times are unrounded as logged.

| Category | Epochs | `num_train_samples` | `initial_loss` | `final_loss` | `step_time_sec` | `runtime_sec` | `actual_cu_spent` | `checkpoint_sha256` (prefix) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| metal_nut | 10 | 64 | 2.1142644062638283 | 0.24988542404025793 | 0.060357576937498436 | 9.252975191000019 | 0.0124 | `e02e16ce1f8989e1` |
| capsule | 10 | 64 | 2.1030600517988205 | 0.22953171096742153 | 0.05905237843749944 | 9.242674848999968 | 0.0124 | `ddffadd041369890` |
| cable | 10 | 64 | 2.126601494848728 | 0.27539051696658134 | 0.05865006399999828 | 9.214359711000043 | 0.0123 | `c17a10ea0be3b0eb` |
| tile | 10 | 64 | 2.0453813821077347 | 0.24419392691925168 | 0.05942435412499947 | 9.303176613000005 | 0.0125 | `2b26fd5f2f1cc30f` |
| pcb1 | 10 | 64 | 2.1021223217248917 | 0.402434004470706 | 0.058981025874999204 | 9.312817214000006 | 0.0125 | `aa8ff981d3a2efd3` |
| pcb2 | 10 | 64 | 2.0752113461494446 | 0.9324373304843903 | 0.058651086437500055 | 9.236952024999937 | 0.0124 | `d22156fe76a032a7` |

**Ledger.**

| Item | CU |
| :--- | ---: |
| Six training runs (sum of `actual_cu_spent`) | 0.0745 |
| Pre-flight smoke | 0.0032 |
| **P3 total** (`p3_cu_total` in `real_eval.json`) | **0.0777** |
| Cap for P3 | 250.0 |
| Overall cap | 350.0 |

Spent: `0.0777 / 250.0` CU for P3, and `0.0777 / 350.0` CU against the overall cap. The pre-flight figure of 0.0032 CU is not backed by a committed per-run summary file in `artifacts/`; the total `0.0777` is the value recorded in `real_eval.json`, and it equals 0.0745 + 0.0032.

### 3.2 Student distillation smoke (disclosure)

From `artifacts/colab_p3_p4/ckpt/metal_nut_distill_summary.json`. This is a smoke run, not a trained student.

| Field | Value |
| :--- | :--- |
| Category | `metal_nut` |
| `epochs_completed` | 5 |
| Loss | 20.30821990966797 → 4.264534950256348 |
| `epoch_losses` | 20.3082, 9.7387, 13.5655, 3.8708, 4.2645 (not monotonic) |
| `num_train_samples` | 4, synthetic smoke samples, not real images |
| `step_time_sec` | 0.31469317899995985 |
| `runtime_sec` | 0.6200620010000648 |
| `hardware` tag | `local_rtx3080` |
| `actual_cu_spent` | 0.0 |
| `checkpoint_sha256` (prefix) | `e94ac2606d218784` |

The `hardware` tag defaulted to `local_rtx3080` by mistake. The run executed on `cuda` in the Colab session, so the CU meter logged `0.0` instead of a real charge. The true spend was a fraction of a second of L4 time (`runtime_sec` 0.62) and does not change the P3 ledger in any visible digit, but the `0.0` in the log is a tagging error, not a measurement. `p3_p4_summary.json` reports `distill_cu: 0.0` for the same reason.

Consequence: the `student_fp32` / `student_fp16` / `student_int8` ONNX files were exported from this 4-sample checkpoint. They show export, quantization and serving mechanics. They are not an accuracy result.

## 4. Real held-out ablation: clean, S1 and S2

Source: `artifacts/colab_p3_p4/real_eval.json`, 36 rows, copied without rounding changes (four decimals as logged). Models: `patch_adapter` = `dinov2_patch_adapter`, `tiled_sahi` = `dinov2_tiled_sahi`. Metrics: image AUROC, pixel AUPRO, recall at 5% FPR (`R@5%FPR`), defect F1, ECE, and the false-positive rate at the calibrated threshold (`FPR@thr`). `threshold` is 1.0 in 33 of 36 rows and 0.8333 in the 3 `pcb2` `dinov2_patch_adapter` rows.

| Category | Model | Regime | `n_cal` | `n_test` | Image AUROC | Pixel AUPRO | R@5%FPR | Defect F1 | ECE | FPR@thr |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| metal_nut | patch_adapter | clean | 11 | 46 | 1.0000 | 0.9695 | 1.0000 | 0.9630 | 0.0372 | 0.0000 |
| metal_nut | patch_adapter | S1 | 11 | 46 | 0.9722 | 0.9130 | 0.8571 | 0.9020 | 0.1063 | 0.0000 |
| metal_nut | patch_adapter | S2 | 11 | 46 | 0.8274 | 0.6779 | 0.3571 | 0.8276 | 0.2047 | 0.3333 |
| metal_nut | tiled_sahi | clean | 11 | 46 | 1.0000 | 0.9749 | 1.0000 | 0.9630 | 0.0293 | 0.0000 |
| metal_nut | tiled_sahi | S1 | 11 | 46 | 0.9702 | 0.9425 | 0.9286 | 0.9020 | 0.0741 | 0.0000 |
| metal_nut | tiled_sahi | S2 | 11 | 46 | 0.8155 | 0.6892 | 0.2143 | 0.6047 | 0.1971 | 0.1111 |
| capsule | patch_adapter | clean | 11 | 47 | 0.7462 | 0.7403 | 0.2857 | 0.5500 | 0.0909 | 0.0526 |
| capsule | patch_adapter | S1 | 11 | 47 | 0.4981 | 0.5430 | 0.0714 | 0.5769 | 0.2974 | 0.4737 |
| capsule | patch_adapter | S2 | 11 | 47 | 0.5526 | 0.0629 | 0.0000 | 0.7467 | 0.4043 | 1.0000 |
| capsule | tiled_sahi | clean | 11 | 47 | 0.6466 | 0.8033 | 0.2500 | 0.5652 | 0.2259 | 0.2632 |
| capsule | tiled_sahi | S1 | 11 | 47 | 0.4643 | 0.6875 | 0.1786 | 0.6667 | 0.4030 | 0.8421 |
| capsule | tiled_sahi | S2 | 11 | 47 | 0.3816 | 0.1710 | 0.0000 | 0.7467 | 0.4043 | 1.0000 |
| cable | patch_adapter | clean | 14 | 56 | 0.8291 | 0.4967 | 0.5714 | 0.5263 | 0.2419 | 0.0000 |
| cable | patch_adapter | S1 | 14 | 56 | 0.5727 | 0.5085 | 0.3214 | 0.4651 | 0.3959 | 0.1786 |
| cable | patch_adapter | S2 | 14 | 56 | 0.4554 | 0.1925 | 0.0357 | 0.6667 | 0.5000 | 1.0000 |
| cable | tiled_sahi | clean | 14 | 56 | 0.7832 | 0.5111 | 0.5000 | 0.4865 | 0.2835 | 0.0000 |
| cable | tiled_sahi | S1 | 14 | 56 | 0.6084 | 0.5462 | 0.3214 | 0.4615 | 0.3670 | 0.0714 |
| cable | tiled_sahi | S2 | 14 | 56 | 0.5153 | 0.2632 | 0.0357 | 0.6667 | 0.5000 | 1.0000 |
| tile | patch_adapter | clean | 13 | 55 | 1.0000 | 0.9666 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| tile | patch_adapter | S1 | 13 | 55 | 0.9907 | 0.9257 | 0.9643 | 0.9630 | 0.0532 | 0.0000 |
| tile | patch_adapter | S2 | 13 | 55 | 0.7526 | 0.3150 | 0.3571 | 0.6747 | 0.4909 | 1.0000 |
| tile | tiled_sahi | clean | 13 | 55 | 1.0000 | 0.9733 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| tile | tiled_sahi | S1 | 13 | 55 | 0.9828 | 0.9503 | 0.9643 | 0.9818 | 0.0577 | 0.0000 |
| tile | tiled_sahi | S2 | 13 | 55 | 0.6614 | 0.3226 | 0.2143 | 0.6747 | 0.4909 | 1.0000 |
| pcb1 | patch_adapter | clean | 14 | 56 | 0.8699 | 0.8838 | 0.2143 | 0.4615 | 0.0797 | 0.0714 |
| pcb1 | patch_adapter | S1 | 14 | 56 | 0.8839 | 0.9263 | 0.3929 | 0.7200 | 0.2801 | 0.1429 |
| pcb1 | patch_adapter | S2 | 14 | 56 | 0.5599 | 0.0064 | 0.0357 | 0.6667 | 0.5000 | 1.0000 |
| pcb1 | tiled_sahi | clean | 14 | 56 | 0.8559 | 0.8792 | 0.4286 | 0.7692 | 0.2227 | 0.1429 |
| pcb1 | tiled_sahi | S1 | 14 | 56 | 0.8533 | 0.9242 | 0.4286 | 0.8060 | 0.3402 | 0.4286 |
| pcb1 | tiled_sahi | S2 | 14 | 56 | 0.3916 | 0.3329 | 0.0357 | 0.6667 | 0.5000 | 1.0000 |
| pcb2 | patch_adapter | clean | 14 | 56 | 0.6339 | 0.3182 | 0.1429 | 0.0000 | 0.2918 | 0.0000 |
| pcb2 | patch_adapter | S1 | 14 | 56 | 0.6327 | 0.2808 | 0.0357 | 0.0000 | 0.1943 | 0.0000 |
| pcb2 | patch_adapter | S2 | 14 | 56 | 0.6199 | 0.1607 | 0.0000 | 0.0000 | 0.3333 | 0.0000 |
| pcb2 | tiled_sahi | clean | 14 | 56 | 0.6709 | 0.5006 | 0.1786 | 0.5333 | 0.2270 | 0.1786 |
| pcb2 | tiled_sahi | S1 | 14 | 56 | 0.6441 | 0.3721 | 0.1429 | 0.5306 | 0.2708 | 0.2857 |
| pcb2 | tiled_sahi | S2 | 14 | 56 | 0.6097 | 0.2602 | 0.0357 | 0.6667 | 0.5000 | 1.0000 |

How to read it:
- `metal_nut` and `tile` are strong on `clean` (AUROC 1.0000) and degrade gracefully under `S1` (AUROC 0.9702–0.9907). `S2` drops AUROC to 0.6614–0.8274.
- `capsule`, `cable`, `pcb1` and `pcb2` are weak even on `clean` (image AUROC 0.6339–0.8699). Tiling does not fix this.
- Under `S2`, 9 of the 12 `S2` rows have `FPR@thr` = 1.0000 (every normal image flagged); see section 7.
- Tiled SAHI has higher pixel AUPRO in 5 of 6 `clean` pairs (for example `metal_nut` 0.9749 vs 0.9695) and is not reliably better on image AUROC.
- Per-category differences of a few hundredths are inside the noise of a 46–56 image test set with 11–14 calibration images. Do not rank variants on them.

### 4.1 Reference row: synthetic CI fixture baseline (not real data)

The offline `make eval` run of `baseline_resnet18_patchcore` on the **synthetic `val` split** (procedurally generated fixture, not MVTec AD, not VisA):

| Source | Model | Split | Clean AUROC | Clean AUPRO | Clean R@5%FPR | Clean ECE | S1 AUROC |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Synthetic CI fixture baseline** (not real MVTec/VisA) | `baseline_resnet18_patchcore` | synthetic `val` | 0.8611 | 0.6870 | 0.8333 | 0.1661 | 0.5556 |

This row exists so a regression in the pipeline code is visible in CI. It says nothing about performance on factory images, and it must not be placed next to the real rows as a comparison.

## 5. ONNX FP32 / FP16 / INT8 Pareto benchmark

Source: `bench` in `artifacts/colab_p3_p4/p3_p4_summary.json`. Hardware tag `Linux-x86_64-CPU`, input `224x224`, 5 warmup runs and 30 timed runs, ONNX Runtime CPU. Latency is per image.

| Variant | Size (MB) | p50 (ms) | p95 (ms) | FPS | ONNX SHA-256 (prefix) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `student_fp32` | 0.223 | 6.531 | 6.664 | 153.01 | `c277648a4009969e` |
| `student_fp16` | 0.123 | 6.435 | 6.603 | 155.13 | `bff10f4517ee9dd1` |
| `student_int8` | 0.115 | 6.213 | 6.359 | 160.93 | `b475dfa2c10b906b` |

Notes:
- `peak_rss_mb` is `2549.23` for all three rows. That is the peak resident memory of the whole Colab notebook process, which also had PyTorch and DINOv2 loaded. It is **not** the memory of the PyTorch-free serving container, and it is the same number in every row because it was sampled once per process, not per variant. Do not use it to size a deployment.
- The three variants are within 5% of each other on p50 (6.213–6.531 ms). At 0.1–0.2 MB the model is too small for FP16 or INT8 to show a large CPU speedup, and timer noise at 30 runs is comparable to the gaps. Size shrinks 45% (FP16) and 48% (INT8) versus FP32; p50 latency shrinks 1.5% and 4.9%.
- These latencies are for the 4-sample smoke student (section 3.2). They describe graph size, not the teacher's cost. Teacher (`dinov2_vits14`) latency is not benchmarked here.
- No CUDA ONNX Runtime row exists (section 7).

## 6. Serving

The `serve` image runs `defectops serve --host 0.0.0.0 --port 8000 --artifacts-dir /artifacts/serve` as `USER 10001:10001`, on a `python:3.10-slim` runtime stage pinned by digest. `/opt/venv` and `/artifacts/serve` are root-owned and read-only to the runtime user. The runtime has no PyTorch; it loads the ONNX files and `serve_manifest.json`, which pins each filename and SHA-256 and runs a dummy-tensor self-check per variant before the service reports ready. A container healthcheck calls `/ready`.

**What the image actually ships.** The `artifact-builder` stage runs `defectops serve --prepare-only` and generates seeded, reproducible FP32/FP16/INT8 ONNX artifacts at image build time. The image does not embed the Colab-trained teacher checkpoints or the Colab `student_*.onnx` files from section 5. The latency table in section 5 and the container are the same architecture and export path, not the same weights.

## 7. Failure summary and blind spots

Full breakdown: [docs/failures.md](docs/failures.md). Raw data: `artifacts/colab_p3_p4/failures.json`.

- **627 total failures** recorded in `failures.json` (`total_failures`) across the real-eval rows. The file keeps the top 50 entries. All 50 are false positives: `capsule` `S2` (19), `capsule` `S1` (17), `metal_nut` `S2` (8), `capsule` `clean` (6).
- **`S2` compound false-positive collapse.** Under harsh corruption, the calibrated threshold (1.0) combined with shifted scores flags most or all normal images. `FPR@thr` is 1.0000 for `capsule` (both models), `cable` (both models), `tile` (both models), `pcb1` (both models) and `pcb2` `tiled_sahi`. Image AUROC can still be above 0.5 while the deployed decision is useless, so AUROC alone hides this failure.
- **Degenerate threshold.** `threshold` is 1.0 in 33 of 36 rows (and 0.8333 in the 3 `pcb2` `dinov2_patch_adapter` rows). Isotonic calibration on 11–14 samples saturates the probability at 1.0, and the decision rule then fires only on saturated scores. Calibration needs more samples before the operating point means anything.
- **Small `n_cal` = 11–14.** Any `FPR@thr` below 0.07 on a test set with 18–28 normal images (with 28 defective per category across `n_test` = 46–56) is a handful of images. ECE on this size is high-variance.
- **`pcb2` under-convergence.** The `pcb2` run ended at `final_loss` 0.9324 from 2.0752, while the other five ended at 0.2295–0.4024. Its loss was still falling at epoch 10 and sat near 1.73 from epoch 3 to epoch 5. `pcb2` `patch_adapter` has defect F1 of 0.0000 in all three regimes. Re-run with more epochs before drawing any conclusion about VisA `pcb2`.
- **Weak categories are not a tuning gap alone.** `capsule`, `cable`, `pcb1`, `pcb2` have `clean` AUROC at or below 0.8699 with 64 training images and 10 epochs. This card does not show whether more data, more epochs, or a different adapter would close the gap.
- **No real-image baseline.** `baseline_resnet18_patchcore` has no row on MVTec AD or VisA. The claim "DINOv2 beats PatchCore" is untested here.
- **No real-image student or INT8 evaluation.** The student is a 4-sample synthetic smoke fit; FP16/INT8 accuracy loss against FP32 is unmeasured, and the INT8 collapse audit has not run on real images.
- **No RTX 3080 CUDA ONNX Runtime latency row.** The benchmark is CPU-only (`Linux-x86_64-CPU`).
- **Superseded smoke eval.** `p3_p4_summary.json` also contains `p3_rows`, a tiny-sample eval whose values are quantized (0.0, 0.25, 0.5, 0.75, 1.0). It is not the real held-out evaluation and is not used in this card; use `real_eval.json`.
- **Single seed.** All runs use seed 42. There are no confidence intervals.

## 8. Reproduce and verify

- Data integrity: the manifest SHA-256 values in section 2 are enforced by the ingestion code.
- Teacher training: `notebooks/colab_train_dinov2.ipynb` (delegates to `defectops.train.runner`, with a mandatory Epoch-1 CU pre-flight).
- CI baseline: `make eval` (zero-leakage ResNet-18 PatchCore on synthetic `val`, pre-registered gates).
- Design rationale and gate thresholds: [docs/decisions.md](docs/decisions.md).
