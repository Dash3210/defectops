# Model Card: defectops

Anomaly and defect detection for factory inspection images. This card promotes the **v2 real Colab L4 evaluation (Platt scaling)** and **local PyTorch-free ONNX Runtime CPU benchmark** as the primary results. Earlier **v1 PAVA isotonic / adapter / 4-sample smoke** runs remain in Section 8 as a *Historical v1 Reference*.

Dataset provenance comes from `src/defectops/data/manifest.json`. Primary v2 numbers come from `artifacts/v2_real/v2_real_eval.json`, `artifacts/v2_real/v2_distill_bench.json`, `artifacts/v2_real/local_isolated_ort_bench.json`, and `artifacts/v2_real/v2_failures_balanced.json` (counts only). Historical v1 numbers come from `artifacts/colab_p3_p4/`.

> **Read this first.** On real held-out MVTec AD and VisA splits with Platt scaling, frozen `dinov2_patchcore` edges `baseline_resnet18_patchcore` on mean clean image AUROC (`0.9022` vs `0.8866`, winning 5/6 categories) but trails on mean clean pixel AUPRO (`0.7973` vs `0.8513`, winning 2/6) and under `S1` (`0.7713` vs `0.8441` AUROC) and `S2` (`0.4194` vs `0.6292` AUROC) compound degradation. Under harsh `S2` shift, `FPR@thr` reaches `1.0000` in all 12/12 rows. The real-distilled `0.223 MB` (`base_channels=16`) student trained on only 64 normal images per category underfit or collapsed (`0.3324–0.5153` clean AUROC on 5/6 categories; `pcb2` `0.8200` FP32 to `0.6667` INT8) and is **not** production-ready as a replacement for `DINOv2PatchCore`.

## 1. Model overview and intended use

| Variant | What it is | Primary status |
| :--- | :--- | :--- |
| `baseline_resnet18_patchcore` | ResNet-18 PatchCore memory-bank baseline with split-isolated Platt scaling (v2) or isotonic calibration (synthetic CI `val`). | Real v2 eval (6 categories) |
| `dinov2_patchcore` | Frozen DINOv2 ViT-S/14 (`dinov2_vits14`) PatchCore memory-bank teacher with split-isolated Platt scaling. | Real v2 eval (6 categories) |
| `student_distilled` (`FP32` / `FP16` / `INT8`) | Compact `0.223 MB` (`base_channels=16`) UIB-family student distilled from the teacher on 64 normal images/category (12 epochs), exported to ONNX opset 17. `FP16` by conversion; `INT8` by static QDQ post-training quantization calibrated on `cal`. | Real v2 eval + isolated ORT bench; **not** production-ready |
| Serving container | FastAPI + ONNX Runtime CPU service, PyTorch-free, in a 3-stage digest-pinned image running as `10001:10001` (non-root). | Build-time seeded artifacts (Section 6) |
| `dinov2_patch_adapter` / `dinov2_tiled_sahi` | Earlier v1 trainable multi-scale adapter and overlapping-tile wrapper with PAVA isotonic calibration. | Historical v1 Reference (Section 8) |

**Intended use.** Research and benchmarking of unsupervised (normal-only training) defect detection under camera degradation, and as a reference implementation of leakage-free splitting, split-isolated calibration, hardware-tagged benchmarking, and a CPU serving path. The system outputs an image-level anomaly probability, a thresholded defect decision, and an anomaly map.

**Out of scope.**
- Safety-critical use. This system is not certified for medical, aerospace, automotive, or any life-safety decision, and must not gate such decisions.
- Production replacement of `DINOv2PatchCore` with the current distilled student checkpoints. Five of six categories perform near or below random on clean held-out images (Section 3.2).
- Any deployment without per-line recalibration. v2 thresholds are fit on `n_cal` = 15–20 labeled (normal + defective) calibration images per category (v1 used 11–14). They do not transfer to other parts, lighting, or cameras.
- Commercial use of the MVTec AD-derived weights or results. MVTec AD is licensed `CC BY-NC-SA 4.0` (non-commercial; share-alike).
- Categories other than the six listed in Section 2. Results for the other MVTec AD and VisA categories do not exist.

## 2. Datasets, provenance and licenses

Both archives are downloaded by the ingestion code and rejected unless the byte count and SHA-256 match `src/defectops/data/manifest.json`.

| Dataset | Categories used | Archive | Size (bytes) | SHA-256 | License (manifest field) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| MVTec AD | `metal_nut`, `capsule`, `cable`, `tile` | `mvtec_anomaly_detection.tar.xz` | 5,264,982,680 | `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d` | `CC BY-NC-SA 4.0` |
| VisA | `pcb1`, `pcb2` | `VisA_20220922.tar` | 1,929,840,640 | `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362` | `CC BY 4.0` |

- MVTec AD URL: `https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/resolve/main/mvtec_anomaly_detection.tar.xz` (HuggingFace LFS mirror; legacy `mydrive.ch` returned HTTP 404). Homepage: `https://www.mvtec.com/company/research/datasets/mvtec-ad`.
- VisA URL: `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar` (AWS Open Data Registry). Homepage: `https://github.com/amazon-science/spot-diff`.
- The VisA `license` field in `manifest.json` is `CC BY 4.0`, not Apache-2.0. No dataset in the manifest carries Apache-2.0.
- The MVTec mirror is third-party. The pinned SHA-256 ties it to the upstream release; the mirror operator is not an authority on the license.

**Splits and leakage controls.**
- Model fitting (PatchCore memory bank, student distillation, v1 adapter training) uses the `train` partition only (`train` contains normal images only).
- Calibration (v2 Platt scaling; v1 PAVA isotonic), thresholding, and INT8 static QDQ calibration statistics use the disjoint `cal` partition only. Reported metrics use the disjoint `test` partition. No image is in more than one partition.
- VisA images are selected through the official `split_csv/1cls.csv` file and filtered by it.
- Real held-out sizes in v2: `n_cal` = 15–20 and `n_test` = 47–60 per category (exact counts per category in Section 3). Historical v1 used `n_cal` = 11–14 and `n_test` = 46–56.
- Student distillation and v1 adapter runs used `num_train_samples: 64` normal training images per category.

**Degradation regimes.** `clean`, `S1` (`ood_s1_compound`, mild), and `S2` (`ood_s2_compound`, harsh), using the deterministic `compound` corruption from `defectops.data.ood` (`docs/decisions.md`), which keeps image and mask aligned. Calibrators and thresholds are fit on clean `cal` only, so `S1`/`S2` rows measure post-shift behavior of a pre-shift operating point.

## 3. v2 Real Held-Out Results (Platt Scaling)

Source: `artifacts/v2_real/v2_real_eval.json` (`hardware: colab_l4`, `elapsed_sec: 1634.16`, `calibrator: platt_scaling`). All numbers are four decimals as logged.

### 3.1 Baseline vs. DINOv2 PatchCore (`clean`, `S1`, `S2`, 36 rows)

Columns: calibrated threshold (`thr`), Platt slope (`slope`), image AUROC (`AUROC`), pixel AUPRO (`AUPRO`), recall at 5% FPR (`R@5%FPR`), defect F1 (`F1`), ECE (`ECE`), and false-positive rate at the calibrated threshold (`FPR@thr`).

| Category | Model | Regime | `n_cal` | `n_test` | `thr` | `slope` | `AUROC` | `AUPRO` | `R@5%FPR` | `F1` | `ECE` | `FPR@thr` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| metal_nut | `baseline_resnet18_patchcore` | clean | 15 | 47 | 0.6639 | 0.8067 | 0.9706 | 0.9571 | 0.9333 | 0.9474 | 0.0253 | 0.0000 |
| metal_nut | `baseline_resnet18_patchcore` | S1 | 15 | 47 | 0.6639 | 0.8067 | 0.9608 | 0.9336 | 0.8667 | 0.9333 | 0.0298 | 0.1176 |
| metal_nut | `baseline_resnet18_patchcore` | S2 | 15 | 47 | 0.6639 | 0.8067 | 0.8020 | 0.5086 | 0.3333 | 0.7792 | 0.0534 | 1.0000 |
| metal_nut | `dinov2_patchcore` | clean | 15 | 47 | 0.6589 | 0.6914 | 0.9902 | 0.9695 | 0.9667 | 0.9474 | 0.0413 | 0.0000 |
| metal_nut | `dinov2_patchcore` | S1 | 15 | 47 | 0.6589 | 0.6914 | 0.7529 | 0.5277 | 0.3000 | 0.7792 | 0.0426 | 1.0000 |
| metal_nut | `dinov2_patchcore` | S2 | 15 | 47 | 0.6589 | 0.6914 | 0.6294 | 0.1222 | 0.1667 | 0.7792 | 0.0924 | 1.0000 |
| capsule | `baseline_resnet18_patchcore` | clean | 15 | 48 | 0.6592 | 0.7071 | 0.7574 | 0.8581 | 0.2000 | 0.8197 | 0.1159 | 0.3333 |
| capsule | `baseline_resnet18_patchcore` | S1 | 15 | 48 | 0.6592 | 0.7071 | 0.5833 | 0.5498 | 0.1667 | 0.7692 | 0.1030 | 1.0000 |
| capsule | `baseline_resnet18_patchcore` | S2 | 15 | 48 | 0.6592 | 0.7071 | 0.6815 | 0.1666 | 0.0667 | 0.7692 | 0.1134 | 1.0000 |
| capsule | `dinov2_patchcore` | clean | 15 | 48 | 0.6547 | 0.5640 | 0.7741 | 0.8296 | 0.3333 | 0.7353 | 0.0363 | 0.7222 |
| capsule | `dinov2_patchcore` | S1 | 15 | 48 | 0.6547 | 0.5640 | 0.5926 | 0.1843 | 0.1000 | 0.7692 | 0.0590 | 1.0000 |
| capsule | `dinov2_patchcore` | S2 | 15 | 48 | 0.6547 | 0.5640 | 0.4741 | 0.0058 | 0.0333 | 0.7692 | 0.1255 | 1.0000 |
| cable | `baseline_resnet18_patchcore` | clean | 20 | 60 | 0.5061 | 1.2751 | 0.9756 | 0.9244 | 0.8667 | 0.6364 | 0.2141 | 0.0000 |
| cable | `baseline_resnet18_patchcore` | S1 | 20 | 60 | 0.5061 | 1.2751 | 0.9533 | 0.8667 | 0.8000 | 0.8727 | 0.3470 | 0.0333 |
| cable | `baseline_resnet18_patchcore` | S2 | 20 | 60 | 0.5061 | 1.2751 | 0.5456 | 0.3379 | 0.1000 | 0.6667 | 0.0696 | 1.0000 |
| cable | `dinov2_patchcore` | clean | 20 | 60 | 0.5189 | 1.3201 | 0.9500 | 0.8715 | 0.8333 | 0.5000 | 0.2072 | 0.0000 |
| cable | `dinov2_patchcore` | S1 | 20 | 60 | 0.5189 | 1.3201 | 0.6811 | 0.5921 | 0.4333 | 0.5882 | 0.0606 | 0.2000 |
| cable | `dinov2_patchcore` | S2 | 20 | 60 | 0.5189 | 1.3201 | 0.4856 | 0.2413 | 0.1333 | 0.6667 | 0.1315 | 1.0000 |
| tile | `baseline_resnet18_patchcore` | clean | 18 | 55 | 0.5953 | 1.4742 | 0.9973 | 0.9145 | 1.0000 | 0.5366 | 0.4307 | 0.0000 |
| tile | `baseline_resnet18_patchcore` | S1 | 18 | 55 | 0.5953 | 1.4742 | 0.9840 | 0.8421 | 0.8667 | 0.1818 | 0.1541 | 0.0000 |
| tile | `baseline_resnet18_patchcore` | S2 | 18 | 55 | 0.5953 | 1.4742 | 0.3973 | 0.1025 | 0.0333 | 0.7059 | 0.0950 | 1.0000 |
| tile | `dinov2_patchcore` | clean | 18 | 55 | 0.6258 | 1.8451 | 1.0000 | 0.9488 | 1.0000 | 0.8000 | 0.3937 | 0.0000 |
| tile | `dinov2_patchcore` | S1 | 18 | 55 | 0.6258 | 1.8451 | 1.0000 | 0.9220 | 1.0000 | 0.7755 | 0.3954 | 0.0000 |
| tile | `dinov2_patchcore` | S2 | 18 | 55 | 0.6258 | 1.8451 | 0.4427 | 0.1570 | 0.0333 | 0.7059 | 0.1521 | 1.0000 |
| pcb1 | `baseline_resnet18_patchcore` | clean | 20 | 60 | 0.5368 | 1.1085 | 0.8456 | 0.8902 | 0.2000 | 0.2286 | 0.2598 | 0.0333 |
| pcb1 | `baseline_resnet18_patchcore` | S1 | 20 | 60 | 0.5368 | 1.1085 | 0.8322 | 0.8431 | 0.2333 | 0.7937 | 0.2498 | 0.2667 |
| pcb1 | `baseline_resnet18_patchcore` | S2 | 20 | 60 | 0.5368 | 1.1085 | 0.7089 | 0.3895 | 0.0333 | 0.6667 | 0.0631 | 1.0000 |
| pcb1 | `dinov2_patchcore` | clean | 20 | 60 | 0.5601 | 1.4840 | 0.8667 | 0.8764 | 0.2333 | 0.1818 | 0.2519 | 0.0000 |
| pcb1 | `dinov2_patchcore` | S1 | 20 | 60 | 0.5601 | 1.4840 | 0.8622 | 0.8536 | 0.2333 | 0.3590 | 0.2674 | 0.0667 |
| pcb1 | `dinov2_patchcore` | S2 | 20 | 60 | 0.5601 | 1.4840 | 0.2611 | 0.0239 | 0.0000 | 0.6667 | 0.1315 | 1.0000 |
| pcb2 | `baseline_resnet18_patchcore` | clean | 20 | 60 | 0.5230 | 0.7877 | 0.7733 | 0.5636 | 0.2333 | 0.2778 | 0.0982 | 0.0333 |
| pcb2 | `baseline_resnet18_patchcore` | S1 | 20 | 60 | 0.5230 | 0.7877 | 0.7511 | 0.3273 | 0.4333 | 0.3684 | 0.0131 | 0.0333 |
| pcb2 | `baseline_resnet18_patchcore` | S2 | 20 | 60 | 0.5230 | 0.7877 | 0.6400 | 0.3207 | 0.1667 | 0.6667 | 0.0611 | 1.0000 |
| pcb2 | `dinov2_patchcore` | clean | 20 | 60 | 0.5126 | 0.5295 | 0.8322 | 0.2882 | 0.3667 | 0.2286 | 0.1579 | 0.0333 |
| pcb2 | `dinov2_patchcore` | S1 | 20 | 60 | 0.5126 | 0.5295 | 0.7389 | 0.1364 | 0.2667 | 0.3243 | 0.0925 | 0.0333 |
| pcb2 | `dinov2_patchcore` | S2 | 20 | 60 | 0.5126 | 0.5295 | 0.2233 | 0.0381 | 0.0000 | 0.6667 | 0.0607 | 1.0000 |

**Summary across the 6 categories (unweighted mean):**

| Regime | Metric | `baseline_resnet18_patchcore` | `dinov2_patchcore` | Category wins (`DINOv2` / `R18`) |
| :--- | :--- | ---: | ---: | :--- |
| clean | Image AUROC | 0.8866 | 0.9022 | 5 / 1 |
| clean | Pixel AUPRO | 0.8513 | 0.7973 | 2 / 4 |
| S1 | Image AUROC | 0.8441 | 0.7713 | 3 / 3 |
| S2 | Image AUROC | 0.6292 | 0.4194 | 1 / 5 |

Key findings from v2:
- **Calibration sanity restored.** Platt scaling eliminated the v1 `threshold = 1.0` saturation artifact (v2 thresholds sit in `0.5061–0.6639`, slopes in `0.5295–1.8451`).
- **DINOv2 does not dominate ResNet-18 PatchCore.** DINOv2 wins clean image AUROC on 5/6 categories (`cable` is the exception), but ResNet-18 PatchCore achieves higher clean pixel AUPRO on 4/6 categories (notably `pcb2`: `0.5636` vs `0.2882`). Under `S1` compound shift, ResNet-18 preserves higher mean AUROC (`0.8441` vs `0.7713`) and AUPRO on 4/6 categories. Under `S2`, ResNet-18 beats DINOv2 on 5/6 categories for both AUROC and AUPRO.
- **Harsh shift still breaks the operating point.** Under `S2`, `FPR@thr` is `1.0000` in all 12/12 rows (every normal image flagged). On `capsule`, `dinov2_patchcore` also shows elevated clean `FPR@thr` (`0.7222`) even though its ECE is `0.0363`.
- **Single-point ranking caution.** With `n_cal` = 15–20 and `n_test` = 47–60, gaps of a few hundredths fall inside small-sample variance.

### 3.2 Real Student ONNX Accuracy (`clean`, 18 rows)

Source: `artifacts/v2_real/v2_real_eval.json["student_rows"]` (18 clean rows shown below; the JSON also retains 36 `S1`/`S2` rows, 54 student rows total).

| Category | Model | `n_cal` | `n_test` | `thr` | `slope` | `AUROC` | `AUPRO` | `R@5%FPR` | `F1` | `ECE` | `FPR@thr` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| metal_nut | `student_fp32` | 15 | 47 | 0.6901 | 0.1430 | 0.4294 | 0.1422 | 0.0000 | 0.0606 | 0.0293 | 0.1176 |
| metal_nut | `student_fp16` | 15 | 47 | 0.6901 | 0.1433 | 0.4314 | 0.1417 | 0.0000 | 0.0606 | 0.0294 | 0.1176 |
| metal_nut | `student_int8` | 15 | 47 | 0.6988 | 0.2226 | 0.3843 | 0.1409 | 0.0000 | 0.3158 | 0.0351 | 0.1176 |
| capsule | `student_fp32` | 15 | 48 | 0.6711 | 0.3090 | 0.3463 | 0.1699 | 0.0000 | 0.0606 | 0.0396 | 0.1111 |
| capsule | `student_fp16` | 15 | 48 | 0.6718 | 0.3117 | 0.3463 | 0.1709 | 0.0000 | 0.0606 | 0.0395 | 0.1111 |
| capsule | `student_int8` | 15 | 48 | 0.6453 | 0.7815 | 0.3324 | 0.1670 | 0.0000 | 0.3600 | 0.1604 | 0.6111 |
| cable | `student_fp32` | 20 | 60 | 0.5092 | 0.0613 | 0.5067 | 0.1630 | 0.1000 | 0.1714 | 0.0396 | 0.0667 |
| cable | `student_fp16` | 20 | 60 | 0.5081 | 0.0539 | 0.5067 | 0.1625 | 0.1000 | 0.1714 | 0.0388 | 0.0667 |
| cable | `student_int8` | 20 | 60 | 0.5435 | 0.3822 | 0.4622 | 0.1840 | 0.0000 | 0.0000 | 0.0387 | 0.0000 |
| tile | `student_fp32` | 18 | 55 | 0.6736 | 0.7047 | 0.5093 | 0.2716 | 0.0667 | 0.0000 | 0.0504 | 0.0000 |
| tile | `student_fp16` | 18 | 55 | 0.6730 | 0.7018 | 0.5093 | 0.2717 | 0.0667 | 0.0000 | 0.0503 | 0.0000 |
| tile | `student_int8` | 18 | 55 | 0.6740 | 0.7445 | 0.5153 | 0.2809 | 0.0667 | 0.1250 | 0.0406 | 0.0000 |
| pcb1 | `student_fp32` | 20 | 60 | 0.5000 | 0.0000 | 0.5067 | 0.2800 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| pcb1 | `student_fp16` | 20 | 60 | 0.5000 | 0.0000 | 0.5044 | 0.2807 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| pcb1 | `student_int8` | 20 | 60 | 0.5000 | 0.0000 | 0.4667 | 0.2678 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| pcb2 | `student_fp32` | 20 | 60 | 0.5000 | 0.0000 | 0.8200 | 0.1125 | 0.3333 | 0.0000 | 0.0000 | 0.0000 |
| pcb2 | `student_fp16` | 20 | 60 | 0.5000 | 0.0000 | 0.8222 | 0.1124 | 0.3333 | 0.0000 | 0.0000 | 0.0000 |
| pcb2 | `student_int8` | 20 | 60 | 0.5420 | 0.3156 | 0.6667 | 0.1229 | 0.0000 | 0.4348 | 0.1505 | 0.2000 |

**Disclosure (do not deploy).** Distilling the `0.223 MB` (`base_channels=16`) student on only 64 normal images per category for 12 epochs severely underfit or collapsed:
- On 5/6 categories (`metal_nut`, `capsule`, `cable`, `tile`, `pcb1`), clean image AUROC falls in `0.3324–0.5153` and pixel AUPRO in `0.1409–0.2809`.
- On `pcb2`, clean image AUROC starts at `0.8200` (FP32) / `0.8222` (FP16) and drops to `0.6667` under static QDQ INT8 (`-0.1533` AUROC drop), with pixel AUPRO `0.1125–0.1229`.
- All three `pcb1` variants and `pcb2` FP32/FP16 logged degenerate calibrator parameters (`platt_slope = 0.0000`, `threshold = 0.5000`, `defect_f1 = 0.0000`, `ece = 0.0000`, `fpr_at_threshold = 0.0000`).
- This student is **not** production-ready as a replacement for `DINOv2PatchCore` (or `baseline_resnet18_patchcore`). It demonstrates export, quantization, and serving mechanics only until re-trained with higher capacity and more normal data.

### 3.3 Balanced v2 failure sample (counts only)

Source: `artifacts/v2_real/v2_failures_balanced.json` (`count: 47`, all entries from `dinov2_patchcore`):
- By error type: `24` false positives (`FP`), `23` false negatives (`FN`).
- By regime: `24` `ood_s2_compound` (all `FP`, 4 per category), `20` `clean` (all `FN`), `3` `ood_s1_compound` (all `FN`: 2 `tile`, 1 `pcb1`).

## 4. ONNX Runtime CPU Latency and True Isolated Memory

### 4.1 True isolated PyTorch-free ONNX Runtime CPU benchmark

Source: `artifacts/v2_real/local_isolated_ort_bench.json`. Executed in a clean subprocess without importing PyTorch (`torch_loaded: false`) on `Windows-x86_64-CPU-isolated-ORT`. These are the authoritative memory numbers for the PyTorch-free CPU serving path.

| Variant | Size (MB) | p50 (ms) | p95 (ms) | FPS | Peak RSS (MB) | `torch_loaded` | ONNX SHA-256 (prefix) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `student_fp32` | 0.2228 | 6.127 | 6.833 | 161.68 | 92.17 | `false` | `a642cd02e3c2da38` |
| `student_fp16` | 0.1229 | 6.468 | 7.511 | 156.71 | 92.31 | `false` | `e6ae33a3a94f544a` |
| `student_int8` | 0.1147 | 5.204 | 5.717 | 194.23 | 79.05 | `false` | `f81a7732b724d59c` |

Note: ONNX graph sizes match the `0.223 MB` FP32 / `0.115 MB` INT8 footprint (44.8% size reduction for FP16, 48.5% for INT8). INT8 reduces p50 latency from `6.127 ms` to `5.204 ms` (`+20.1%` FPS) and peak RSS from `92.17 MB` to `79.05 MB`.

### 4.2 Why the Colab Linux subprocess RSS (`2442.47 MB`) is invalid

Source: `artifacts/v2_real/v2_distill_bench.json["isolated_ort_bench"]` (`Linux-x86_64-CPU-isolated-ORT`, same ONNX SHA-256 hashes as Section 4.1).

| Variant | Size (MB) | p50 (ms) | p95 (ms) | FPS | Logged `isolated_ort_peak_rss_mb` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `student_fp32` | 0.2228 | 6.274 | 6.388 | 159.07 | 2442.47 |
| `student_fp16` | 0.1229 | 6.398 | 6.530 | 156.12 | 2442.47 |
| `student_int8` | 0.1147 | 4.551 | 6.243 | 197.81 | 2442.47 |

Latency on Linux x86_64 matches Windows closely (`4.551–6.398 ms` p50). However, `isolated_ort_peak_rss_mb` reports an identical `2442.47 MB` for all three variants because `resource.getrusage` inside a subprocess forked from the Colab Python kernel inherits the parent process's `ru_maxrss` high-water mark (which already had PyTorch and DINOv2 resident). Use the local PyTorch-free measurements (`92.17 / 92.31 / 79.05 MB` in Section 4.1) for deployment sizing.

## 5. Compute-Unit Ledger and v2 Distillation Runs

### 5.1 Combined Colab CU ledger

| Item | CU | Notes |
| :--- | ---: | :--- |
| v1 P3 teacher adapter runs (6 categories) | 0.0745 | Sum of `actual_cu_spent` in `artifacts/colab_p3_p4/summaries/` |
| v1 P3 pre-flight smoke | 0.0032 | Included in `p3_cu_total` (`real_eval.json`) |
| **v1 P3 subtotal** | **0.0777** | Preserved from `real_eval.json` |
| v2 real student distillation (6 categories) | 0.2076 | Sum of `actual_cu_spent` in `artifacts/v2_real/v2_distill_bench.json` |
| **Combined total** | **0.2853** | **`0.2853 / 350.0` CUs (`0.08%` of budget; exact `0.0815%`)** |

### 5.2 v2 real student distillation summaries

Source: `artifacts/v2_real/v2_distill_bench.json["distill_summaries"]`. Environment: `hardware: colab_l4`, `device: cuda`, `seed: 42`, `preflight_only: false`, `epochs_requested: 12`, total distillation runtime `155.18 s`.

| Category | Epochs | `num_train_samples` | `initial_loss` | `final_loss` | `runtime_sec` | `actual_cu_spent` | `checkpoint_sha256` (prefix) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| metal_nut | 12 | 64 | 11.9059 | 3.2043 | 26.62 | 0.0356 | `263ba49d938c6dff` |
| capsule | 12 | 64 | 10.5312 | 3.4126 | 25.71 | 0.0344 | `0024946514971b46` |
| cable | 12 | 64 | 12.7018 | 3.3729 | 25.57 | 0.0342 | `2102737f2987d992` |
| tile | 12 | 64 | 10.1224 | 2.6455 | 25.92 | 0.0347 | `2bcbfa34925e8329` |
| pcb1 | 12 | 64 | 9.0407 | 3.2867 | 25.63 | 0.0343 | `336bbfe9c2592a31` |
| pcb2 | 12 | 64 | 12.3563 | 3.4177 | 25.72 | 0.0344 | `24a59add3f192a57` |

## 6. Serving

The `serve` image runs `defectops serve --host 0.0.0.0 --port 8000 --artifacts-dir /artifacts/serve` as `USER 10001:10001`, on a `python:3.10-slim` runtime stage pinned by digest. `/opt/venv` and `/artifacts/serve` are root-owned and read-only to the runtime user. The runtime has no PyTorch; it loads the ONNX files and `serve_manifest.json`, which pins each filename and SHA-256 and runs a dummy-tensor self-check per variant before reporting ready. A container healthcheck calls `/ready`.

**What the image actually ships.** The `artifact-builder` stage runs `defectops serve --prepare-only` and generates seeded, reproducible FP32/FP16/INT8 ONNX artifacts at image build time. It does not embed the Colab-trained teacher checkpoints or the v2 distilled `student_*.onnx` files from Section 4.1.

## 7. Failure summary and blind spots

- **`S2` compound false-positive collapse persists under Platt scaling.** All 12/12 `S2` rows in v2 report `FPR@thr = 1.0000` for both `baseline_resnet18_patchcore` and `dinov2_patchcore`. High AUROC on a category does not guarantee a usable shifted threshold.
- **Distilled student underfit/collapse.** A `0.223 MB` (`base_channels=16`) student trained on 64 normal images/category fails to generalize on 5/6 categories (`0.3324–0.5153` clean AUROC) and loses `0.1533` AUROC on `pcb2` under INT8 quantization (`0.8200` to `0.6667`).
- **Degenerate student calibrator fits.** Five of eighteen clean student rows (`pcb1` FP32/FP16/INT8, `pcb2` FP32/FP16) produced `platt_slope = 0.0000` and `threshold = 0.5000`, yielding `defect_f1 = 0.0000` and `fpr_at_threshold = 0.0000`.
- **Small calibration and test sets.** `n_cal` = 15–20 and `n_test` = 47–60 per category yield wide variance on `FPR@thr`, `defect_f1`, and `ECE`.
- **Single seed.** All runs use seed 42; there are no confidence intervals.
- **Weak pixel localization on `pcb2`.** DINOv2 clean pixel AUPRO is `0.2882` vs `0.5636` for ResNet-18 PatchCore.
- **No CUDA ONNX Runtime latency row.** All ONNX Runtime benchmarks in this card are CPU-only (`Windows-x86_64-CPU-isolated-ORT` and `Linux-x86_64-CPU-isolated-ORT`).

## 8. Historical v1 Reference (PAVA Isotonic & Synthetic Adapter)

This section preserves the earlier v1 Colab P3/P4 runs for regression tracking and audit continuity. Do not mix these numbers with the v2 primary tables in Section 3.

**Environment.** Google Colab, NVIDIA L4, 22.03 GB VRAM, PyTorch `2.14.1+cu130`, seed 42, backbone `dinov2_vits14`, calibrator PAVA isotonic (`artifacts/colab_p3_p4/real_eval.json`, `p3_p4_summary.json`, `failures.json`).

### 8.1 Historical v1 P3 teacher adapter runs

| Category | Epochs | `num_train_samples` | `initial_loss` | `final_loss` | `step_time_sec` | `runtime_sec` | `actual_cu_spent` | `checkpoint_sha256` (prefix) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| metal_nut | 10 | 64 | 2.1142644062638283 | 0.24988542404025793 | 0.060357576937498436 | 9.252975191000019 | 0.0124 | `e02e16ce1f8989e1` |
| capsule | 10 | 64 | 2.1030600517988205 | 0.22953171096742153 | 0.05905237843749944 | 9.242674848999968 | 0.0124 | `ddffadd041369890` |
| cable | 10 | 64 | 2.126601494848728 | 0.27539051696658134 | 0.05865006399999828 | 9.214359711000043 | 0.0123 | `c17a10ea0be3b0eb` |
| tile | 10 | 64 | 2.0453813821077347 | 0.24419392691925168 | 0.05942435412499947 | 9.303176613000005 | 0.0125 | `2b26fd5f2f1cc30f` |
| pcb1 | 10 | 64 | 2.1021223217248917 | 0.402434004470706 | 0.058981025874999204 | 9.312817214000006 | 0.0125 | `aa8ff981d3a2efd3` |
| pcb2 | 10 | 64 | 2.0752113461494446 | 0.9324373304843903 | 0.058651086437500055 | 9.236952024999937 | 0.0124 | `d22156fe76a032a7` |

v1 P3 ledger: `0.0745` (six runs) + `0.0032` (pre-flight smoke) = **`0.0777` CU** (`p3_cu_total` in `real_eval.json`, cap `250.0` CU for P3 / `350.0` overall).

### 8.2 Historical v1 student distillation smoke (4 synthetic samples)

From `artifacts/colab_p3_p4/summaries/metal_nut_distill_summary.json`: `metal_nut`, `epochs_completed: 5`, `num_train_samples: 4` (synthetic smoke samples, not real images), loss `20.30821990966797` to `4.264534950256348`, `runtime_sec: 0.6200620010000648`, `hardware: local_rtx3080` (tagging error while running on Colab `cuda`), `actual_cu_spent: 0.0`, checkpoint prefix `e94ac2606d218784`. Superseded by v2 real distillation (Section 5.2).

### 8.3 Historical v1 held-out ablation (PAVA isotonic, 36 rows)

Source: `artifacts/colab_p3_p4/real_eval.json`. `threshold` is `1.0` in 33/36 rows (`0.8333` in the 3 `pcb2` `dinov2_patch_adapter` rows). Full v1 failure breakdown: [docs/failures.md](docs/failures.md) (`627` total failures in `artifacts/colab_p3_p4/failures.json`; top 50 retained, all FP: `capsule` `S2` 19, `capsule` `S1` 17, `metal_nut` `S2` 8, `capsule` `clean` 6).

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

### 8.4 Historical v1 ONNX smoke Pareto benchmark & synthetic CI baseline

Source: `artifacts/colab_p3_p4/p3_p4_summary.json` (`Linux-x86_64-CPU`, 5 warmup / 30 timed runs, `peak_rss_mb: 2549.23` from parent Colab PyTorch process):

| Variant | Size (MB) | p50 (ms) | p95 (ms) | FPS | ONNX SHA-256 (prefix) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `student_fp32` | 0.223 | 6.531 | 6.664 | 153.01 | `c277648a4009969e` |
| `student_fp16` | 0.123 | 6.435 | 6.603 | 155.13 | `bff10f4517ee9dd1` |
| `student_int8` | 0.115 | 6.213 | 6.359 | 160.93 | `b475dfa2c10b906b` |

Offline synthetic CI fixture baseline (`make eval`, procedurally generated `val` split, not comparable to real MVTec AD/VisA rows):

| Source | Model | Split | Clean AUROC | Clean AUPRO | Clean R@5%FPR | Clean ECE | S1 AUROC |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Synthetic CI fixture baseline | `baseline_resnet18_patchcore` | synthetic `val` | 0.8611 | 0.6870 | 0.8333 | 0.1661 | 0.5556 |

## 9. Reproduce and verify

- Data integrity: manifest SHA-256 values in Section 2 are enforced by the ingestion code.
- v2 real evaluation artifacts: `artifacts/v2_real/v2_real_eval.json`, `artifacts/v2_real/v2_distill_bench.json`, `artifacts/v2_real/local_isolated_ort_bench.json`, `artifacts/v2_real/v2_failures_balanced.json`.
- Teacher training (v1 adapter): `notebooks/colab_train_dinov2.ipynb` (delegates to `defectops.train.runner`, with Epoch-1 CU pre-flight).
- CI baseline: `make eval` (zero-leakage ResNet-18 PatchCore on synthetic `val`, pre-registered gates).
- Design rationale and gate thresholds: [docs/decisions.md](docs/decisions.md).
