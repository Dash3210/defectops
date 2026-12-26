# Failure analysis

## v2 Balanced Real Failure Analysis (`dinov2_patchcore`, Platt Scaling, 47 records)

- **47** balanced real misclassifications (`FP` and `FN`) are itemized across all **6** categories (`metal_nut`, `capsule`, `cable`, `tile`, `pcb1`, `pcb2`) for `dinov2_patchcore` under **Platt scaling**.
- Sources (tracked): [`v2_failures_balanced.json`](../artifacts/v2_real/v2_failures_balanced.json), [`v2_real_eval.json`](../artifacts/v2_real/v2_real_eval.json), [`v2_distill_bench.json`](../artifacts/v2_real/v2_distill_bench.json). Hardware: `colab_l4` (`elapsed_sec: 1634.16`).
- **Thumbnails:** all **47** records include embedded `96×96` JPEG thumbnails (`thumb_jpg_b64`) in [`v2_failures_balanced.json`](../artifacts/v2_real/v2_failures_balanced.json), rendered visually in [`docs/index.html`](index.html).
- **Why this replaced the v1 log:** in v1, isotonic (PAVA) regression on `n_cal = 11–14` saturated at `threshold = 1.0` on 33/36 rows, causing `top_50` to tie at `residual = 1.0` with 50 `FP`s from only `metal_nut` and `capsule`. Platt scaling removed that `threshold = 1.0` cliff (all 6 operating thresholds now lie in `0.5126–0.6589`) and surfaced real `FP` and `FN` failures in every single category.
- **What Platt scaling did not fix:** under `ood_s2_compound`, `dinov2_patchcore` still collapses to `fpr_at_threshold = 1.0` across all 6 categories (and `ood_s1_compound` hits `1.0` on `metal_nut` and `capsule`). `capsule` also has `clean` `fpr_at_threshold = 0.7222`. All 24 logged `FP`s come from `ood_s2_compound`; the 23 logged `FN`s comprise 20 `clean` and 3 `ood_s1_compound` (`tile/test/glue_strip/016.png`, `tile/test/gray_stroke/003.png`, `pcb1/Data/Images/Anomaly/013.JPG`).

### Category breakdown (`dinov2_patchcore`, clean metrics + logged FP/FN counts)

| category | FP count | FN count | Clean AUROC | Clean AUPRO | Clean F1 | Clean ECE | Platt thr |
| -------- | -------- | -------- | ----------- | ----------- | -------- | --------- | --------- |
| tile | 4 | 4 | 1.0000 | 0.9488 | 0.8000 | 0.3937 | 0.6258 |
| cable | 4 | 4 | 0.9500 | 0.8715 | 0.5000 | 0.2072 | 0.5189 |
| pcb1 | 4 | 4 | 0.8667 | 0.8764 | 0.1818 | 0.2519 | 0.5601 |
| pcb2 | 4 | 4 | 0.8322 | 0.2882 | 0.2286 | 0.1579 | 0.5126 |
| capsule | 4 | 4 | 0.7741 | 0.8296 | 0.7353 | 0.0363 | 0.6547 |
| metal_nut | 4 | 3 | 0.9902 | 0.9695 | 0.9474 | 0.0413 | 0.6589 |

Note: `tile` clean `image_auroc` is `1.0000` (perfect ranking), yet Platt threshold `0.6258` still produces `clean` `FN`s (`defect_f1 = 0.8000`, `ece = 0.3937`). `cable`, `pcb1`, and `pcb2` show the same threshold conservatism (`clean` `fpr_at_threshold` `0.0000–0.0333`, `defect_f1` `0.1818–0.5000`).

### `StudentDefectNet` distillation failure mode (honest assessment)

In v2, `StudentDefectNet` (`0.223 MB` FP32 / `0.123 MB` FP16 / `0.115 MB` INT8 in isolated ONNX Runtime) was distilled on all 6 categories from **64 normal images** for 12 epochs (`final_loss` **2.6455–3.4177**, see [`v2_distill_bench.json`](../artifacts/v2_real/v2_distill_bench.json)). **5 of 6 categories underfit or collapsed** to near- or below-chance ranking on real held-out `clean` images (`student_fp32` `image_auroc`: `metal_nut` 0.4294, `capsule` 0.3463, `cable` 0.5067, `tile` 0.5093, `pcb1` 0.5067; `pixel_aupro` 0.1422–0.2800). `pcb1` collapsed to a flat predictor (`platt_slope = 0.0`, `defect_f1 = 0.0`, `ece = 0.0` across `fp32`, `fp16`, and `int8`). Even `pcb2` (`student_fp32` `image_auroc = 0.8200`, `student_fp16` `0.8222`, `student_int8` `0.6667`) collapsed at calibration (`platt_slope = 0.0`, `defect_f1 = 0.0` on `fp32`/`fp16`) with weak localization (`pixel_aupro` 0.1125–0.1229). Do not deploy the distilled `0.223 MB` student as a defect detector without scaling training data, teacher-student capacity, and distillation epochs.

### Full verbatim v2 failure log (47 records from `v2_failures_balanced.json`)

All **47** entries in file order. `96×96` JPEG thumbnails are embedded in `artifacts/v2_real/v2_failures_balanced.json` and rendered visually in `docs/index.html`. `label = 0` is a normal part; `label = 1` is a defective part.

| category | regime | error_type | relpath | label | pred | raw_score | prob_cal | threshold | residual |
| -------- | ------ | ---------- | ------- | ----- | ---- | --------- | -------- | --------- | -------- |
| metal_nut | ood_s2_compound | FP | `metal_nut/test/good/017.png` | 0 | 1 | 0.7784 | 0.7002 | 0.6589 | 0.7002 |
| metal_nut | ood_s2_compound | FP | `metal_nut/test/good/011.png` | 0 | 1 | 0.7701 | 0.699 | 0.6589 | 0.699 |
| metal_nut | ood_s2_compound | FP | `metal_nut/test/good/016.png` | 0 | 1 | 0.7627 | 0.6979 | 0.6589 | 0.6979 |
| metal_nut | ood_s2_compound | FP | `metal_nut/test/good/018.png` | 0 | 1 | 0.7569 | 0.6971 | 0.6589 | 0.6971 |
| metal_nut | clean | FN | `metal_nut/test/color/005.png` | 1 | 0 | 0.4233 | 0.6463 | 0.6589 | 0.3537 |
| metal_nut | clean | FN | `metal_nut/test/color/000.png` | 1 | 0 | 0.4797 | 0.6551 | 0.6589 | 0.3449 |
| metal_nut | clean | FN | `metal_nut/test/color/004.png` | 1 | 0 | 0.5017 | 0.6586 | 0.6589 | 0.3414 |
| capsule | ood_s2_compound | FP | `capsule/test/good/011.png` | 0 | 1 | 1.139 | 0.753 | 0.6547 | 0.753 |
| capsule | ood_s2_compound | FP | `capsule/test/good/005.png` | 0 | 1 | 1.1384 | 0.7529 | 0.6547 | 0.7529 |
| capsule | ood_s2_compound | FP | `capsule/test/good/013.png` | 0 | 1 | 1.1353 | 0.7526 | 0.6547 | 0.7526 |
| capsule | ood_s2_compound | FP | `capsule/test/good/010.png` | 0 | 1 | 1.1344 | 0.7525 | 0.6547 | 0.7525 |
| capsule | clean | FN | `capsule/test/crack/021.png` | 1 | 0 | 0.277 | 0.6521 | 0.6547 | 0.3479 |
| capsule | clean | FN | `capsule/test/faulty_imprint/001.png` | 1 | 0 | 0.2875 | 0.6535 | 0.6547 | 0.3465 |
| capsule | clean | FN | `capsule/test/faulty_imprint/002.png` | 1 | 0 | 0.2894 | 0.6537 | 0.6547 | 0.3463 |
| capsule | clean | FN | `capsule/test/crack/016.png` | 1 | 0 | 0.2925 | 0.6541 | 0.6547 | 0.3459 |
| cable | ood_s2_compound | FP | `cable/test/good/017.png` | 0 | 1 | 1.0354 | 0.6279 | 0.5189 | 0.6279 |
| cable | ood_s2_compound | FP | `cable/test/good/028.png` | 0 | 1 | 1.0286 | 0.6258 | 0.5189 | 0.6258 |
| cable | ood_s2_compound | FP | `cable/test/good/012.png` | 0 | 1 | 1.0283 | 0.6257 | 0.5189 | 0.6257 |
| cable | ood_s2_compound | FP | `cable/test/good/015.png` | 0 | 1 | 1.0196 | 0.6231 | 0.5189 | 0.6231 |
| cable | clean | FN | `cable/test/cable_swap/000.png` | 1 | 0 | 0.498 | 0.4536 | 0.5189 | 0.5464 |
| cable | clean | FN | `cable/test/cable_swap/006.png` | 1 | 0 | 0.5005 | 0.4544 | 0.5189 | 0.5456 |
| cable | clean | FN | `cable/test/cable_swap/011.png` | 1 | 0 | 0.5318 | 0.4647 | 0.5189 | 0.5353 |
| cable | clean | FN | `cable/test/cable_swap/007.png` | 1 | 0 | 0.5322 | 0.4648 | 0.5189 | 0.5352 |
| tile | ood_s2_compound | FP | `tile/test/good/026.png` | 0 | 1 | 1.0931 | 0.7131 | 0.6258 | 0.7131 |
| tile | ood_s2_compound | FP | `tile/test/good/009.png` | 0 | 1 | 1.0847 | 0.7099 | 0.6258 | 0.7099 |
| tile | ood_s2_compound | FP | `tile/test/good/011.png` | 0 | 1 | 1.074 | 0.7058 | 0.6258 | 0.7058 |
| tile | ood_s2_compound | FP | `tile/test/good/030.png` | 0 | 1 | 1.0729 | 0.7053 | 0.6258 | 0.7053 |
| tile | clean | FN | `tile/test/gray_stroke/002.png` | 1 | 0 | 0.6639 | 0.5295 | 0.6258 | 0.4705 |
| tile | ood_s1_compound | FN | `tile/test/glue_strip/016.png` | 1 | 0 | 0.698 | 0.5452 | 0.6258 | 0.4548 |
| tile | clean | FN | `tile/test/gray_stroke/003.png` | 1 | 0 | 0.7125 | 0.5518 | 0.6258 | 0.4482 |
| tile | ood_s1_compound | FN | `tile/test/gray_stroke/003.png` | 1 | 0 | 0.7156 | 0.5532 | 0.6258 | 0.4468 |
| pcb1 | ood_s2_compound | FP | `pcb1/Data/Images/Normal/0306.JPG` | 0 | 1 | 0.9963 | 0.636 | 0.5601 | 0.636 |
| pcb1 | ood_s2_compound | FP | `pcb1/Data/Images/Normal/0940.JPG` | 0 | 1 | 0.9948 | 0.6354 | 0.5601 | 0.6354 |
| pcb1 | ood_s2_compound | FP | `pcb1/Data/Images/Normal/0869.JPG` | 0 | 1 | 0.9869 | 0.6327 | 0.5601 | 0.6327 |
| pcb1 | ood_s2_compound | FP | `pcb1/Data/Images/Normal/0629.JPG` | 0 | 1 | 0.987 | 0.6327 | 0.5601 | 0.6327 |
| pcb1 | clean | FN | `pcb1/Data/Images/Anomaly/021.JPG` | 1 | 0 | 0.7423 | 0.5451 | 0.5601 | 0.4549 |
| pcb1 | clean | FN | `pcb1/Data/Images/Anomaly/024.JPG` | 1 | 0 | 0.7439 | 0.5457 | 0.5601 | 0.4543 |
| pcb1 | ood_s1_compound | FN | `pcb1/Data/Images/Anomaly/013.JPG` | 1 | 0 | 0.7443 | 0.5458 | 0.5601 | 0.4542 |
| pcb1 | clean | FN | `pcb1/Data/Images/Anomaly/016.JPG` | 1 | 0 | 0.7476 | 0.5471 | 0.5601 | 0.4529 |
| pcb2 | ood_s2_compound | FP | `pcb2/Data/Images/Normal/0617.JPG` | 0 | 1 | 0.9476 | 0.567 | 0.5126 | 0.567 |
| pcb2 | ood_s2_compound | FP | `pcb2/Data/Images/Normal/0159.JPG` | 0 | 1 | 0.9326 | 0.5651 | 0.5126 | 0.5651 |
| pcb2 | ood_s2_compound | FP | `pcb2/Data/Images/Normal/0869.JPG` | 0 | 1 | 0.9313 | 0.5649 | 0.5126 | 0.5649 |
| pcb2 | ood_s2_compound | FP | `pcb2/Data/Images/Normal/0968.JPG` | 0 | 1 | 0.9309 | 0.5649 | 0.5126 | 0.5649 |
| pcb2 | clean | FN | `pcb2/Data/Images/Anomaly/033.JPG` | 1 | 0 | 0.3721 | 0.4913 | 0.5126 | 0.5087 |
| pcb2 | clean | FN | `pcb2/Data/Images/Anomaly/015.JPG` | 1 | 0 | 0.3732 | 0.4914 | 0.5126 | 0.5086 |
| pcb2 | clean | FN | `pcb2/Data/Images/Anomaly/032.JPG` | 1 | 0 | 0.3758 | 0.4917 | 0.5126 | 0.5083 |
| pcb2 | clean | FN | `pcb2/Data/Images/Anomaly/021.JPG` | 1 | 0 | 0.3774 | 0.492 | 0.5126 | 0.508 |

---

## Historical v1 Reference (PAVA Saturation)

### Scope and provenance

- **627** image-level misclassifications (`FP` / `FN`) were logged across **36** real held-out evaluations: **6** categories (`metal_nut`, `capsule`, `cable`, `tile`, `pcb1`, `pcb2`) x **2** models (`dinov2_patch_adapter`, `dinov2_tiled_sahi`) x **3** regimes (`clean`, `ood_s1_compound`, `ood_s2_compound`).
- Each evaluation uses **n = 46-56** held-out test images per category (`n_test`: metal_nut 46, capsule 47, tile 55, cable 56, pcb1 56, pcb2 56). The isotonic calibration split (`cal`, `n_cal` = 11-14) is disjoint from the `test` split.
- Hardware: Colab NVIDIA L4. Compute spent: **0.0777** of **350.0** compute units (`p3_cu_total` in `real_eval.json`).
- Sources (tracked, small JSON): [`failures.json`](../artifacts/colab_p3_p4/failures.json), [`real_eval.json`](../artifacts/colab_p3_p4/real_eval.json), [`p3_p4_summary.json`](../artifacts/colab_p3_p4/p3_p4_summary.json). Training summaries come from `artifacts/checkpoints/p3_dinov2/*_train_summary.json` and the distillation summary from `artifacts/colab_p3_p4/ckpt/metal_nut_distill_summary.json`; both locations are gitignored, so those figures can be checked only against a local or Colab copy.
- Raw dataset images are gitignored, so this page has no image thumbnails. Every case below is identified by `relpath` only.

> **Read this first: only 50 of the 627 failures are itemized.** `failures.json` stores `total_failures` plus a `top_50` list ranked by residual. All 50 entries have `residual = 1.0`, so the ranking is a tie and the list is the first 50 tied rows, not a representative sample. It contains only `metal_nut` (8) and `capsule` (42), all `FP`, zero `FN`. The other 577 failures, including every `cable`, `tile`, `pcb1` and `pcb2` failure, are known only through the aggregate metrics in `real_eval.json`. Counts for those categories are inferred from `fpr_at_threshold`, not read from a per-image log.

### Failure taxonomy

Groups are built from the `top_50` entries and the 36 rows of `real_eval.json`. Metrics are quoted exactly as logged.

| # | Failure mode | Evidence | Status |
| - | ------------ | -------- | ------ |
| 1 | **OOD `S2` compound false-positive collapse** | `fpr_at_threshold = 1.0000` on 9 of 12 `ood_s2_compound` evaluations: `capsule` (both models), `cable` (both), `tile` (both), `pcb1` (both) and `pcb2` `tiled_sahi`. `ece` on those 9 = 0.4043-0.5000 (`capsule` 0.4043, `tile` 0.4909, `cable` / `pcb1` / `pcb2` 0.5000). Every normal part is flagged `pred = 1`. `metal_nut` is partial: `fpr_at_threshold` 0.3333 (`patch_adapter`) and 0.1111 (`tiled_sahi`), 8 itemized FPs (rows 1-8 below). `pcb2` `patch_adapter` is the exception at `fpr = 0.0`, but only because it predicts almost nothing positive (see 4). | Measured. Cause (calibrator saturation vs. real feature shift) not isolated. |
| 2 | **OOD `S1` distribution-shift threshold drift** | The isotonic calibrator and its threshold come from clean `cal` data. Under `ood_s1_compound` (gamma / blur / rotation shift) `fpr_at_threshold` rises: `capsule` 0.4737 (`patch_adapter`) and 0.8421 (`tiled_sahi`); `pcb1` `tiled_sahi` 0.4286 (`patch_adapter` 0.1429); `pcb2` `tiled_sahi` 0.2857; `cable` 0.1786 / 0.0714. `tile` and `metal_nut` stay at 0.0. 17 of the 50 itemized FPs are `capsule` `S1` (rows 10-18 and 43-50). | Measured. `capsule` `AUROC` also falls to 0.4981 / 0.4643 (below chance), so recalibration alone would not fix it. |
| 3 | **Clean-regime surface false positives on `capsule`** (specular reflection is a hypothesis) | `capsule` `clean` `fpr_at_threshold` = 0.0526 (`patch_adapter`) and 0.2632 (`tiled_sahi`). All of these are itemized: `capsule/test/good/010.png` is a `FP` on **both** models; `005.png`, `006.png`, `009.png`, `017.png` are additional `FP`s on `tiled_sahi` (rows 9, 38-42). `pcb1` (`fpr` 0.0714 / 0.1429) and `pcb2` `tiled_sahi` (0.1786) also have clean-regime FPs, but the `top_50` does not itemize them. | Measured for `capsule`. The "specular" explanation is untested: no one has inspected these images, and no thumbnails are shipped. |
| 4 | **Under-converged / low-recall `pcb2` and weak `cable` localization** | `pcb2` stopped at final train loss **0.9324** (10 epochs, loss still 1.73 at epoch 5), against 0.2295-0.4024 for the other five categories. `pcb2` untiled (`patch_adapter`) has `defect_f1 = 0.0` in **all 3 regimes**, with `threshold = 0.8333` and `fpr_at_threshold = 0.0`: the model flags no defects at the operating point. Its `image_auroc` is 0.6339 / 0.6327 / 0.6199. `cable` clean `pixel_aupro` = 0.4967 (`patch_adapter`) and 0.5111 (`tiled_sahi`), `image_auroc` 0.8291 / 0.7832. | Measured. `cable` trained to loss 0.2754, so its weakness is not under-training. Cause unknown. |
| 5 | **Quantization / distillation blind spot** | `student_fp32`, `student_fp16`, `student_int8` were distilled on `metal_nut` only, with `num_train_samples = 4` and 5 epochs (final loss 4.2645). The summary logs `hardware: "local_rtx3080"`, which is wrong for a Colab L4 run. The ONNX benchmark (`Linux-x86_64-CPU`, 224 px, p50 6.53 / 6.44 / 6.21 ms for fp32 / fp16 / int8) measures latency and size only. No `AUROC`, `AUPRO` or FP/FN count exists for any student variant on real images. | **Unmeasured.** Real-image INT8 failures are an open gap, not a result. |

Failure counts inside the 50 itemized entries: 8 `metal_nut` + 42 `capsule`; 6 `clean`, 17 `ood_s1_compound`, 27 `ood_s2_compound`; 50 `FP`, 0 `FN`.

#### Why `S2` F1 looks fine and is not

Under `ood_s2_compound` the `defect_f1` of the collapsed rows (0.6667 on `cable`, `pcb1`, `pcb2` `tiled_sahi`; 0.7467 on `capsule`; 0.6747 on `tile`) equals the F1 of a classifier that labels every image defective. For `capsule` (28 defective + 19 normal of 47), flagging everything gives 2*28 / (2*28 + 19) = 0.7467, the logged value. Do not read these F1 values as retained detection quality.

#### Open question: raw score versus calibrated probability

In every itemized row `prob_cal = 1.0` and `threshold = 1.0`, including rows with a very low `raw_score` (`metal_nut/test/good/006.png`: `raw_score = 0.02`; `capsule/test/good/010.png` `clean`: 0.0169). Isotonic regression is monotone, so the fitted curve already reaches 1.0 at or below those raw scores. With `n_cal` = 11-14 the fit is a few coarse steps, and the saturation point looks to sit very low. 33 of 36 evaluations have `threshold = 1.0` and 3 (`pcb2` `patch_adapter`) have 0.8333. This has not been traced to the calibration code or the cal-set composition, and it is the first thing to check before trusting any threshold-based number here.

### All 36 evaluations (source for the taxonomy)

`recall@5%FPR` is omitted for width; see `real_eval.json`.

| category | model | regime | n_cal | n_test | image_auroc | pixel_aupro | defect_f1 | ece | fpr_at_threshold | threshold |
| -------- | ----- | ------ | ----- | ------ | ----------- | ----------- | --------- | --- | ---------------- | --------- |
| metal_nut | patch_adapter | clean | 11 | 46 | 1.0000 | 0.9695 | 0.9630 | 0.0372 | 0.0000 | 1.0 |
| metal_nut | patch_adapter | ood_s1_compound | 11 | 46 | 0.9722 | 0.9130 | 0.9020 | 0.1063 | 0.0000 | 1.0 |
| metal_nut | patch_adapter | ood_s2_compound | 11 | 46 | 0.8274 | 0.6779 | 0.8276 | 0.2047 | 0.3333 | 1.0 |
| metal_nut | tiled_sahi | clean | 11 | 46 | 1.0000 | 0.9749 | 0.9630 | 0.0293 | 0.0000 | 1.0 |
| metal_nut | tiled_sahi | ood_s1_compound | 11 | 46 | 0.9702 | 0.9425 | 0.9020 | 0.0741 | 0.0000 | 1.0 |
| metal_nut | tiled_sahi | ood_s2_compound | 11 | 46 | 0.8155 | 0.6892 | 0.6047 | 0.1971 | 0.1111 | 1.0 |
| capsule | patch_adapter | clean | 11 | 47 | 0.7462 | 0.7403 | 0.5500 | 0.0909 | 0.0526 | 1.0 |
| capsule | patch_adapter | ood_s1_compound | 11 | 47 | 0.4981 | 0.5430 | 0.5769 | 0.2974 | 0.4737 | 1.0 |
| capsule | patch_adapter | ood_s2_compound | 11 | 47 | 0.5526 | 0.0629 | 0.7467 | 0.4043 | 1.0000 | 1.0 |
| capsule | tiled_sahi | clean | 11 | 47 | 0.6466 | 0.8033 | 0.5652 | 0.2259 | 0.2632 | 1.0 |
| capsule | tiled_sahi | ood_s1_compound | 11 | 47 | 0.4643 | 0.6875 | 0.6667 | 0.4030 | 0.8421 | 1.0 |
| capsule | tiled_sahi | ood_s2_compound | 11 | 47 | 0.3816 | 0.1710 | 0.7467 | 0.4043 | 1.0000 | 1.0 |
| cable | patch_adapter | clean | 14 | 56 | 0.8291 | 0.4967 | 0.5263 | 0.2419 | 0.0000 | 1.0 |
| cable | patch_adapter | ood_s1_compound | 14 | 56 | 0.5727 | 0.5085 | 0.4651 | 0.3959 | 0.1786 | 1.0 |
| cable | patch_adapter | ood_s2_compound | 14 | 56 | 0.4554 | 0.1925 | 0.6667 | 0.5000 | 1.0000 | 1.0 |
| cable | tiled_sahi | clean | 14 | 56 | 0.7832 | 0.5111 | 0.4865 | 0.2835 | 0.0000 | 1.0 |
| cable | tiled_sahi | ood_s1_compound | 14 | 56 | 0.6084 | 0.5462 | 0.4615 | 0.3670 | 0.0714 | 1.0 |
| cable | tiled_sahi | ood_s2_compound | 14 | 56 | 0.5153 | 0.2632 | 0.6667 | 0.5000 | 1.0000 | 1.0 |
| tile | patch_adapter | clean | 13 | 55 | 1.0000 | 0.9666 | 1.0000 | 0.0000 | 0.0000 | 1.0 |
| tile | patch_adapter | ood_s1_compound | 13 | 55 | 0.9907 | 0.9257 | 0.9630 | 0.0532 | 0.0000 | 1.0 |
| tile | patch_adapter | ood_s2_compound | 13 | 55 | 0.7526 | 0.3150 | 0.6747 | 0.4909 | 1.0000 | 1.0 |
| tile | tiled_sahi | clean | 13 | 55 | 1.0000 | 0.9733 | 1.0000 | 0.0000 | 0.0000 | 1.0 |
| tile | tiled_sahi | ood_s1_compound | 13 | 55 | 0.9828 | 0.9503 | 0.9818 | 0.0577 | 0.0000 | 1.0 |
| tile | tiled_sahi | ood_s2_compound | 13 | 55 | 0.6614 | 0.3226 | 0.6747 | 0.4909 | 1.0000 | 1.0 |
| pcb1 | patch_adapter | clean | 14 | 56 | 0.8699 | 0.8838 | 0.4615 | 0.0797 | 0.0714 | 1.0 |
| pcb1 | patch_adapter | ood_s1_compound | 14 | 56 | 0.8839 | 0.9263 | 0.7200 | 0.2801 | 0.1429 | 1.0 |
| pcb1 | patch_adapter | ood_s2_compound | 14 | 56 | 0.5599 | 0.0064 | 0.6667 | 0.5000 | 1.0000 | 1.0 |
| pcb1 | tiled_sahi | clean | 14 | 56 | 0.8559 | 0.8792 | 0.7692 | 0.2227 | 0.1429 | 1.0 |
| pcb1 | tiled_sahi | ood_s1_compound | 14 | 56 | 0.8533 | 0.9242 | 0.8060 | 0.3402 | 0.4286 | 1.0 |
| pcb1 | tiled_sahi | ood_s2_compound | 14 | 56 | 0.3916 | 0.3329 | 0.6667 | 0.5000 | 1.0000 | 1.0 |
| pcb2 | patch_adapter | clean | 14 | 56 | 0.6339 | 0.3182 | 0.0000 | 0.2918 | 0.0000 | 0.8333 |
| pcb2 | patch_adapter | ood_s1_compound | 14 | 56 | 0.6327 | 0.2808 | 0.0000 | 0.1943 | 0.0000 | 0.8333 |
| pcb2 | patch_adapter | ood_s2_compound | 14 | 56 | 0.6199 | 0.1607 | 0.0000 | 0.3333 | 0.0000 | 0.8333 |
| pcb2 | tiled_sahi | clean | 14 | 56 | 0.6709 | 0.5006 | 0.5333 | 0.2270 | 0.1786 | 1.0 |
| pcb2 | tiled_sahi | ood_s1_compound | 14 | 56 | 0.6441 | 0.3721 | 0.5306 | 0.2708 | 0.2857 | 1.0 |
| pcb2 | tiled_sahi | ood_s2_compound | 14 | 56 | 0.6097 | 0.2602 | 0.6667 | 0.5000 | 1.0000 | 1.0 |

### Logged failure cases (`top_50`, verbatim from `failures.json`)

All **50** entries of `top_50`, in file order. Columns map one-to-one to the JSON keys (`relpath`, `category`, `model`, `regime`, `error_type`, `label`, `pred`, `raw_score`, `prob_cal`, `threshold`, `residual`). `label = 0` is a normal part, `pred = 1` is a defect call. The `#` column is only the file position.

| # | relpath | category | model | regime | error_type | label | pred | raw_score | prob_cal | threshold | residual |
| - | ------- | -------- | ----- | ------ | ---------- | ----- | ---- | --------- | -------- | --------- | -------- |
| 1 | `metal_nut/test/good/006.png` | metal_nut | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.02 | 1.0 | 1.0 | 1.0 |
| 2 | `metal_nut/test/good/010.png` | metal_nut | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.2456 | 1.0 | 1.0 | 1.0 |
| 3 | `metal_nut/test/good/012.png` | metal_nut | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.0483 | 1.0 | 1.0 | 1.0 |
| 4 | `metal_nut/test/good/015.png` | metal_nut | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.0679 | 1.0 | 1.0 | 1.0 |
| 5 | `metal_nut/test/good/016.png` | metal_nut | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.0869 | 1.0 | 1.0 | 1.0 |
| 6 | `metal_nut/test/good/017.png` | metal_nut | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.054 | 1.0 | 1.0 | 1.0 |
| 7 | `metal_nut/test/good/017.png` | metal_nut | dinov2_tiled_sahi | ood_s2_compound | FP | 0 | 1 | 0.441 | 1.0 | 1.0 | 1.0 |
| 8 | `metal_nut/test/good/018.png` | metal_nut | dinov2_tiled_sahi | ood_s2_compound | FP | 0 | 1 | 0.9354 | 1.0 | 1.0 | 1.0 |
| 9 | `capsule/test/good/010.png` | capsule | dinov2_patch_adapter | clean | FP | 0 | 1 | 0.0169 | 1.0 | 1.0 | 1.0 |
| 10 | `capsule/test/good/004.png` | capsule | dinov2_patch_adapter | ood_s1_compound | FP | 0 | 1 | 0.1131 | 1.0 | 1.0 | 1.0 |
| 11 | `capsule/test/good/005.png` | capsule | dinov2_patch_adapter | ood_s1_compound | FP | 0 | 1 | 0.0415 | 1.0 | 1.0 | 1.0 |
| 12 | `capsule/test/good/009.png` | capsule | dinov2_patch_adapter | ood_s1_compound | FP | 0 | 1 | 0.3858 | 1.0 | 1.0 | 1.0 |
| 13 | `capsule/test/good/010.png` | capsule | dinov2_patch_adapter | ood_s1_compound | FP | 0 | 1 | 0.1398 | 1.0 | 1.0 | 1.0 |
| 14 | `capsule/test/good/011.png` | capsule | dinov2_patch_adapter | ood_s1_compound | FP | 0 | 1 | 0.0351 | 1.0 | 1.0 | 1.0 |
| 15 | `capsule/test/good/012.png` | capsule | dinov2_patch_adapter | ood_s1_compound | FP | 0 | 1 | 0.014 | 1.0 | 1.0 | 1.0 |
| 16 | `capsule/test/good/013.png` | capsule | dinov2_patch_adapter | ood_s1_compound | FP | 0 | 1 | 0.0092 | 1.0 | 1.0 | 1.0 |
| 17 | `capsule/test/good/019.png` | capsule | dinov2_patch_adapter | ood_s1_compound | FP | 0 | 1 | 0.0199 | 1.0 | 1.0 | 1.0 |
| 18 | `capsule/test/good/020.png` | capsule | dinov2_patch_adapter | ood_s1_compound | FP | 0 | 1 | 0.03 | 1.0 | 1.0 | 1.0 |
| 19 | `capsule/test/good/004.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9495 | 1.0 | 1.0 | 1.0 |
| 20 | `capsule/test/good/005.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.8839 | 1.0 | 1.0 | 1.0 |
| 21 | `capsule/test/good/006.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9138 | 1.0 | 1.0 | 1.0 |
| 22 | `capsule/test/good/007.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9598 | 1.0 | 1.0 | 1.0 |
| 23 | `capsule/test/good/008.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9417 | 1.0 | 1.0 | 1.0 |
| 24 | `capsule/test/good/009.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9622 | 1.0 | 1.0 | 1.0 |
| 25 | `capsule/test/good/010.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9754 | 1.0 | 1.0 | 1.0 |
| 26 | `capsule/test/good/011.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9136 | 1.0 | 1.0 | 1.0 |
| 27 | `capsule/test/good/012.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9675 | 1.0 | 1.0 | 1.0 |
| 28 | `capsule/test/good/013.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9229 | 1.0 | 1.0 | 1.0 |
| 29 | `capsule/test/good/014.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9428 | 1.0 | 1.0 | 1.0 |
| 30 | `capsule/test/good/015.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9639 | 1.0 | 1.0 | 1.0 |
| 31 | `capsule/test/good/016.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9234 | 1.0 | 1.0 | 1.0 |
| 32 | `capsule/test/good/017.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9572 | 1.0 | 1.0 | 1.0 |
| 33 | `capsule/test/good/018.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9502 | 1.0 | 1.0 | 1.0 |
| 34 | `capsule/test/good/019.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9542 | 1.0 | 1.0 | 1.0 |
| 35 | `capsule/test/good/020.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9266 | 1.0 | 1.0 | 1.0 |
| 36 | `capsule/test/good/021.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9315 | 1.0 | 1.0 | 1.0 |
| 37 | `capsule/test/good/022.png` | capsule | dinov2_patch_adapter | ood_s2_compound | FP | 0 | 1 | 0.9689 | 1.0 | 1.0 | 1.0 |
| 38 | `capsule/test/good/005.png` | capsule | dinov2_tiled_sahi | clean | FP | 0 | 1 | 0.5182 | 1.0 | 1.0 | 1.0 |
| 39 | `capsule/test/good/006.png` | capsule | dinov2_tiled_sahi | clean | FP | 0 | 1 | 0.0527 | 1.0 | 1.0 | 1.0 |
| 40 | `capsule/test/good/009.png` | capsule | dinov2_tiled_sahi | clean | FP | 0 | 1 | 0.6264 | 1.0 | 1.0 | 1.0 |
| 41 | `capsule/test/good/010.png` | capsule | dinov2_tiled_sahi | clean | FP | 0 | 1 | 0.071 | 1.0 | 1.0 | 1.0 |
| 42 | `capsule/test/good/017.png` | capsule | dinov2_tiled_sahi | clean | FP | 0 | 1 | 0.0587 | 1.0 | 1.0 | 1.0 |
| 43 | `capsule/test/good/004.png` | capsule | dinov2_tiled_sahi | ood_s1_compound | FP | 0 | 1 | 0.2129 | 1.0 | 1.0 | 1.0 |
| 44 | `capsule/test/good/005.png` | capsule | dinov2_tiled_sahi | ood_s1_compound | FP | 0 | 1 | 0.399 | 1.0 | 1.0 | 1.0 |
| 45 | `capsule/test/good/006.png` | capsule | dinov2_tiled_sahi | ood_s1_compound | FP | 0 | 1 | 0.0964 | 1.0 | 1.0 | 1.0 |
| 46 | `capsule/test/good/009.png` | capsule | dinov2_tiled_sahi | ood_s1_compound | FP | 0 | 1 | 0.3858 | 1.0 | 1.0 | 1.0 |
| 47 | `capsule/test/good/010.png` | capsule | dinov2_tiled_sahi | ood_s1_compound | FP | 0 | 1 | 0.472 | 1.0 | 1.0 | 1.0 |
| 48 | `capsule/test/good/011.png` | capsule | dinov2_tiled_sahi | ood_s1_compound | FP | 0 | 1 | 0.5005 | 1.0 | 1.0 | 1.0 |
| 49 | `capsule/test/good/012.png` | capsule | dinov2_tiled_sahi | ood_s1_compound | FP | 0 | 1 | 0.0926 | 1.0 | 1.0 | 1.0 |
| 50 | `capsule/test/good/013.png` | capsule | dinov2_tiled_sahi | ood_s1_compound | FP | 0 | 1 | 0.3701 | 1.0 | 1.0 | 1.0 |

Patterns in this list:

- `capsule/test/good/010.png` appears 5 times (rows 9, 13, 25, 41, 47): both models on `clean`, both on `ood_s1_compound`, and `patch_adapter` on `ood_s2_compound`. The only `capsule` combination without it is `tiled_sahi` `S2`, which has no rows in the `top_50` at all. It is the most persistent single image in the list.
- Under `capsule` `ood_s2_compound` (`patch_adapter`) the 19 listed rows (19-37) have `raw_score` 0.8839-0.9754, so the model scores these normal parts as strongly anomalous after the `S2` corruption. Elsewhere in the list the scores are low: 29 of 50 entries have `raw_score` below 0.6 (minimum 0.0092) and still receive `prob_cal = 1.0`; see the open question above.

### Honest blind spots and mitigation plan

| Blind spot | Why it matters | Mitigation |
| ---------- | -------------- | ---------- |
| **Tiny cal split** (`n_cal` = 11-14) | Isotonic fits from 11-14 points are coarse steps, and 33 of 36 thresholds are exactly 1.0. A threshold at 1.0 gives no margin and makes `fpr_at_threshold` a function of a few images. | Enlarge `cal` (more normal and defect images per category) or use cross-fitted calibration. Report the cal-set composition next to each threshold. Trace why low `raw_score` maps to `prob_cal = 1.0`. |
| **`pcb2` under-trained** | Loss 0.9324 vs 0.2295-0.4024 elsewhere, and untiled `defect_f1 = 0.0` in all regimes. | Train more than 10 epochs, and weight hard negatives. Re-run `pcb2` and compare against the 0.9324 baseline with the same seed (42). |
| **OOD-blind thresholds** | A clean-`cal` threshold produces `fpr` 0.07-0.84 under `S1` and 1.0 under `S2`. | Calibrate on a mix that includes shifted images, or add an OOD detector that abstains instead of predicting. Report abstention rate alongside `FPR`. |
| **Students never evaluated on real images** | The only distilled student uses 4 synthetic samples and one category. INT8 quality on real images is unknown. | Distill all 6 categories on real train images, then evaluate `fp32`, `fp16` and `int8` with the same `real_eval` protocol (`AUROC`, `AUPRO`, `FPR@Thr`, `ECE`). Fix the `hardware` tag (`local_rtx3080` is wrong for this run). |
| **Itemized failures cover 50 of 627** | `cable`, `tile`, `pcb1`, `pcb2` have no per-image record, and the ranking is a tie at `residual = 1.0`. | Write the full failure log (all 627, or all per-image rows) to a tracked JSON, with a tie-break such as `raw_score` distance from threshold. |
| **No image thumbnails** | Raw datasets are gitignored, so the surface-cause hypothesis in group 3 cannot be checked from this repo. | Add a small set of cropped failure thumbnails for the worst cases, subject to the dataset licence, or document how to regenerate them locally from `relpath`. |
| **`n` is small** | With 46-56 test images, one image moves `fpr_at_threshold` by roughly 0.04-0.07 on the normal subset. Differences of one or two images between models are not significant. | Report confidence intervals (bootstrap over images) before ranking models. |
