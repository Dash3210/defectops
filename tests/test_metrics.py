"""TDD test suite for evaluation metrics and isotonic PAVA calibration.

All expected metric values in this file are computed by independent, naive
reference implementations (oracles) written directly in the test module so no
production logic is reused as its own oracle.
"""

from __future__ import annotations

import subprocess
import sys
from collections import deque
from collections.abc import Sequence

import numpy as np
import pytest
from pydantic import ValidationError

from defectops.eval import (
    ALLOWED_CALIBRATION_SPLITS,
    CalibrationInput,
    CalibrationLeakageError,
    EvaluationMetrics,
    IsotonicCalibrator,
    compute_defect_f1,
    compute_ece,
    compute_image_auroc,
    compute_pixel_aupro,
    compute_recall_at_fpr,
    evaluate_predictions,
    fit_calibrator,
)

# ---------------------------------------------------------------------------
# Independent naive test oracles (zero imports of helper logic from eval)
# ---------------------------------------------------------------------------


def _naive_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Explicit O(N^2) pairwise concordant + 0.5 * tie AUROC oracle."""
    pos_idx = [i for i, y in enumerate(labels) if y == 1]
    neg_idx = [i for i, y in enumerate(labels) if y == 0]
    total = 0.0
    for i in pos_idx:
        for j in neg_idx:
            if scores[i] > scores[j]:
                total += 1.0
            elif scores[i] == scores[j]:
                total += 0.5
    return total / float(len(pos_idx) * len(neg_idx))


def _bfs_4_components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """Independent 4-connected BFS component extractor on a single 2D binary mask."""
    h, w = mask.shape
    visited = [[False] * w for _ in range(h)]
    components: list[list[tuple[int, int]]] = []
    for r in range(h):
        for c in range(w):
            if mask[r, c] > 0 and not visited[r][c]:
                comp: list[tuple[int, int]] = []
                queue: deque[tuple[int, int]] = deque([(r, c)])
                visited[r][c] = True
                while queue:
                    cr, cc = queue.popleft()
                    comp.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and mask[nr, nc] > 0:
                            visited[nr][nc] = True
                            queue.append((nr, nc))
                components.append(comp)
    return components


def _naive_pixel_aupro(
    masks: Sequence[np.ndarray],
    anomaly_maps: Sequence[np.ndarray],
    *,
    max_fpr: float = 0.30,
) -> float:
    """Explicit BFS + unique-threshold sweep + manual trapezoid AUPRO oracle."""
    all_comps: list[tuple[int, list[tuple[int, int]]]] = []
    bg_coords: list[tuple[int, int, int]] = []
    unique_scores: set[float] = {float("inf")}

    for img_idx, (mask, amap) in enumerate(zip(masks, anomaly_maps, strict=True)):
        comps = _bfs_4_components(mask)
        for comp in comps:
            all_comps.append((img_idx, comp))
        h, w = mask.shape
        for r in range(h):
            for c in range(w):
                unique_scores.add(float(amap[r, c]))
                if mask[r, c] == 0:
                    bg_coords.append((img_idx, r, c))

    thresholds = sorted(unique_scores, reverse=True)
    points: list[tuple[float, float]] = []
    total_bg = len(bg_coords)

    for thresh in thresholds:
        fp = sum(1 for idx, r, c in bg_coords if float(anomaly_maps[idx][r, c]) >= thresh)
        fpr = fp / float(total_bg)
        pro_sum = 0.0
        for idx, comp in all_comps:
            hit = sum(1 for r, c in comp if float(anomaly_maps[idx][r, c]) >= thresh)
            pro_sum += hit / float(len(comp))
        pro = pro_sum / float(len(all_comps))
        points.append((fpr, pro))

    points.sort(key=lambda pt: (pt[0], pt[1]))

    clipped: list[tuple[float, float]] = [pt for pt in points if pt[0] <= max_fpr]
    if clipped[-1][0] < max_fpr:
        lo_fpr, lo_pro = clipped[-1]
        above = [pt for pt in points if pt[0] > max_fpr]
        hi_fpr, hi_pro = above[0]
        alpha = (max_fpr - lo_fpr) / (hi_fpr - lo_fpr)
        interp_pro = lo_pro + alpha * (hi_pro - lo_pro)
        clipped.append((max_fpr, interp_pro))

    area = 0.0
    for i in range(1, len(clipped)):
        x0, y0 = clipped[i - 1]
        x1, y1 = clipped[i]
        area += 0.5 * (y0 + y1) * (x1 - x0)
    return area / max_fpr


def _naive_defect_f1(labels: Sequence[int], scores: Sequence[float], threshold: float) -> float:
    """Explicit TP/FP/FN F1 oracle."""
    tp = fp = fn = 0
    for y, s in zip(labels, scores, strict=True):
        pred = 1 if s >= threshold else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 1:
            fn += 1
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else (2.0 * tp) / float(denom)


def _naive_recall_at_fpr(
    labels: Sequence[int], scores: Sequence[float], *, max_fpr: float = 0.05
) -> tuple[float, float]:
    """Explicit threshold sweep oracle for Recall@FPR."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    candidates = sorted(set(float(s) for s in scores) | {max(float(s) for s in scores) + 1e-6})
    best: tuple[float, float, float] | None = None
    best_pair = (0.0, candidates[-1])
    for t in candidates:
        tp = sum(1 for y, s in zip(labels, scores, strict=True) if y == 1 and s >= t)
        fp = sum(1 for y, s in zip(labels, scores, strict=True) if y == 0 and s >= t)
        fpr = fp / float(n_neg)
        rec = tp / float(n_pos)
        if fpr <= max_fpr:
            key = (rec, -fpr, t)
            if best is None or key > best:
                best = key
                best_pair = (rec, t)
    return best_pair


def _naive_ece(labels: Sequence[int], probs: Sequence[float], *, n_bins: int = 10) -> float:
    """Explicit equal-width bin loop ECE oracle."""
    n = len(labels)
    ece = 0.0
    for b in range(n_bins):
        lo = b / float(n_bins)
        hi = (b + 1) / float(n_bins)
        idxs = [
            i
            for i, p in enumerate(probs)
            if (lo <= p <= hi if b == n_bins - 1 else lo <= p < hi)
        ]
        if idxs:
            acc = sum(labels[i] for i in idxs) / float(len(idxs))
            conf = sum(probs[i] for i in idxs) / float(len(idxs))
            ece += (len(idxs) / float(n)) * abs(acc - conf)
    return ece


# ---------------------------------------------------------------------------
# 1. Calibration split isolation tests FIRST (critical anti-leakage guard)
# ---------------------------------------------------------------------------


def _sample_cal_records(
    splits: Sequence[str] = ("cal", "cal", "val", "val"),
) -> list[CalibrationInput]:
    return [
        CalibrationInput(sample_id=f"s_{i}", split=sp, label=i % 2, raw_score=0.1 * (i + 1))
        for i, sp in enumerate(splits)
    ]


def test_allowed_calibration_splits_constant() -> None:
    assert frozenset({"cal", "val"}) == ALLOWED_CALIBRATION_SPLITS


def test_fit_calibrator_rejects_test_split_leakage() -> None:
    records = _sample_cal_records(("cal", "cal", "test", "val"))
    with pytest.raises(CalibrationLeakageError) as exc_info:
        fit_calibrator(records)
    assert isinstance(exc_info.value, ValueError)
    assert "test" in str(exc_info.value)


def test_fit_calibrator_rejects_train_split_leakage() -> None:
    records = _sample_cal_records(("train", "cal", "cal", "cal"))
    with pytest.raises(CalibrationLeakageError) as exc_info:
        fit_calibrator(records)
    assert isinstance(exc_info.value, ValueError)
    assert "train" in str(exc_info.value)


def test_fit_calibrator_rejects_unknown_split_leakage() -> None:
    records = _sample_cal_records(("cal", "holdout", "val", "val"))
    with pytest.raises(CalibrationLeakageError):
        fit_calibrator(records)


def test_isotonic_calibrator_model_rejects_disallowed_source_splits() -> None:
    with pytest.raises(ValidationError, match="Disallowed calibration split"):
        IsotonicCalibrator(
            source_splits=("cal", "test"),
            knot_x=(0.1, 0.9),
            knot_y=(0.0, 1.0),
            threshold=0.5,
            achieved_cal_fpr=0.0,
            achieved_cal_recall=1.0,
        )


def test_isotonic_calibrator_model_knot_validation() -> None:
    with pytest.raises(ValidationError):
        IsotonicCalibrator(
            source_splits=(),
            knot_x=(0.1, 0.9),
            knot_y=(0.0, 1.0),
            threshold=0.5,
            achieved_cal_fpr=0.0,
            achieved_cal_recall=1.0,
        )
    with pytest.raises(ValidationError):
        IsotonicCalibrator(
            source_splits=("cal",),
            knot_x=(0.1, 0.9),
            knot_y=(0.0,),
            threshold=0.5,
            achieved_cal_fpr=0.0,
            achieved_cal_recall=1.0,
        )
    with pytest.raises(ValidationError):
        IsotonicCalibrator(
            source_splits=("cal",),
            knot_x=(0.1, float("nan")),
            knot_y=(0.0, 1.0),
            threshold=0.5,
            achieved_cal_fpr=0.0,
            achieved_cal_recall=1.0,
        )
    with pytest.raises(ValidationError):
        IsotonicCalibrator(
            source_splits=("cal",),
            knot_x=(0.1, 0.9),
            knot_y=(0.0, 1.2),
            threshold=0.5,
            achieved_cal_fpr=0.0,
            achieved_cal_recall=1.0,
        )
    with pytest.raises(ValidationError):
        IsotonicCalibrator(
            source_splits=("cal",),
            knot_x=(0.9, 0.1),
            knot_y=(0.0, 1.0),
            threshold=0.5,
            achieved_cal_fpr=0.0,
            achieved_cal_recall=1.0,
        )
    with pytest.raises(ValidationError):
        IsotonicCalibrator(
            source_splits=("cal",),
            knot_x=(0.1, 0.9),
            knot_y=(0.8, 0.2),
            threshold=0.5,
            achieved_cal_fpr=0.0,
            achieved_cal_recall=1.0,
        )


def test_fit_calibrator_allows_cal_and_val_splits() -> None:
    records = [
        CalibrationInput(sample_id="n1", split="cal", label=0, raw_score=0.1),
        CalibrationInput(sample_id="n2", split="val", label=0, raw_score=0.2),
        CalibrationInput(sample_id="d1", split="cal", label=1, raw_score=0.8),
        CalibrationInput(sample_id="d2", split="val", label=1, raw_score=0.9),
    ]
    cal = fit_calibrator(records, target_fpr=0.05)
    assert cal.source_splits == ("cal", "val")
    assert cal.method == "isotonic_pava"
    assert cal.schema_version == "1.0"


# ---------------------------------------------------------------------------
# 2. Image AUROC tests (against independent O(N^2) oracle)
# ---------------------------------------------------------------------------


def test_compute_image_auroc_matches_naive_oracle_with_ties() -> None:
    labels = [0, 1, 0, 1, 0, 1, 0, 1, 1, 0]
    scores = [0.2, 0.8, 0.5, 0.5, 0.1, 0.5, 0.8, 0.9, 0.3, 0.2]
    expected = _naive_auroc(labels, scores)
    actual = compute_image_auroc(labels, scores)
    assert actual == pytest.approx(expected, abs=1e-12)


def test_compute_image_auroc_perfect_and_inverse() -> None:
    assert compute_image_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert compute_image_auroc([0, 0, 1, 1], [0.8, 0.9, 0.1, 0.2]) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("labels", "scores"),
    [
        ([], []),
        ([0, 1], [0.1]),
        ([0, 0], [0.1, 0.2]),
        ([1, 1], [0.1, 0.2]),
        ([True, False], [0.1, 0.9]),
        ([0, 2], [0.1, 0.9]),
        ([0, 1], [0.1, float("nan")]),
        ([0, 1], [0.1, float("inf")]),
        ([0, 1], [False, True]),
        (np.array([[0, 1]]), np.array([[0.1, 0.9]])),
        (np.array([True, False]), np.array([0.1, 0.9])),
    ],
)
def test_compute_image_auroc_validation_errors(
    labels: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray
) -> None:
    with pytest.raises(ValueError):
        compute_image_auroc(labels, scores)


# ---------------------------------------------------------------------------
# 3. Pixel AUPRO tests (independent 4-connected BFS + manual trapezoid oracle)
# ---------------------------------------------------------------------------


def test_compute_pixel_aupro_tiny_6x6_4connected_matches_oracle() -> None:
    # Mask 0: two 4-connected components plus diagonal pixels (must not merge under 4-conn),
    # and a U-shaped component to exercise upward/leftward BFS neighbor traversal.
    mask0 = np.zeros((6, 6), dtype=np.uint8)
    mask0[0, 0] = 255
    mask0[1, 1] = 255  # diagonal neighbor of (0,0) -> separate component under 4-connectivity!
    # U-shape around (3..4, 2..4) with upward arm at (3, 4) and curling left to (2, 3)
    mask0[3, 2] = 255
    mask0[4, 2:5] = 255
    mask0[3, 4] = 255
    mask0[2, 4] = 255
    mask0[2, 3] = 255

    amap0 = np.full((6, 6), 0.10, dtype=np.float32)
    amap0[0, 0] = 0.95
    amap0[1, 1] = 0.35
    amap0[3, 2] = 0.80
    amap0[4, 2:5] = 0.55
    amap0[3, 4] = 0.65
    amap0[2, 4] = 0.70
    amap0[2, 3] = 0.45
    amap0[0, 5] = 0.70  # false positive hotspot on background
    amap0[5, 0] = 0.40
    amap0[5, 5] = 0.25

    # Mask 1: normal image (all zeros, contributes background pixels to FPR)
    mask1 = np.zeros((6, 6), dtype=np.uint8)
    amap1 = np.linspace(0.05, 0.30, 36, dtype=np.float32).reshape(6, 6)

    expected = _naive_pixel_aupro([mask0, mask1], [amap0, amap1], max_fpr=0.30)
    actual = compute_pixel_aupro([mask0, mask1], [amap0, amap1], max_fpr=0.30, num_thresholds=200)
    assert actual == pytest.approx(expected, abs=1e-9)
    assert 0.0 <= actual <= 1.0


def test_compute_pixel_aupro_binary_01_mask_perfect_detector() -> None:
    mask = np.zeros((6, 6), dtype=np.int64)
    mask[2:4, 2:4] = 1
    amap = np.full((6, 6), 0.1, dtype=np.float64)
    amap[2:4, 2:4] = 0.9
    expected = _naive_pixel_aupro([mask], [amap], max_fpr=0.30)
    actual = compute_pixel_aupro([mask], [amap], max_fpr=0.30)
    assert expected == pytest.approx(1.0, abs=1e-12)
    assert actual == pytest.approx(1.0, abs=1e-12)


def test_compute_pixel_aupro_validation_errors() -> None:
    m_ok = np.zeros((4, 4), dtype=np.uint8)
    m_ok[1, 1] = 255
    a_ok = np.zeros((4, 4), dtype=np.float32)

    with pytest.raises(ValueError):
        compute_pixel_aupro([], [])
    with pytest.raises(ValueError):
        compute_pixel_aupro([m_ok], [a_ok, a_ok])
    with pytest.raises(ValueError):
        compute_pixel_aupro([m_ok], [np.zeros((4, 5), dtype=np.float32)])
    with pytest.raises(ValueError):
        compute_pixel_aupro([np.zeros((4, 4), dtype=np.uint8)], [a_ok])  # zero defect components
    with pytest.raises(ValueError):
        compute_pixel_aupro([np.ones((4, 4), dtype=np.uint8)], [a_ok])  # zero background pixels
    with pytest.raises(ValueError):
        m_bad = m_ok.copy()
        m_bad[0, 0] = 128
        compute_pixel_aupro([m_bad], [a_ok])
    with pytest.raises(ValueError):
        a_nan = a_ok.copy()
        a_nan[0, 0] = np.nan
        compute_pixel_aupro([m_ok], [a_nan])
    with pytest.raises(ValueError):
        compute_pixel_aupro([m_ok], [a_ok], max_fpr=0.0)
    with pytest.raises(ValueError):
        compute_pixel_aupro([m_ok], [a_ok], max_fpr=1.5)
    with pytest.raises(ValueError):
        compute_pixel_aupro([m_ok], [a_ok], num_thresholds=1)
    with pytest.raises(ValueError):
        compute_pixel_aupro([m_ok > 0], [a_ok])  # bool mask rejected


# ---------------------------------------------------------------------------
# 4. Defect F1, Recall@FPR, ECE tests
# ---------------------------------------------------------------------------


def test_compute_defect_f1_matches_oracle() -> None:
    labels = [0, 0, 1, 1, 1, 0, 1]
    scores = [0.2, 0.5, 0.5, 0.8, 0.3, 0.9, 0.6]
    for thresh in (0.3, 0.5, 0.95):
        assert compute_defect_f1(labels, scores, thresh) == pytest.approx(
            _naive_defect_f1(labels, scores, thresh), abs=1e-12
        )
    assert compute_defect_f1([0, 0], [0.1, 0.2], 0.9) == 0.0


def test_compute_recall_at_fpr_matches_oracle() -> None:
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    scores = [0.1, 0.2, 0.4, 0.7, 0.3, 0.5, 0.8, 0.9]
    for max_fpr in (0.0, 0.05, 0.25, 0.50):
        rec, thresh = compute_recall_at_fpr(labels, scores, max_fpr=max_fpr)
        exp_rec, exp_thresh = _naive_recall_at_fpr(labels, scores, max_fpr=max_fpr)
        assert rec == pytest.approx(exp_rec, abs=1e-12)
        assert thresh == pytest.approx(exp_thresh, abs=1e-12)


def test_compute_recall_at_fpr_validation() -> None:
    with pytest.raises(ValueError):
        compute_recall_at_fpr([0, 0], [0.1, 0.2])
    with pytest.raises(ValueError):
        compute_recall_at_fpr([0, 1], [0.1, 0.2], max_fpr=-0.1)
    with pytest.raises(ValueError):
        compute_recall_at_fpr([0, 1], [0.1, 0.2], max_fpr=1.1)


def test_compute_recall_at_fpr_large_scores_no_ulp_underflow() -> None:
    """Large scores >= 8.6e9 must not underflow sentinel +1e-6 to max_score."""
    labels = np.array([1, 0], dtype=np.int64)
    scores = np.array([1e15, 1e16], dtype=np.float64)
    recall, threshold = compute_recall_at_fpr(labels, scores, max_fpr=0.0)
    actual_fpr = float(np.mean(scores[labels == 0] >= threshold))
    assert recall == 0.0
    assert actual_fpr == 0.0
    assert threshold > float(scores.max())


def test_np_bool_rejected_in_pydantic_models() -> None:
    """np.bool_ values must be rejected on numeric Pydantic fields."""
    with pytest.raises(ValidationError):
        EvaluationMetrics(
            image_auroc=np.bool_(True),  # type: ignore[arg-type]
            pixel_aupro=0.5,
            defect_f1=0.5,
            recall_at_5pct_fpr=0.5,
            ece=0.1,
            fpr_at_threshold=0.0,
            threshold=0.5,
            num_samples=4,
            num_defects=2,
        )
    with pytest.raises(ValidationError):
        CalibrationInput(
            sample_id="s",
            split="cal",
            label=0,
            raw_score=np.bool_(True),  # type: ignore[arg-type]
        )


def test_compute_ece_matches_oracle_including_endpoints() -> None:
    labels = [0, 0, 0, 1, 1, 1, 0, 1]
    probs = [0.0, 0.12, 0.25, 0.49, 0.50, 0.82, 0.91, 1.0]
    for n_bins in (1, 5, 10):
        assert compute_ece(labels, probs, n_bins=n_bins) == pytest.approx(
            _naive_ece(labels, probs, n_bins=n_bins), abs=1e-12
        )


def test_compute_ece_validation() -> None:
    with pytest.raises(ValueError):
        compute_ece([0, 1], [-0.01, 0.5])
    with pytest.raises(ValueError):
        compute_ece([0, 1], [0.2, 1.01])
    with pytest.raises(ValueError):
        compute_ece([0, 1], [0.2, 0.8], n_bins=0)
    with pytest.raises(ValueError):
        compute_ece([0, 1], [0.2, 0.8], n_bins=True)


# ---------------------------------------------------------------------------
# 5. Isotonic PAVA calibration fitting & prediction tests
# ---------------------------------------------------------------------------


def test_fit_calibrator_pava_pooling_and_ties() -> None:
    # Scores: 1.0 -> y=1, 2.0 -> y=0 (violates, pools to 0.5),
    # 3.0 -> tied (0 and 1, avg 0.5), 4.0 -> y=1.
    records = [
        CalibrationInput(sample_id="a", split="cal", label=1, raw_score=1.0),
        CalibrationInput(sample_id="b", split="cal", label=0, raw_score=2.0),
        CalibrationInput(sample_id="c", split="val", label=0, raw_score=3.0),
        CalibrationInput(sample_id="d", split="val", label=1, raw_score=3.0),
        CalibrationInput(sample_id="e", split="cal", label=1, raw_score=4.0),
    ]
    cal = fit_calibrator(records, target_fpr=0.25)
    assert cal.knot_x == pytest.approx((1.0, 2.0, 3.0, 4.0))
    assert cal.knot_y == pytest.approx((0.5, 0.5, 0.5, 1.0))

    # Strict monotonicity of knot_x and non-decreasing knot_y
    assert all(cal.knot_x[i] < cal.knot_x[i + 1] for i in range(len(cal.knot_x) - 1))
    assert all(0.0 <= y <= 1.0 for y in cal.knot_y)
    assert all(cal.knot_y[i] <= cal.knot_y[i + 1] for i in range(len(cal.knot_y) - 1))

    preds = cal.predict_proba([0.0, 1.0, 2.0, 3.0, 3.5, 4.0, 10.0])
    assert preds == pytest.approx([0.5, 0.5, 0.5, 0.5, 0.75, 1.0, 1.0])
    assert cal.achieved_cal_fpr <= 0.25
    assert 0.0 <= cal.achieved_cal_recall <= 1.0

    labels_pred = cal.predict_label([0.0, 3.5, 4.0])
    assert labels_pred.dtype == np.int64
    assert labels_pred.tolist() == [
        int(p >= cal.threshold) for p in cal.predict_proba([0.0, 3.5, 4.0])
    ]


def test_fit_calibrator_multi_merge_pava() -> None:
    # Classic 4-point cascade merge: [1, 1, 0, 1] -> [2/3, 2/3, 2/3, 1.0]
    records = [
        CalibrationInput(sample_id="s1", split="cal", label=1, raw_score=0.1),
        CalibrationInput(sample_id="s2", split="cal", label=1, raw_score=0.2),
        CalibrationInput(sample_id="s3", split="cal", label=0, raw_score=0.3),
        CalibrationInput(sample_id="s4", split="cal", label=1, raw_score=0.4),
    ]
    cal = fit_calibrator(records, target_fpr=0.05)
    assert cal.knot_y == pytest.approx((2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 1.0))

    # JSON round-trip preserves exact parameters & predictions
    reloaded = IsotonicCalibrator.model_validate_json(cal.model_dump_json())
    assert reloaded == cal
    np.testing.assert_allclose(
        reloaded.predict_proba([0.05, 0.25, 0.35, 0.5]),
        cal.predict_proba([0.05, 0.25, 0.35, 0.5]),
    )


def test_fit_calibrator_validation_and_predict_errors() -> None:
    with pytest.raises(ValueError):
        fit_calibrator([])
    with pytest.raises(ValueError):
        fit_calibrator([CalibrationInput(sample_id="n", split="cal", label=0, raw_score=0.1)])
    with pytest.raises(ValueError):
        fit_calibrator([CalibrationInput(sample_id="d", split="cal", label=1, raw_score=0.9)])
    with pytest.raises(ValueError):
        fit_calibrator(_sample_cal_records(), target_fpr=-0.1)
    with pytest.raises(ValueError):
        fit_calibrator(_sample_cal_records(), target_fpr=True)

    with pytest.raises(ValidationError):
        CalibrationInput(sample_id=" ", split="cal", label=0, raw_score=0.1)
    with pytest.raises(ValidationError):
        CalibrationInput(sample_id="s", split="cal", label=True, raw_score=0.1)
    with pytest.raises(ValidationError):
        CalibrationInput(sample_id="s", split="cal", label=0, raw_score=float("nan"))

    cal = fit_calibrator(_sample_cal_records())
    assert cal.predict_proba([]).size == 0
    with pytest.raises(ValueError):
        cal.predict_proba([0.1, float("nan")])
    with pytest.raises(ValueError):
        cal.predict_proba([True, False])
    with pytest.raises(ValueError):
        cal.predict_proba(np.array([[0.1, 0.2]]))


# ---------------------------------------------------------------------------
# 6. evaluate_predictions & EvaluationMetrics end-to-end tests
# ---------------------------------------------------------------------------


def test_evaluate_predictions_end_to_end() -> None:
    labels = [0, 0, 1, 1]
    raw_scores = [0.1, 0.3, 0.7, 0.9]
    cal_probs = [0.05, 0.25, 0.80, 0.95]

    m0 = np.zeros((6, 6), dtype=np.uint8)
    m1 = np.zeros((6, 6), dtype=np.uint8)
    m2 = np.zeros((6, 6), dtype=np.uint8)
    m2[1:3, 1:3] = 255
    m3 = np.zeros((6, 6), dtype=np.uint8)
    m3[3:5, 2:4] = 255

    a0 = np.full((6, 6), 0.1, dtype=np.float32)
    a1 = np.full((6, 6), 0.2, dtype=np.float32)
    a2 = np.full((6, 6), 0.1, dtype=np.float32)
    a2[1:3, 1:3] = 0.85
    a3 = np.full((6, 6), 0.1, dtype=np.float32)
    a3[3:5, 2:4] = 0.90

    metrics = evaluate_predictions(
        labels=labels,
        raw_scores=raw_scores,
        calibrated_probs=cal_probs,
        masks=[m0, m1, m2, m3],
        anomaly_maps=[a0, a1, a2, a3],
        threshold=0.5,
        max_fpr=0.05,
        pro_max_fpr=0.30,
    )
    assert isinstance(metrics, EvaluationMetrics)
    assert metrics.image_auroc == pytest.approx(_naive_auroc(labels, raw_scores))
    assert metrics.pixel_aupro == pytest.approx(
        _naive_pixel_aupro([m0, m1, m2, m3], [a0, a1, a2, a3], max_fpr=0.30)
    )
    assert metrics.defect_f1 == pytest.approx(_naive_defect_f1(labels, cal_probs, 0.5))
    assert metrics.recall_at_5pct_fpr == pytest.approx(
        _naive_recall_at_fpr(labels, raw_scores, max_fpr=0.05)[0]
    )
    assert metrics.ece == pytest.approx(_naive_ece(labels, cal_probs))
    assert metrics.fpr_at_threshold == pytest.approx(0.0)
    assert metrics.threshold == pytest.approx(0.5)
    assert metrics.num_samples == 4
    assert metrics.num_defects == 2

    with pytest.raises(ValueError):
        evaluate_predictions(
            labels=[0, 1],
            raw_scores=[0.1],
            calibrated_probs=[0.1, 0.9],
            masks=[m0, m2],
            anomaly_maps=[a0, a2],
            threshold=0.5,
        )

    with pytest.raises(ValidationError):
        EvaluationMetrics(
            image_auroc=True,
            pixel_aupro=0.5,
            defect_f1=0.5,
            recall_at_5pct_fpr=0.5,
            ece=0.1,
            fpr_at_threshold=0.0,
            threshold=0.5,
            num_samples=4,
            num_defects=2,
        )

    with pytest.raises(ValidationError):
        EvaluationMetrics(
            image_auroc=1.1,
            pixel_aupro=0.5,
            defect_f1=0.5,
            recall_at_5pct_fpr=0.5,
            ece=0.1,
            fpr_at_threshold=0.0,
            threshold=0.5,
            num_samples=4,
            num_defects=2,
        )


def test_eval_imports_are_torch_sklearn_scipy_free() -> None:
    code = (
        "import sys; "
        "import defectops.eval, defectops.eval.metrics, defectops.eval.calibrate; "
        "forbidden = [m for m in ('torch', 'sklearn', 'scipy') if m in sys.modules]; "
        "assert not forbidden, f'Forbidden modules imported: {forbidden}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
