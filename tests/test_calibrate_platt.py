"""TDD test suite for Platt scaling calibration and finite-sample quantile thresholding.

All numerical oracles are written independently in pure Python / math so no
production calibration code acts as its own oracle.
"""

from __future__ import annotations

import math
import subprocess
import sys
from collections.abc import Sequence

import numpy as np
import pytest
from pydantic import ValidationError

from defectops.eval import (
    CalibrationInput,
    CalibrationLeakageError,
    PlattCalibrator,
    fit_calibrator,
    fit_platt_calibrator,
    select_normal_quantile_threshold,
)

# ---------------------------------------------------------------------------
# Independent naive test oracles
# ---------------------------------------------------------------------------


def _naive_platt_gradients(
    scores: Sequence[float],
    labels: Sequence[int],
    slope: float,
    intercept: float,
    l2: float,
) -> tuple[float, float]:
    """Pure-Python gradient of L2-regularized sum log-loss w.r.t. (slope, intercept)."""
    grad_a = l2 * slope
    grad_b = 0.0
    for x, y in zip(scores, labels, strict=True):
        z = slope * x + intercept
        if z >= 0.0:
            ez = math.exp(-z)
            p = 1.0 / (1.0 + ez)
        else:
            ez = math.exp(z)
            p = ez / (1.0 + ez)
        diff = p - float(y)
        grad_a += diff * x
        grad_b += diff
    return grad_a, grad_b


def _naive_conformal_quantile(normal_scores: Sequence[float], target_fpr: float) -> float:
    """Pure-Python finite-sample split-conformal quantile threshold oracle."""
    ordered = sorted(float(s) for s in normal_scores)
    n = len(ordered)
    k = math.ceil((n + 1) * (1.0 - target_fpr))
    k = max(1, min(n, k))
    return ordered[k - 1]


def _make_records(
    normal_scores: Sequence[float],
    defect_scores: Sequence[float],
    *,
    normal_split: str = "cal",
    defect_split: str = "val",
) -> list[CalibrationInput]:
    records = [
        CalibrationInput(sample_id=f"n_{i}", split=normal_split, label=0, raw_score=float(s))
        for i, s in enumerate(normal_scores)
    ]
    records.extend(
        CalibrationInput(sample_id=f"d_{i}", split=defect_split, label=1, raw_score=float(s))
        for i, s in enumerate(defect_scores)
    )
    return records


# ---------------------------------------------------------------------------
# 1. PlattCalibrator schema, immutability, bool & leakage validation
# ---------------------------------------------------------------------------


def test_platt_calibrator_schema_roundtrip_and_immutability() -> None:
    cal = PlattCalibrator(
        source_splits=("cal", "val"),
        slope=2.5,
        intercept=-1.2,
        threshold=0.65,
        target_fpr=0.05,
        achieved_cal_fpr=0.0,
        achieved_cal_recall=0.83,
        n_cal=12,
    )
    assert cal.method == "platt_scaling"
    reloaded = PlattCalibrator.model_validate_json(cal.model_dump_json())
    assert reloaded == cal

    with pytest.raises(ValidationError):
        cal.slope = 3.0

    with pytest.raises(ValidationError):
        PlattCalibrator.model_validate(
            {
                "source_splits": ("cal",),
                "slope": 1.0,
                "intercept": 0.0,
                "threshold": 0.5,
                "achieved_cal_fpr": 0.0,
                "achieved_cal_recall": 1.0,
                "n_cal": 4,
                "unexpected": 123,
            }
        )


@pytest.mark.parametrize("bad_splits", [("train",), ("cal", "test"), ("val", "holdout")])
def test_platt_calibrator_rejects_leakage_splits(bad_splits: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError, match="Disallowed calibration split"):
        PlattCalibrator(
            source_splits=bad_splits,
            slope=1.0,
            intercept=0.0,
            threshold=0.5,
            achieved_cal_fpr=0.0,
            achieved_cal_recall=1.0,
            n_cal=4,
        )


def test_platt_calibrator_rejects_empty_splits_negative_slope_and_invalid_n_cal() -> None:
    with pytest.raises(ValidationError):
        PlattCalibrator(
            source_splits=(),
            slope=1.0,
            intercept=0.0,
            threshold=0.5,
            achieved_cal_fpr=0.0,
            achieved_cal_recall=1.0,
            n_cal=4,
        )
    with pytest.raises(ValidationError):
        PlattCalibrator(
            source_splits=("cal",),
            slope=-0.1,
            intercept=0.0,
            threshold=0.5,
            achieved_cal_fpr=0.0,
            achieved_cal_recall=1.0,
            n_cal=4,
        )
    with pytest.raises(ValidationError):
        PlattCalibrator(
            source_splits=("cal",),
            slope=1.0,
            intercept=0.0,
            threshold=0.5,
            achieved_cal_fpr=0.0,
            achieved_cal_recall=1.0,
            n_cal=0,
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "slope",
        "intercept",
        "threshold",
        "target_fpr",
        "achieved_cal_fpr",
        "achieved_cal_recall",
        "n_cal",
    ],
)
def test_platt_calibrator_rejects_bools_on_numeric_fields(field_name: str) -> None:
    kwargs: dict[str, object] = {
        "source_splits": ("cal",),
        "slope": 1.0,
        "intercept": 0.0,
        "threshold": 0.5,
        "target_fpr": 0.05,
        "achieved_cal_fpr": 0.0,
        "achieved_cal_recall": 1.0,
        "n_cal": 6,
    }
    kwargs[field_name] = True
    with pytest.raises(ValidationError):
        PlattCalibrator(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field_name",
    ["slope", "intercept", "threshold", "target_fpr", "achieved_cal_fpr", "achieved_cal_recall"],
)
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_platt_calibrator_rejects_non_finite_floats(field_name: str, bad_val: float) -> None:
    kwargs: dict[str, object] = {
        "source_splits": ("cal",),
        "slope": 1.0,
        "intercept": 0.0,
        "threshold": 0.5,
        "target_fpr": 0.05,
        "achieved_cal_fpr": 0.0,
        "achieved_cal_recall": 1.0,
        "n_cal": 6,
    }
    kwargs[field_name] = bad_val
    with pytest.raises(ValidationError):
        PlattCalibrator(**kwargs)  # type: ignore[arg-type]


def test_platt_calibrator_predict_proba_and_label() -> None:
    cal = PlattCalibrator(
        source_splits=("cal",),
        slope=2.0,
        intercept=-1.0,
        threshold=0.5,
        achieved_cal_fpr=0.0,
        achieved_cal_recall=1.0,
        n_cal=4,
    )
    empty = cal.predict_proba([])
    assert empty.shape == (0,)
    assert empty.dtype == np.float64

    probs = cal.predict_proba([-100.0, 0.0, 0.5, 1.0, 5.0])
    assert probs.dtype == np.float64
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert math.isclose(probs[2], 0.5, rel_tol=1e-12)

    labels = cal.predict_label([0.0, 0.5, 1.0])
    assert labels.dtype == np.int64
    assert labels.tolist() == [0, 1, 1]

    with pytest.raises(ValueError):
        cal.predict_proba([True, False])
    with pytest.raises(ValueError):
        cal.predict_proba([0.1, float("nan")])
    with pytest.raises(ValueError):
        cal.predict_proba(np.array([[0.1, 0.2]]))


# ---------------------------------------------------------------------------
# 2. fit_platt_calibrator validation, leakage, optimality, small-sample fix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_split", ["train", "test", "holdout"])
def test_fit_platt_calibrator_rejects_leakage(bad_split: str) -> None:
    records = _make_records([0.05, 0.10], [0.80, 0.90], normal_split=bad_split)
    with pytest.raises(CalibrationLeakageError):
        fit_platt_calibrator(records)


def test_fit_platt_calibrator_argument_validation() -> None:
    valid = _make_records([0.05, 0.10], [0.80, 0.90])
    with pytest.raises(ValueError):
        fit_platt_calibrator([])
    with pytest.raises(ValueError):
        fit_platt_calibrator(
            [CalibrationInput(sample_id="n0", split="cal", label=0, raw_score=0.1)]
        )
    with pytest.raises(ValueError):
        fit_platt_calibrator(
            [CalibrationInput(sample_id="d0", split="cal", label=1, raw_score=0.9)]
        )
    with pytest.raises(ValueError):
        fit_platt_calibrator(valid, target_fpr=-0.01)
    with pytest.raises(ValueError):
        fit_platt_calibrator(valid, target_fpr=True)
    with pytest.raises(ValueError):
        fit_platt_calibrator(valid, l2=0.0)
    with pytest.raises(ValueError):
        fit_platt_calibrator(valid, l2=False)
    with pytest.raises(ValueError):
        fit_platt_calibrator(valid, max_iter=0)
    with pytest.raises(ValueError):
        fit_platt_calibrator(valid, max_iter=True)


def test_fit_platt_small_sample_avoids_pava_saturation() -> None:
    normal_scores = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15]
    defect_scores = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
    records = _make_records(normal_scores, defect_scores)

    pava_cal = fit_calibrator(records, target_fpr=0.05)
    platt_cal = fit_platt_calibrator(records, target_fpr=0.05, l2=1.0)

    # On separated n_cal=12, PAVA threshold collapses to 1.0 and defects snap to 1.0.
    assert pava_cal.threshold == 1.0
    assert float(pava_cal.predict_proba([0.50])[0]) == 1.0

    # Platt probabilities remain smooth and strictly interior to (0, 1).
    assert platt_cal.n_cal == 12
    assert platt_cal.slope > 0.0
    assert platt_cal.threshold < 1.0
    assert platt_cal.achieved_cal_fpr <= 0.05
    assert platt_cal.achieved_cal_recall == 1.0

    probe_probs = platt_cal.predict_proba([0.02, 0.15, 0.50, 0.90])
    assert np.all((probe_probs > 0.0) & (probe_probs < 1.0))
    assert float(probe_probs[0]) < 0.5
    assert np.all(np.diff(probe_probs) > 0.0)


@pytest.mark.parametrize("l2", [0.1, 1.0, 5.0])
def test_fit_platt_gradient_optimality_against_naive_oracle(l2: float) -> None:
    normal_scores = [0.02, 0.06, 0.11, 0.18, 0.25, 0.35]
    defect_scores = [0.30, 0.45, 0.62, 0.74, 0.88, 0.95]
    records = _make_records(normal_scores, defect_scores)

    cal = fit_platt_calibrator(records, target_fpr=0.05, l2=l2, max_iter=50)
    all_scores = [r.raw_score for r in records]
    all_labels = [r.label for r in records]
    grad_a, grad_b = _naive_platt_gradients(all_scores, all_labels, cal.slope, cal.intercept, l2)

    assert abs(grad_a) < 1e-4
    assert abs(grad_b) < 1e-4


def test_fit_platt_large_scores_and_inverted_slope_clamp() -> None:
    large_records = _make_records([10.0, 12.0, 15.0], [50.0, 60.0, 80.0])
    cal_large = fit_platt_calibrator(large_records, target_fpr=0.05, l2=1.0, max_iter=50)
    grad_a, grad_b = _naive_platt_gradients(
        [r.raw_score for r in large_records],
        [r.label for r in large_records],
        cal_large.slope,
        cal_large.intercept,
        1.0,
    )
    assert abs(grad_a) < 1e-4
    assert abs(grad_b) < 1e-4

    # Inverted scores would yield negative unconstrained slope -> clamped to 0.0, b = logit(mean(y))
    inverted_records = _make_records([0.8, 0.9, 0.95, 0.99], [0.05, 0.10])
    cal_inv = fit_platt_calibrator(inverted_records, target_fpr=0.05, l2=1.0)
    expected_b = math.log((2.0 / 6.0) / (4.0 / 6.0))
    assert cal_inv.slope == 0.0
    assert math.isclose(cal_inv.intercept, expected_b, rel_tol=1e-12, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 3. select_normal_quantile_threshold finite-sample conformal quantile checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 6, 12, 19, 20, 39, 100])
@pytest.mark.parametrize("target_fpr", [0.0, 0.05, 0.10, 0.50, 1.0])
def test_select_normal_quantile_threshold_matches_conformal_oracle(
    n: int, target_fpr: float
) -> None:
    rng = np.random.default_rng(seed=n * 100 + int(target_fpr * 100))
    scores = rng.normal(loc=0.2, scale=0.05, size=n)
    got = select_normal_quantile_threshold(scores, target_fpr=target_fpr)
    expected = _naive_conformal_quantile(scores.tolist(), target_fpr)
    assert math.isclose(got, expected, rel_tol=0.0, abs_tol=1e-15)


def test_select_normal_quantile_threshold_edge_guards() -> None:
    with pytest.raises(ValueError):
        select_normal_quantile_threshold([])
    with pytest.raises(ValueError):
        select_normal_quantile_threshold(np.empty(0, dtype=np.float64))
    with pytest.raises(ValueError):
        select_normal_quantile_threshold([0.1, float("nan")])
    with pytest.raises(ValueError):
        select_normal_quantile_threshold([0.1, float("inf")])
    with pytest.raises(ValueError):
        select_normal_quantile_threshold([0.1, True])
    with pytest.raises(ValueError):
        select_normal_quantile_threshold(np.array([[0.1, 0.2]]))
    with pytest.raises(ValueError):
        select_normal_quantile_threshold([0.1, 0.2], target_fpr=-0.01)
    with pytest.raises(ValueError):
        select_normal_quantile_threshold([0.1, 0.2], target_fpr=1.01)
    with pytest.raises(ValueError):
        select_normal_quantile_threshold([0.1, 0.2], target_fpr=True)


# ---------------------------------------------------------------------------
# 4. Torch-free import and package export guard
# ---------------------------------------------------------------------------


def test_eval_exports_and_torch_free_import() -> None:
    script = (
        "import sys; "
        "import defectops.eval as ev; "
        "assert 'torch' not in sys.modules, 'torch imported eagerly'; "
        "assert 'torchvision' not in sys.modules, 'torchvision imported eagerly'; "
        "expected = {'PlattCalibrator', 'fit_platt_calibrator', "
        "'select_normal_quantile_threshold', 'IsotonicCalibrator', 'fit_calibrator'}; "
        "missing = expected - set(ev.__all__); "
        "assert not missing, f'Missing exports: {missing}'; "
        "assert all(hasattr(ev, name) for name in expected)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
