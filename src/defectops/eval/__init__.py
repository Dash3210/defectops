"""Evaluation metrics, split-isolated score calibration, and pre-registered gates."""

from __future__ import annotations

from defectops.eval.calibrate import (
    ALLOWED_CALIBRATION_SPLITS,
    CalibrationInput,
    CalibrationLeakageError,
    IsotonicCalibrator,
    fit_calibrator,
)
from defectops.eval.metrics import (
    EvaluationMetrics,
    compute_defect_f1,
    compute_ece,
    compute_image_auroc,
    compute_pixel_aupro,
    compute_recall_at_fpr,
    evaluate_predictions,
)
from defectops.eval.run import (
    OFFLINE_CI_BASELINE_THRESHOLDS,
    PRODUCTION_BENCHMARK_THRESHOLDS,
    EvalReport,
    EvalRow,
    GateCheckResult,
    GateThresholds,
    GateVerdict,
    NegativeControlResult,
    NegativeGateReport,
    evaluate_gate,
    format_eval_markdown,
    run_fixture_eval,
    run_negative_gate_controls,
)

__all__ = [
    "ALLOWED_CALIBRATION_SPLITS",
    "CalibrationInput",
    "CalibrationLeakageError",
    "EvalReport",
    "EvalRow",
    "EvaluationMetrics",
    "GateCheckResult",
    "GateThresholds",
    "GateVerdict",
    "IsotonicCalibrator",
    "NegativeControlResult",
    "NegativeGateReport",
    "OFFLINE_CI_BASELINE_THRESHOLDS",
    "PRODUCTION_BENCHMARK_THRESHOLDS",
    "compute_defect_f1",
    "compute_ece",
    "compute_image_auroc",
    "compute_pixel_aupro",
    "compute_recall_at_fpr",
    "evaluate_gate",
    "evaluate_predictions",
    "fit_calibrator",
    "format_eval_markdown",
    "run_fixture_eval",
    "run_negative_gate_controls",
]
