"""Evaluation metrics, split-isolated score calibration, gates, and ONNX benchmarks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from defectops.eval.calibrate import (
    ALLOWED_CALIBRATION_SPLITS,
    CalibrationInput,
    CalibrationLeakageError,
    IsotonicCalibrator,
    PlattCalibrator,
    fit_calibrator,
    fit_platt_calibrator,
    select_normal_quantile_threshold,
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

if TYPE_CHECKING:
    from defectops.eval.benchmark import (
        BenchmarkConfig,
        ParetoBenchmarkReport,
        VariantBenchmarkRow,
        benchmark_onnx_variant,
        detect_hardware_tag,
        format_benchmark_markdown,
        run_fixture_pareto_benchmark,
        run_onnx_benchmark,
    )

__all__ = [
    "ALLOWED_CALIBRATION_SPLITS",
    "BenchmarkConfig",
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
    "ParetoBenchmarkReport",
    "PlattCalibrator",
    "VariantBenchmarkRow",
    "benchmark_onnx_variant",
    "compute_defect_f1",
    "compute_ece",
    "compute_image_auroc",
    "compute_pixel_aupro",
    "compute_recall_at_fpr",
    "detect_hardware_tag",
    "evaluate_gate",
    "evaluate_predictions",
    "fit_calibrator",
    "fit_platt_calibrator",
    "format_benchmark_markdown",
    "format_eval_markdown",
    "run_fixture_eval",
    "run_fixture_pareto_benchmark",
    "run_negative_gate_controls",
    "run_onnx_benchmark",
    "select_normal_quantile_threshold",
]

_BENCHMARK_EXPORTS = frozenset(
    {
        "BenchmarkConfig",
        "ParetoBenchmarkReport",
        "VariantBenchmarkRow",
        "benchmark_onnx_variant",
        "detect_hardware_tag",
        "format_benchmark_markdown",
        "run_fixture_pareto_benchmark",
        "run_onnx_benchmark",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily load ONNX benchmark exports to avoid circular imports with defectops.export."""
    if name in _BENCHMARK_EXPORTS:
        from defectops.eval import benchmark

        return getattr(benchmark, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
