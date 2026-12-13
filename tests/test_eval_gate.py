"""Tests for pre-registered evaluation gates, fixture eval runner, and negative controls."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
from pydantic import ValidationError

from defectops.data.fixtures import CATEGORIES
from defectops.eval.calibrate import CalibrationInput, fit_calibrator
from defectops.eval.metrics import EvaluationMetrics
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
from defectops.models.baseline import ResNet18PatchCore


def _make_metrics(
    *,
    image_auroc: float = 0.95,
    pixel_aupro: float = 0.85,
    defect_f1: float = 0.85,
    recall_at_5pct_fpr: float = 0.85,
    ece: float = 0.08,
    fpr_at_threshold: float = 0.04,
    threshold: float = 0.50,
    num_samples: int = 12,
    num_defects: int = 6,
) -> EvaluationMetrics:
    return EvaluationMetrics(
        image_auroc=image_auroc,
        pixel_aupro=pixel_aupro,
        defect_f1=defect_f1,
        recall_at_5pct_fpr=recall_at_5pct_fpr,
        ece=ece,
        fpr_at_threshold=fpr_at_threshold,
        threshold=threshold,
        num_samples=num_samples,
        num_defects=num_defects,
    )


@pytest.fixture(scope="module")
def val_eval_report() -> EvalReport:
    """Run deterministic val fixture evaluation once per test module."""
    return run_fixture_eval(split="val", seed=42, image_size=256, pretrained=False)


@pytest.fixture(scope="module")
def val_negative_report() -> NegativeGateReport:
    """Run deterministic val negative gate controls once per test module."""
    return run_negative_gate_controls(split="val", seed=42, image_size=256)


def test_eval_run_import_stays_torch_free() -> None:
    """Importing defectops.eval.run must not eagerly load torch or torchvision."""
    code = (
        "import sys; "
        "import defectops.eval.run as run; "
        "assert 'torch' not in sys.modules, 'torch imported eagerly'; "
        "assert 'torchvision' not in sys.modules, 'torchvision imported eagerly'; "
        "assert run.OFFLINE_CI_BASELINE_THRESHOLDS.min_clean_image_auroc == 0.75"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_gate_models_validation_and_profiles() -> None:
    """Validate threshold profiles, immutability, bounds, extra forbid, and bool rejection."""
    assert OFFLINE_CI_BASELINE_THRESHOLDS.min_clean_image_auroc == 0.75
    assert OFFLINE_CI_BASELINE_THRESHOLDS.min_clean_pixel_aupro == 0.55
    assert OFFLINE_CI_BASELINE_THRESHOLDS.min_clean_recall_at_5pct_fpr == 0.60
    assert OFFLINE_CI_BASELINE_THRESHOLDS.max_clean_ece == 0.25
    assert OFFLINE_CI_BASELINE_THRESHOLDS.min_ood_s1_image_auroc == 0.52

    assert PRODUCTION_BENCHMARK_THRESHOLDS.min_clean_image_auroc == 0.90
    assert PRODUCTION_BENCHMARK_THRESHOLDS.min_clean_pixel_aupro == 0.75
    assert PRODUCTION_BENCHMARK_THRESHOLDS.min_clean_recall_at_5pct_fpr == 0.75
    assert PRODUCTION_BENCHMARK_THRESHOLDS.max_clean_ece == 0.20
    assert PRODUCTION_BENCHMARK_THRESHOLDS.min_ood_s1_image_auroc == 0.80
    assert GateThresholds() == PRODUCTION_BENCHMARK_THRESHOLDS

    with pytest.raises(ValidationError):
        OFFLINE_CI_BASELINE_THRESHOLDS.min_clean_image_auroc = 0.5

    with pytest.raises(ValidationError):
        GateThresholds.model_validate({"unknown_threshold": 0.5})

    for bad_val in (-0.01, 1.01, math.nan, math.inf, True, False):
        with pytest.raises((ValidationError, ValueError)):
            GateThresholds(min_clean_image_auroc=bad_val)

    check = GateCheckResult(
        name="clean_image_auroc",
        metric_value=0.95,
        threshold=0.90,
        comparator=">=",
        passed=True,
    )
    verdict = GateVerdict(passed=True, checks=(check,), failed_checks=())
    assert verdict.passed is True

    with pytest.raises(ValidationError):
        GateCheckResult(
            name="  ",
            metric_value=0.9,
            threshold=0.9,
            comparator=">=",
            passed=True,
        )

    with pytest.raises(ValidationError):
        EvalRow(
            model_name="m",
            variant="fp32",
            regime="clean",
            split="train",
            metrics=_make_metrics(),
            per_category_auroc={"pcb_micro": 1.0},
        )


def test_evaluate_gate_against_production_benchmark_thresholds() -> None:
    """Verify pass, boundary equality, and single-metric breach behavior on ADR-011 gate."""
    clean_ok = _make_metrics(
        image_auroc=0.95,
        pixel_aupro=0.85,
        recall_at_5pct_fpr=0.88,
        ece=0.08,
    )
    ood_ok = _make_metrics(image_auroc=0.86)
    verdict = evaluate_gate(clean_ok, ood_ok, thresholds=PRODUCTION_BENCHMARK_THRESHOLDS)
    assert verdict.passed is True
    assert verdict.failed_checks == ()
    assert len(verdict.checks) == 5

    # Boundary equality passes all 5 checks
    clean_exact = _make_metrics(
        image_auroc=0.90,
        pixel_aupro=0.75,
        recall_at_5pct_fpr=0.75,
        ece=0.20,
    )
    ood_exact = _make_metrics(image_auroc=0.80)
    exact_verdict = evaluate_gate(
        clean_exact, ood_exact, thresholds=PRODUCTION_BENCHMARK_THRESHOLDS
    )
    assert exact_verdict.passed is True
    assert exact_verdict.failed_checks == ()

    # Each individual metric breach fails exclusively that check
    breach_cases = [
        ("clean_image_auroc", _make_metrics(image_auroc=0.899), ood_ok),
        ("clean_pixel_aupro", _make_metrics(pixel_aupro=0.749), ood_ok),
        ("clean_recall_at_5pct_fpr", _make_metrics(recall_at_5pct_fpr=0.749), ood_ok),
        ("clean_ece", _make_metrics(ece=0.201), ood_ok),
        ("ood_s1_image_auroc", clean_ok, _make_metrics(image_auroc=0.799)),
    ]
    for expected_failed, clean_m, ood_m in breach_cases:
        res = evaluate_gate(clean_m, ood_m, thresholds=PRODUCTION_BENCHMARK_THRESHOLDS)
        assert res.passed is False
        assert res.failed_checks == (expected_failed,)


def test_run_fixture_eval_val_passes_offline_ci_baseline(val_eval_report: EvalReport) -> None:
    """run_fixture_eval(split='val') passes all 5 OFFLINE_CI_BASELINE_THRESHOLDS checks."""
    assert val_eval_report.schema_version == "1.0"
    assert val_eval_report.seed == 42
    assert val_eval_report.split == "val"
    assert val_eval_report.model_name == "baseline_resnet18_patchcore"
    assert val_eval_report.variant == "fp32"

    regimes = [row.regime for row in val_eval_report.rows]
    assert regimes == [
        "clean",
        "ood_s1_gaussian_blur",
        "ood_s1_low_light",
        "ood_s1_compound",
        "ood_s2_compound",
    ]
    for row in val_eval_report.rows:
        assert row.split == "val"
        assert set(row.per_category_auroc.keys()) == set(CATEGORIES)
        assert row.metrics.num_samples == 12
        assert row.metrics.num_defects == 6

    assert val_eval_report.gate.passed is True
    assert val_eval_report.gate.failed_checks == ()
    assert len(val_eval_report.gate.checks) == 5
    assert all(check.passed for check in val_eval_report.gate.checks)


def test_run_fixture_eval_zero_leakage_split_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify calibration never sees test (or val when evaluating val) and fit sees only train."""
    fit_counts: list[int] = []
    cal_splits_seen: list[set[str]] = []

    orig_fit = ResNet18PatchCore.fit

    def spy_fit(self: ResNet18PatchCore, normal_images: list) -> ResNet18PatchCore:
        fit_counts.append(len(normal_images))
        return orig_fit(self, normal_images)

    def spy_fit_calibrator(
        records: list[CalibrationInput],
        *,
        target_fpr: float = 0.05,
    ):
        cal_splits_seen.append({rec.split for rec in records})
        return fit_calibrator(records, target_fpr=target_fpr)

    monkeypatch.setattr(ResNet18PatchCore, "fit", spy_fit)
    monkeypatch.setattr("defectops.eval.run.fit_calibrator", spy_fit_calibrator)

    run_fixture_eval(split="val", seed=42, image_size=64, pretrained=False)
    assert fit_counts == [4, 4, 4]
    assert cal_splits_seen == [{"cal"}, {"cal"}, {"cal"}]

    fit_counts.clear()
    cal_splits_seen.clear()

    test_report = run_fixture_eval(split="test", seed=42, image_size=64, pretrained=False)
    assert test_report.split == "test"
    assert fit_counts == [4, 4, 4]
    assert cal_splits_seen == [{"cal", "val"}, {"cal", "val"}, {"cal", "val"}]

    with pytest.raises(ValueError, match="split must be 'val' or 'test'"):
        run_fixture_eval(split="train")  # type: ignore[arg-type]


def test_run_negative_gate_controls_pass_with_preconditions(
    val_negative_report: NegativeGateReport,
) -> None:
    """All 3 sabotage negative controls pass with preconditions and gate rejection asserted."""
    assert val_negative_report.passed is True
    by_name = {ctrl.name: ctrl for ctrl in val_negative_report.controls}
    assert set(by_name.keys()) == {
        "inverted_scores",
        "zeroed_heatmaps",
        "overconfident_uncalibrated",
    }

    expected_checks = {
        "inverted_scores": "clean_image_auroc",
        "zeroed_heatmaps": "clean_pixel_aupro",
        "overconfident_uncalibrated": "clean_ece",
    }
    for name, expected_check in expected_checks.items():
        ctrl = by_name[name]
        assert ctrl.precondition_passed is True, f"{name} precondition failed: {ctrl}"
        assert ctrl.gate_rejected is True, f"{name} did not reject gate: {ctrl}"
        assert ctrl.passed is True
        assert expected_check in ctrl.failed_checks
        assert isinstance(ctrl, NegativeControlResult)


def test_negative_gate_control_fails_if_precondition_not_met(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control must fail if baseline score is too weak for the mutation precondition."""
    weak_metrics = _make_metrics(
        image_auroc=0.20,
        pixel_aupro=0.20,
        recall_at_5pct_fpr=0.20,
        ece=0.90,
    )

    def fake_metrics_from_predictions(_preds: object) -> EvaluationMetrics:
        return weak_metrics

    monkeypatch.setattr(
        "defectops.eval.run._metrics_from_predictions",
        fake_metrics_from_predictions,
    )
    report = run_negative_gate_controls(split="val", seed=42, image_size=64)
    assert report.passed is False
    for ctrl in report.controls:
        assert ctrl.precondition_passed is False
        assert ctrl.passed is False


def test_format_eval_markdown_includes_regimes_and_verdict(val_eval_report: EvalReport) -> None:
    """format_eval_markdown renders all regimes and PASS/FAIL gate statuses clearly."""
    pass_md = format_eval_markdown(val_eval_report)
    assert "Gate Verdict:** `PASSED`" in pass_md
    for row in val_eval_report.rows:
        assert f"`{row.regime}`" in pass_md
    assert "| PASS |" in pass_md

    clean_row = next(r for r in val_eval_report.rows if r.regime == "clean")
    ood_row = next(r for r in val_eval_report.rows if r.regime == "ood_s1_compound")
    prod_verdict = evaluate_gate(
        clean_row.metrics, ood_row.metrics, thresholds=PRODUCTION_BENCHMARK_THRESHOLDS
    )
    fail_report = val_eval_report.model_copy(update={"gate": prod_verdict})
    fail_md = format_eval_markdown(fail_report)
    assert "Gate Verdict:** `FAILED`" in fail_md
    assert "| FAIL |" in fail_md
    assert "| PASS |" in fail_md
