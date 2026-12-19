"""Tests for P2 CLI subcommands (eval, gate-negative) and torch-free eval/models exports."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from defectops.cli import main
from defectops.eval import (
    OFFLINE_CI_BASELINE_THRESHOLDS,
    PRODUCTION_BENCHMARK_THRESHOLDS,
    EvalReport,
    GateCheckResult,
    GateVerdict,
    NegativeControlResult,
    NegativeGateReport,
)


def test_cli_eval_val_json_and_output_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_path = tmp_path / "reports" / "eval_val.json"
    rc = main(["eval", "--split", "val", "--json", "--output", str(out_path)])
    assert rc == 0
    assert out_path.is_file()

    stdout_text = capsys.readouterr().out
    stdout_report = EvalReport.model_validate_json(stdout_text)
    file_report = EvalReport.model_validate_json(out_path.read_text(encoding="utf-8"))

    assert stdout_report == file_report
    assert stdout_report.split == "val"
    assert stdout_report.gate.passed is True
    assert len(stdout_report.rows) == 5


def test_cli_eval_val_markdown(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["eval", "--split", "val"])
    assert rc == 0
    out_md = capsys.readouterr().out
    assert "## DefectOps Evaluation Report" in out_md
    assert "Gate Verdict:** `PASSED`" in out_md
    assert "| Regime | Image AUROC | Pixel AUPRO |" in out_md
    assert "`clean`" in out_md
    assert "`ood_s1_compound`" in out_md


def test_cli_eval_returns_1_when_gate_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from defectops.eval.metrics import EvaluationMetrics
    from defectops.eval.run import EvalRow

    failing_check = GateCheckResult(
        name="clean_image_auroc",
        metric_value=0.40,
        threshold=0.75,
        comparator=">=",
        passed=False,
    )
    failing_metrics = EvaluationMetrics(
        image_auroc=0.40,
        pixel_aupro=0.20,
        defect_f1=0.30,
        recall_at_5pct_fpr=0.20,
        ece=0.45,
        fpr_at_threshold=0.10,
        threshold=0.50,
        num_samples=12,
        num_defects=6,
    )
    failing_report = EvalReport(
        seed=42,
        split="val",
        model_name="baseline_resnet18_patchcore",
        variant="fp32",
        rows=(
            EvalRow(
                model_name="baseline_resnet18_patchcore",
                variant="fp32",
                regime="clean",
                split="val",
                metrics=failing_metrics,
                per_category_auroc={"pcb_micro": 0.40},
            ),
        ),
        gate=GateVerdict(
            passed=False,
            checks=(failing_check,),
            failed_checks=("clean_image_auroc",),
        ),
    )

    monkeypatch.setattr(
        "defectops.eval.run.run_fixture_eval",
        lambda **_kwargs: failing_report,
    )
    rc = main(["eval", "--split", "val"])
    assert rc == 1
    out_md = capsys.readouterr().out
    assert "Gate Verdict:** `FAILED`" in out_md
    assert "| FAIL |" in out_md


def test_cli_gate_negative_val_json_and_human(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_json = main(["gate-negative", "--split", "val", "--json"])
    assert rc_json == 0
    neg_report = NegativeGateReport.model_validate_json(capsys.readouterr().out)
    assert neg_report.passed is True
    assert len(neg_report.controls) == 3
    names = {ctrl.name for ctrl in neg_report.controls}
    assert names == {"inverted_scores", "zeroed_heatmaps", "overconfident_uncalibrated"}
    for ctrl in neg_report.controls:
        assert ctrl.precondition_passed is True
        assert ctrl.gate_rejected is True
        assert ctrl.passed is True

    # Verify human-readable formatting and exit 0 without recomputing PatchCore
    monkeypatch.setattr(
        "defectops.eval.run.run_negative_gate_controls",
        lambda **_kwargs: neg_report,
    )
    rc_human = main(["gate-negative", "--split", "val"])
    assert rc_human == 0
    out_text = capsys.readouterr().out
    assert "gate-negative verdict: PASSED" in out_text
    for name in names:
        assert name in out_text
    assert "precondition_passed=True" in out_text
    assert "gate_rejected=True" in out_text
    assert "passed=True" in out_text

    # Verify exit 1 when any negative control fails
    failed_report = NegativeGateReport(
        passed=False,
        controls=(
            NegativeControlResult(
                name="inverted_scores",
                precondition_passed=False,
                precondition_detail="baseline too weak",
                gate_rejected=False,
                failed_checks=(),
                passed=False,
            ),
        ),
    )
    monkeypatch.setattr(
        "defectops.eval.run.run_negative_gate_controls",
        lambda **_kwargs: failed_report,
    )
    rc_fail = main(["gate-negative", "--split", "val"])
    assert rc_fail == 1
    out_fail = capsys.readouterr().out
    assert "gate-negative verdict: FAILED" in out_fail
    assert "passed=False" in out_fail


def test_phase_todo_p6_docker_exits_2() -> None:
    from defectops._phase import todo

    with pytest.raises(SystemExit) as exc_info:
        todo("P6", "docker")
    assert exc_info.value.code == 2


def test_eval_and_models_packages_are_torch_free() -> None:
    assert OFFLINE_CI_BASELINE_THRESHOLDS.min_clean_image_auroc == 0.75
    assert PRODUCTION_BENCHMARK_THRESHOLDS.min_clean_image_auroc == 0.90

    check_script = (
        "import sys; "
        "import defectops.eval as ev; "
        "import defectops.models as mdl; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'torchvision' not in sys.modules, 'torchvision was imported eagerly'; "
        "expected_eval = {"
        "'OFFLINE_CI_BASELINE_THRESHOLDS', 'PRODUCTION_BENCHMARK_THRESHOLDS', "
        "'GateThresholds', 'GateCheckResult', 'GateVerdict', "
        "'EvalRow', 'EvalReport', 'NegativeControlResult', 'NegativeGateReport', "
        "'evaluate_gate', 'format_eval_markdown', 'run_fixture_eval', "
        "'run_negative_gate_controls', 'EvaluationMetrics', 'IsotonicCalibrator', "
        "'CalibrationInput', 'CalibrationLeakageError', 'fit_calibrator'"
        "}; "
        "missing_eval = expected_eval - set(ev.__all__); "
        "assert not missing_eval, f'Missing eval exports: {missing_eval}'; "
        "expected_models = {'DefectPredictor', 'PredictionOutput', "
        "'PatchCoreConfig', 'ResNet18PatchCore'}; "
        "missing_models = expected_models - set(mdl.__all__); "
        "assert not missing_models, f'Missing models exports: {missing_models}'"
    )
    completed = subprocess.run(
        [sys.executable, "-c", check_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
