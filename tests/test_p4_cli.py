"""Tests for P4 CLI subcommands (export, bench), P6 phase gate, and torch-free exports."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from defectops.cli import main
from defectops.eval import ParetoBenchmarkReport
from defectops.export import OnnxExportResult, QuantizedArtifactResult
from defectops.models import StudentConfig, StudentDefectPredictor


def test_cli_export_full_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "onnx_full"
    rc = main(
        [
            "export",
            "--output-dir",
            str(out_dir),
            "--image-size",
            "64",
            "--seed",
            "42",
            "--base-channels",
            "16",
            "--json",
        ]
    )
    assert rc == 0

    payload = json.loads(capsys.readouterr().out)
    assert set(payload.keys()) == {"fp32", "fp16", "int8"}

    fp32 = OnnxExportResult.model_validate(payload["fp32"])
    fp16 = QuantizedArtifactResult.model_validate(payload["fp16"])
    int8 = QuantizedArtifactResult.model_validate(payload["int8"])

    assert Path(fp32.onnx_path) == out_dir / "student_fp32.onnx"
    assert Path(fp32.onnx_path).is_file()
    assert fp32.parity_passed is True
    assert fp32.image_size == 64

    assert Path(fp16.output_onnx_path) == out_dir / "student_fp16.onnx"
    assert Path(fp16.output_onnx_path).is_file()
    assert fp16.variant == "fp16"

    assert Path(int8.output_onnx_path) == out_dir / "student_int8.onnx"
    assert Path(int8.output_onnx_path).is_file()
    assert int8.variant == "int8_ptq"
    assert int8.num_cal_samples == 12


def test_cli_export_skip_quantize_text_and_checkpoint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "onnx_fp32_only"
    rc = main(
        [
            "export",
            "--output-dir",
            str(out_dir),
            "--image-size",
            "64",
            "--skip-quantize",
        ]
    )
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "export ok:" in out_text
    assert "fp32=" in out_text
    assert "fp16=" not in out_text
    assert "int8=" not in out_text
    assert (out_dir / "student_fp32.onnx").is_file()
    assert not (out_dir / "student_fp16.onnx").exists()
    assert not (out_dir / "student_int8.onnx").exists()

    # Also verify exporting from an existing student checkpoint and full human summary
    ckpt_path = tmp_path / "student.pt"
    predictor = StudentDefectPredictor(StudentConfig(image_size=64, base_channels=16, seed=7))
    predictor.save_checkpoint(ckpt_path)

    ckpt_out_dir = tmp_path / "onnx_from_ckpt"
    rc_ckpt = main(
        [
            "export",
            "--output-dir",
            str(ckpt_out_dir),
            "--image-size",
            "64",
            "--checkpoint",
            str(ckpt_path),
        ]
    )
    assert rc_ckpt == 0
    ckpt_text = capsys.readouterr().out
    assert "export ok:" in ckpt_text
    assert "fp32=" in ckpt_text
    assert "fp16=" in ckpt_text
    assert "int8=" in ckpt_text
    assert (ckpt_out_dir / "student_fp32.onnx").is_file()
    assert (ckpt_out_dir / "student_fp16.onnx").is_file()
    assert (ckpt_out_dir / "student_int8.onnx").is_file()


def test_cli_bench_json_and_markdown(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    json_dir = tmp_path / "bench_json"
    rc_json = main(
        [
            "bench",
            "--output-dir",
            str(json_dir),
            "--warmup",
            "2",
            "--runs",
            "5",
            "--image-size",
            "64",
            "--seed",
            "42",
            "--json",
        ]
    )
    assert rc_json == 0
    report = ParetoBenchmarkReport.model_validate_json(capsys.readouterr().out)
    assert report.image_size == 64
    assert report.warmup_runs == 2
    assert report.timed_runs == 5
    assert report.hardware_tag
    assert [row.variant for row in report.rows] == [
        "student_fp32",
        "student_fp16",
        "student_int8",
    ]
    for row in report.rows:
        assert len(row.onnx_sha256) == 64
        assert row.model_size_mb > 0.0
        assert row.fps > 0.0
        assert row.p95_ms >= row.p50_ms

    md_dir = tmp_path / "bench_md"
    rc_md = main(
        [
            "bench",
            "--output-dir",
            str(md_dir),
            "--warmup",
            "2",
            "--runs",
            "5",
            "--image-size",
            "64",
        ]
    )
    assert rc_md == 0
    out_md = capsys.readouterr().out
    assert "## DefectOps ONNX Pareto Benchmark Report" in out_md
    assert "`student_fp32`" in out_md
    assert "`student_fp16`" in out_md
    assert "`student_int8`" in out_md
    assert "| Variant | Size (MB) | p50 (ms) | p95 (ms) | FPS | Peak RSS (MB) |" in out_md


def test_phase_todo_p6_docker_exits_2() -> None:
    from defectops._phase import todo

    with pytest.raises(SystemExit) as exc_info:
        todo("P6", "docker")
    assert exc_info.value.code == 2


def test_p4_packages_are_torch_free() -> None:
    check_script = (
        "import sys; "
        "import defectops.export as exp; "
        "import defectops.eval as ev; "
        "import defectops.models as mdl; "
        "import defectops.cli as cli; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'torchvision' not in sys.modules, 'torchvision was imported eagerly'; "
        "expected_export = {"
        "'OnnxDefectPredictor', 'OnnxExportResult', 'OnnxParityError', "
        "'export_model_to_onnx', 'preprocess_rgb_for_onnx', 'verify_onnx_parity', "
        "'QuantizationAuditResult', 'QuantizationCalSample', 'QuantizationCollapseError', "
        "'QuantizedArtifactResult', 'convert_onnx_to_fp16', 'quantize_onnx_int8_static', "
        "'verify_int8_no_collapse'"
        "}; "
        "assert not (expected_export - set(exp.__all__)); "
        "expected_eval_bench = {"
        "'BenchmarkConfig', 'VariantBenchmarkRow', 'ParetoBenchmarkReport', "
        "'detect_hardware_tag', 'benchmark_onnx_variant', 'run_onnx_benchmark', "
        "'run_fixture_pareto_benchmark', 'format_benchmark_markdown'"
        "}; "
        "assert not (expected_eval_bench - set(ev.__all__)); "
        "expected_models_distill = {"
        "'StudentConfig', 'DistillConfig', 'DistillRunSummary', "
        "'InvertedBottleneckBlock', 'StudentDefectNet', 'StudentDefectPredictor', "
        "'compute_distillation_loss', 'run_distillation'"
        "}; "
        "assert not (expected_models_distill - set(mdl.__all__)); "
        "assert cli._PHASE_STUBS == {}"
    )
    completed = subprocess.run(
        [sys.executable, "-c", check_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_models_lazy_distill_and_eval_benchmark_exports() -> None:
    import defectops.eval as ev
    import defectops.models as mdl

    assert mdl.StudentConfig is not None
    assert mdl.DistillConfig is not None
    assert mdl.DistillRunSummary is not None
    assert mdl.InvertedBottleneckBlock is not None
    assert mdl.StudentDefectNet is not None
    assert mdl.StudentDefectPredictor is not None
    assert mdl.compute_distillation_loss is not None
    assert mdl.run_distillation is not None

    assert ev.BenchmarkConfig is not None
    assert ev.VariantBenchmarkRow is not None
    assert ev.ParetoBenchmarkReport is not None
    assert ev.detect_hardware_tag is not None
    assert ev.benchmark_onnx_variant is not None
    assert ev.run_onnx_benchmark is not None
    assert ev.run_fixture_pareto_benchmark is not None
    assert ev.format_benchmark_markdown is not None

    with pytest.raises(AttributeError):
        _ = ev.__getattr__("nonexistent_eval_symbol")
