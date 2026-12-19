"""Tests for PyTorch-free ONNX Pareto benchmarker (ADR-017)."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from defectops.data.fetch import file_sha256
from defectops.data.fixtures import generate_sample_arrays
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


def test_benchmark_module_import_is_pytorch_free() -> None:
    """Importing defectops.eval.benchmark must NOT load torch into sys.modules."""
    script = (
        "import sys; "
        "import defectops.eval.benchmark as bench; "
        "assert 'torch' not in sys.modules, 'torch was imported on module import'; "
        "cfg = bench.BenchmarkConfig(warmup_runs=2, timed_runs=5, image_size=64); "
        "tag = bench.detect_hardware_tag(); "
        "assert tag.endswith('-CPU'); "
        "assert 'torch' not in sys.modules, 'torch loaded during config/tag check'; "
        "print('BENCH_TORCH_FREE_OK')"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "BENCH_TORCH_FREE_OK" in proc.stdout


def test_benchmark_config_validation() -> None:
    """BenchmarkConfig enforces bounds, divisibility, immutability, and bool rejection."""
    cfg = BenchmarkConfig()
    assert cfg.warmup_runs == 10
    assert cfg.timed_runs == 100
    assert cfg.image_size == 112
    assert cfg.seed == 42
    assert cfg.hardware_tag is None

    with pytest.raises(ValidationError):
        cfg.warmup_runs = 5

    with pytest.raises(ValidationError):
        BenchmarkConfig.model_validate({"unknown_field": 1})

    # Reject bool and np.bool_ on all numeric fields
    for field_name in ("warmup_runs", "timed_runs", "image_size", "seed"):
        for bad_bool in (True, False, np.bool_(True), np.bool_(False)):
            bad_payload: dict[str, object] = {field_name: bad_bool}
            with pytest.raises(ValidationError):
                BenchmarkConfig.model_validate(bad_payload)

    # Bounds and divisibility checks
    with pytest.raises(ValidationError):
        BenchmarkConfig(warmup_runs=0)
    with pytest.raises(ValidationError):
        BenchmarkConfig(timed_runs=4)
    with pytest.raises(ValidationError):
        BenchmarkConfig(image_size=24)
    with pytest.raises(ValidationError):
        BenchmarkConfig(image_size=100)
    with pytest.raises(ValidationError):
        BenchmarkConfig(seed=-1)
    with pytest.raises(ValidationError):
        BenchmarkConfig(hardware_tag="   ")

    custom = BenchmarkConfig(
        warmup_runs=1,
        timed_runs=5,
        image_size=64,
        seed=0,
        hardware_tag="Custom-Edge-CPU",
    )
    assert custom.hardware_tag == "Custom-Edge-CPU"


def test_detect_hardware_tag() -> None:
    """detect_hardware_tag reflects OS, architecture, and requested execution provider."""
    sys_name = platform.system() or "UnknownOS"
    arch = platform.machine() or "UnknownArch"

    cpu_default = detect_hardware_tag()
    assert cpu_default == f"{sys_name}-{arch}-CPU"
    assert detect_hardware_tag(["CPUExecutionProvider"]) == f"{sys_name}-{arch}-CPU"

    cuda_tag = detect_hardware_tag(["CUDAExecutionProvider"])
    assert cuda_tag == f"{sys_name}-{arch}-CUDA"
    cuda_fallback = detect_hardware_tag(["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert cuda_fallback == f"{sys_name}-{arch}-CUDA"


def test_run_onnx_benchmark_error_checks(tmp_path: Path) -> None:
    """Empty variant_paths raises ValueError; missing onnx_path raises FileNotFoundError."""
    with pytest.raises(ValueError, match="non-empty"):
        run_onnx_benchmark({})

    missing = tmp_path / "does_not_exist.onnx"
    with pytest.raises(FileNotFoundError):
        benchmark_onnx_variant(missing, variant="student_fp32")

    with pytest.raises(FileNotFoundError):
        run_onnx_benchmark({"student_fp32": missing})

    with pytest.raises(ValueError, match="variant"):
        benchmark_onnx_variant(missing, variant="   ")

    with pytest.raises(ValueError, match="providers"):
        benchmark_onnx_variant(missing, variant="student_fp32", providers=[])


def test_run_fixture_pareto_benchmark_and_markdown(tmp_path: Path) -> None:
    """End-to-end fixture Pareto benchmark covers fp32, fp16, int8 and clean Markdown output."""
    cfg = BenchmarkConfig(warmup_runs=2, timed_runs=6, image_size=64, seed=42)
    report = run_fixture_pareto_benchmark(output_dir=tmp_path, config=cfg)

    assert isinstance(report, ParetoBenchmarkReport)
    assert report.schema_version == "1.0"
    assert report.image_size == 64
    assert report.warmup_runs == 2
    assert report.timed_runs == 6
    assert report.hardware_tag == detect_hardware_tag()
    assert len(report.rows) == 3

    variants = tuple(row.variant for row in report.rows)
    assert variants == ("student_fp32", "student_fp16", "student_int8")

    by_variant: dict[str, VariantBenchmarkRow] = {row.variant: row for row in report.rows}
    for row in report.rows:
        assert row.p50_ms > 0.0
        assert row.p95_ms >= row.p50_ms
        assert row.fps > 0.0
        assert row.model_size_mb > 0.0
        assert row.peak_rss_mb >= 0.0
        assert len(row.onnx_sha256) == 64
        assert row.onnx_sha256 == file_sha256(Path(row.onnx_path))
        assert row.hardware_tag == report.hardware_tag

    assert by_variant["student_fp16"].model_size_mb < by_variant["student_fp32"].model_size_mb

    md = format_benchmark_markdown(report)
    for token in (
        "Variant",
        "Size (MB)",
        "p50 (ms)",
        "p95 (ms)",
        "FPS",
        "Peak RSS (MB)",
        "SHA-256",
        "Hardware",
        "student_fp32",
        "student_fp16",
        "student_int8",
        report.hardware_tag,
    ):
        assert token in md, f"Markdown output missing expected token: {token}"

    # Verify global RNG isolation on benchmark_onnx_variant
    random.seed(999)
    np.random.seed(999)
    py_before = random.getstate()
    np_before = np.random.get_state()

    fp32_path = Path(by_variant["student_fp32"].onnx_path)
    _ = benchmark_onnx_variant(fp32_path, variant="student_fp32", config=cfg)

    assert random.getstate() == py_before
    np_after = np.random.get_state()
    assert isinstance(np_before, tuple) and isinstance(np_after, tuple)
    assert np_before[0] == np_after[0]
    assert np.array_equal(np_before[1], np_after[1])
    assert np_before[2:] == np_after[2:]

    # Verify benchmark_onnx_variant executes cleanly in a PyTorch-free subprocess
    script = (
        "import sys; "
        "from pathlib import Path; "
        "import defectops.eval.benchmark as bench; "
        f"row = bench.benchmark_onnx_variant(Path({str(fp32_path)!r}), "
        "variant='student_fp32', "
        "config=bench.BenchmarkConfig(warmup_runs=1, timed_runs=5, image_size=64)); "
        "assert row.p50_ms > 0.0 and row.fps > 0.0; "
        "assert 'torch' not in sys.modules, 'torch loaded during ONNX benchmark'; "
        "print('ORT_BENCH_TORCH_FREE_OK')"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "ORT_BENCH_TORCH_FREE_OK" in proc.stdout


def test_run_onnx_benchmark_cell4_predictor_signature(tmp_path: Path) -> None:
    """run_onnx_benchmark also supports notebooks/colab_distill_quantize.ipynb Cell 4 signature."""
    from defectops.export import (
        OnnxDefectPredictor,
        QuantizationCalSample,
        convert_onnx_to_fp16,
        export_model_to_onnx,
        quantize_onnx_int8_static,
    )
    from defectops.models.distill import StudentConfig, StudentDefectPredictor

    student = StudentDefectPredictor(StudentConfig(image_size=64, seed=42, device="cpu"))
    fp32_path = tmp_path / "cell4_fp32.onnx"
    fp16_path = tmp_path / "cell4_fp16.onnx"
    int8_path = tmp_path / "cell4_int8.onnx"

    export_res = export_model_to_onnx(student.net, fp32_path, image_size=64, opset_version=17)
    fp16_res = convert_onnx_to_fp16(fp32_path, fp16_path)

    cal_samples: list[QuantizationCalSample] = []
    val_samples: list[tuple[np.ndarray, int, bool]] = []
    for idx, label in ((0, 0), (1, 0), (2, 1), (3, 1)):
        cal_rgb, _, _ = generate_sample_arrays(
            "pcb_micro", "cal", idx, label, seed=42, image_size=64
        )
        cal_samples.append(
            QuantizationCalSample(sample_id=f"pcb_cal_{idx:02d}", split="cal", image=cal_rgb)
        )
        val_rgb, val_mask, _ = generate_sample_arrays(
            "pcb_micro", "val", idx, label, seed=42, image_size=64
        )
        is_micro = bool(0 < np.count_nonzero(val_mask) <= 64)
        val_samples.append((val_rgb, label, is_micro))

    int8_res = quantize_onnx_int8_static(fp32_path, int8_path, cal_samples, image_size=64)

    fp32_onnx = OnnxDefectPredictor(
        fp32_path, image_size=64, variant="fp32", expected_sha256=export_res.onnx_sha256
    )
    fp16_onnx = OnnxDefectPredictor(
        fp16_path, image_size=64, variant="fp16", expected_sha256=fp16_res.output_sha256
    )
    int8_onnx = OnnxDefectPredictor(
        int8_path, image_size=64, variant="onnx_int8", expected_sha256=int8_res.output_sha256
    )

    report = run_onnx_benchmark(student, fp32_onnx, fp16_onnx, int8_onnx, val_samples)
    assert isinstance(report, ParetoBenchmarkReport)
    assert len(report.rows) == 4
    assert tuple(r.variant for r in report.rows) == (
        "pytorch_fp32",
        "student_fp32",
        "student_fp16",
        "student_int8",
    )
    for row in report.rows:
        assert row.p50_ms > 0.0
        assert row.p95_ms >= row.p50_ms
        assert row.fps > 0.0
        assert row.model_size_mb > 0.0
        assert len(row.onnx_sha256) == 64

    with pytest.raises(ValueError, match="val_samples"):
        run_onnx_benchmark(student, fp32_onnx, fp16_onnx, int8_onnx, [])

    with pytest.raises(TypeError):
        run_onnx_benchmark({"student_fp32": fp32_path}, fp32_onnx)  # type: ignore[call-overload]

    with pytest.raises(TypeError):
        run_onnx_benchmark(student)  # type: ignore[call-overload]


def test_benchmark_tracemalloc_fallback_and_report_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When OS RSS probe returns None, tracemalloc fallback reports finite peak_rss_mb >= 0."""
    import defectops.eval.benchmark as bench_mod

    monkeypatch.setattr(bench_mod, "_read_os_rss_mb", lambda: None)
    cfg = BenchmarkConfig(warmup_runs=1, timed_runs=5, image_size=64, seed=7)
    report = run_fixture_pareto_benchmark(output_dir=tmp_path, config=cfg)
    assert len(report.rows) == 3
    for row in report.rows:
        assert row.peak_rss_mb >= 0.0

    with pytest.raises(ValidationError):
        ParetoBenchmarkReport(
            hardware_tag="Windows-AMD64-CPU",
            image_size=64,
            warmup_runs=1,
            timed_runs=5,
            rows=(),
        )

    with pytest.raises(ValidationError):
        VariantBenchmarkRow(
            variant="student_fp32",
            onnx_path="a.onnx",
            onnx_sha256="a" * 64,
            model_size_mb=True,
            p50_ms=1.0,
            p95_ms=2.0,
            fps=100.0,
            peak_rss_mb=10.0,
            hardware_tag="Windows-AMD64-CPU",
        )
