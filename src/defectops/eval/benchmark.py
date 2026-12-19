"""PyTorch-free hardware-tagged ONNX Pareto latency, size, and RSS benchmarker (ADR-017)."""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import platform
import sys
import time
import tracemalloc
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, overload

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from defectops.data.fetch import file_sha256
from defectops.eval.metrics import _reject_bool_input
from defectops.export.onnx_export import OnnxDefectPredictor
from defectops.models.base import DefectPredictor

SCHEMA_VERSION: str = "1.0"
_BYTES_PER_MIB: float = 1024.0 * 1024.0
_CAL_SPLIT_SCHEDULE: tuple[tuple[int, int], ...] = ((0, 0), (1, 0), (2, 1), (3, 1))

_PROVIDER_ACCEL_MAP: tuple[tuple[str, str], ...] = (
    ("CUDAExecutionProvider", "CUDA"),
    ("TensorrtExecutionProvider", "TensorRT"),
    ("CoreMLExecutionProvider", "CoreML"),
    ("DmlExecutionProvider", "DirectML"),
    ("ROCMExecutionProvider", "ROCm"),
)


def _validate_non_blank_str(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


class _ProcessMemoryCounters(ctypes.Structure):
    """Windows PROCESS_MEMORY_COUNTERS struct for GetProcessMemoryInfo."""

    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class BenchmarkConfig(BaseModel):
    """Immutable configuration for hardware-tagged ONNX latency and RSS benchmarking."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    warmup_runs: int = Field(default=10, ge=1)
    timed_runs: int = Field(default=100, ge=5)
    image_size: int = Field(default=112, ge=32)
    seed: int = Field(default=42, ge=0)
    hardware_tag: str | None = None

    @field_validator("warmup_runs", "timed_runs", "image_size", "seed", mode="before")
    @classmethod
    def _reject_numeric_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("image_size")
    @classmethod
    def _validate_image_size_divisible_by_8(cls, value: int) -> int:
        if value % 8 != 0:
            raise ValueError(f"image_size ({value}) must be divisible by 8")
        return value

    @field_validator("hardware_tag")
    @classmethod
    def _validate_hardware_tag(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_non_blank_str(value, "hardware_tag").strip()


class VariantBenchmarkRow(BaseModel):
    """Immutable latency, throughput, size, and RSS benchmark metrics for one model variant."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    variant: str = Field(min_length=1)
    onnx_path: str = Field(min_length=1)
    onnx_sha256: str = Field(min_length=64, max_length=64)
    model_size_mb: float = Field(ge=0.0, allow_inf_nan=False)
    p50_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p95_ms: float = Field(ge=0.0, allow_inf_nan=False)
    fps: float = Field(gt=0.0, allow_inf_nan=False)
    peak_rss_mb: float = Field(ge=0.0, allow_inf_nan=False)
    hardware_tag: str = Field(min_length=1)

    @field_validator(
        "model_size_mb",
        "p50_ms",
        "p95_ms",
        "fps",
        "peak_rss_mb",
        mode="before",
    )
    @classmethod
    def _reject_numeric_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("variant", "onnx_path", "onnx_sha256", "hardware_tag")
    @classmethod
    def _validate_strings(cls, value: str, info: Any) -> str:
        return _validate_non_blank_str(value, str(info.field_name))


class ParetoBenchmarkReport(BaseModel):
    """Immutable hardware-tagged Pareto latency/size/RSS benchmark report across variants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = SCHEMA_VERSION
    hardware_tag: str = Field(min_length=1)
    image_size: int = Field(ge=32)
    warmup_runs: int = Field(ge=1)
    timed_runs: int = Field(ge=5)
    rows: tuple[VariantBenchmarkRow, ...]

    @field_validator("image_size", "warmup_runs", "timed_runs", mode="before")
    @classmethod
    def _reject_numeric_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("schema_version", "hardware_tag")
    @classmethod
    def _validate_strings(cls, value: str, info: Any) -> str:
        return _validate_non_blank_str(value, str(info.field_name))

    @field_validator("rows")
    @classmethod
    def _validate_non_empty_rows(
        cls, value: tuple[VariantBenchmarkRow, ...]
    ) -> tuple[VariantBenchmarkRow, ...]:
        if not value:
            raise ValueError("rows must be non-empty")
        return value


def detect_hardware_tag(providers: Sequence[str] | None = None) -> str:
    """Build a pure-stdlib hardware tag such as ``Windows-AMD64-CPU`` or ``Linux-x86_64-CUDA``."""
    system = platform.system().strip() or "UnknownOS"
    machine = platform.machine().strip() or "UnknownArch"

    accelerator = "CPU"
    if providers:
        provider_set = {str(p).strip() for p in providers}
        for provider_name, label in _PROVIDER_ACCEL_MAP:
            if provider_name in provider_set:
                accelerator = label
                break
    return f"{system}-{machine}-{accelerator}"


def _read_os_rss_mb() -> float | None:
    """Query current process peak/working-set RSS in MiB using OS-native stdlib APIs."""
    if sys.platform == "win32":
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        try:
            kernel32 = windll.kernel32
            psapi = windll.psapi
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_ProcessMemoryCounters),
                ctypes.c_uint32,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                rss_bytes = max(int(counters.PeakWorkingSetSize), int(counters.WorkingSetSize))
                return max(0.0, float(rss_bytes) / _BYTES_PER_MIB)
        except (OSError, AttributeError):
            return None
        return None

    try:
        resource_mod = importlib.import_module("resource")
        usage = resource_mod.getrusage(resource_mod.RUSAGE_SELF)
        maxrss = float(usage.ru_maxrss)
        if sys.platform == "darwin":
            return max(0.0, maxrss / _BYTES_PER_MIB)
        return max(0.0, maxrss / 1024.0)
    except (ImportError, OSError, AttributeError):
        return None


def _measure_predictor_runs(
    predictor: DefectPredictor,
    inputs: Sequence[np.ndarray],
    *,
    warmup_runs: int,
    timed_runs: int,
) -> tuple[float, float, float, float]:
    """Run warmup + timed inference passes and return ``(p50_ms, p95_ms, fps, peak_rss_mb)``."""
    num_inputs = len(inputs)
    for idx in range(warmup_runs):
        predictor.predict(inputs[idx % num_inputs])

    initial_rss = _read_os_rss_mb()
    use_tracemalloc = initial_rss is None
    started_tracemalloc = False
    if use_tracemalloc and not tracemalloc.is_tracing():
        tracemalloc.start()
        started_tracemalloc = True

    latencies_ms: list[float] = []
    peak_rss_mb: float = initial_rss if initial_rss is not None else 0.0
    try:
        for idx in range(timed_runs):
            sample_rgb = inputs[idx % num_inputs]
            start = time.perf_counter()
            predictor.predict(sample_rgb)
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            latencies_ms.append(elapsed_ms)

            if not use_tracemalloc:
                current_rss = _read_os_rss_mb()
                if current_rss is not None and current_rss > peak_rss_mb:
                    peak_rss_mb = current_rss

        if use_tracemalloc:
            _, traced_peak = tracemalloc.get_traced_memory()
            peak_rss_mb = max(0.0, float(traced_peak) / _BYTES_PER_MIB)
    finally:
        if started_tracemalloc:
            tracemalloc.stop()

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    p50_ms = float(np.percentile(lat_arr, 50))
    p95_ms = float(np.percentile(lat_arr, 95))
    fps = float(1000.0 / max(float(np.mean(lat_arr)), 1e-6))
    return p50_ms, p95_ms, fps, max(0.0, peak_rss_mb)


def _extract_predictor_artifact_info(
    predictor: DefectPredictor,
    variant: str,
) -> tuple[str, str, float]:
    """Resolve ``(onnx_path, onnx_sha256, model_size_mb)`` without importing torch."""
    raw_path = getattr(predictor, "onnx_path", None)
    if raw_path is not None:
        artifact = Path(raw_path)
        if not artifact.is_file():
            raise FileNotFoundError(f"ONNX model not found: {artifact}")
        sha_attr = getattr(predictor, "onnx_sha256", None)
        sha_hex = (
            sha_attr.strip()
            if isinstance(sha_attr, str) and len(sha_attr.strip()) == 64
            else file_sha256(artifact)
        )
        size_mb = float(artifact.stat().st_size) / _BYTES_PER_MIB
        return str(artifact), sha_hex, size_mb

    net = getattr(predictor, "net", None)
    total_bytes = 0
    digest = hashlib.sha256()
    if net is not None and hasattr(net, "parameters"):
        tensors: list[Any] = list(net.parameters())
        if hasattr(net, "buffers"):
            tensors.extend(net.buffers())
        for tensor in tensors:
            total_bytes += int(tensor.numel()) * int(tensor.element_size())
            digest.update(tensor.detach().cpu().numpy().tobytes())
    else:
        digest.update(f"{predictor.model_name}:{variant}".encode())

    return f"in_memory://{variant}", digest.hexdigest(), float(total_bytes) / _BYTES_PER_MIB


def benchmark_onnx_variant(
    onnx_path: Path,
    *,
    variant: str,
    config: BenchmarkConfig | None = None,
    providers: Sequence[str] | None = None,
) -> VariantBenchmarkRow:
    """Benchmark a single ONNX artifact with deterministic synthetic input and isolated RNG."""
    variant_name = _validate_non_blank_str(variant, "variant").strip()
    if providers is not None and len(providers) == 0:
        raise ValueError("providers must be non-empty when specified")

    cfg = config if config is not None else BenchmarkConfig()
    artifact = Path(onnx_path)
    if not artifact.is_file():
        raise FileNotFoundError(f"ONNX model not found: {artifact}")

    hardware_tag = (
        cfg.hardware_tag if cfg.hardware_tag is not None else detect_hardware_tag(providers)
    )
    predictor = OnnxDefectPredictor(
        artifact,
        image_size=cfg.image_size,
        variant=variant_name,
        providers=providers,
    )

    rng = np.random.Generator(np.random.PCG64(cfg.seed))
    sample_rgb = rng.integers(
        0, 256, size=(cfg.image_size, cfg.image_size, 3), dtype=np.uint8
    )

    p50_ms, p95_ms, fps, peak_rss_mb = _measure_predictor_runs(
        predictor,
        (sample_rgb,),
        warmup_runs=cfg.warmup_runs,
        timed_runs=cfg.timed_runs,
    )
    model_size_mb = float(artifact.stat().st_size) / _BYTES_PER_MIB

    return VariantBenchmarkRow(
        variant=variant_name,
        onnx_path=str(artifact),
        onnx_sha256=predictor.onnx_sha256,
        model_size_mb=model_size_mb,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        fps=fps,
        peak_rss_mb=peak_rss_mb,
        hardware_tag=hardware_tag,
    )


def _benchmark_predictor_quad(
    student: DefectPredictor,
    fp32_onnx: DefectPredictor,
    fp16_onnx: DefectPredictor,
    int8_onnx: DefectPredictor,
    val_samples: Sequence[tuple[np.ndarray, int, bool]],
    *,
    config: BenchmarkConfig | None = None,
    providers: Sequence[str] | None = None,
) -> ParetoBenchmarkReport:
    """Benchmark ``(student, fp32_onnx, fp16_onnx, int8_onnx)`` on notebook Cell 4 samples."""
    if not val_samples:
        raise ValueError("val_samples must be non-empty")

    images: list[np.ndarray] = [sample[0] for sample in val_samples]
    inferred_size = getattr(fp32_onnx, "image_size", None)
    if not isinstance(inferred_size, int) or inferred_size < 32 or inferred_size % 8 != 0:
        student_cfg = getattr(student, "config", None)
        cfg_size = getattr(student_cfg, "image_size", None)
        if isinstance(cfg_size, int) and cfg_size >= 32 and cfg_size % 8 == 0:
            inferred_size = cfg_size
        else:
            inferred_size = max(32, (int(images[0].shape[0]) // 8) * 8)

    cfg = (
        config
        if config is not None
        else BenchmarkConfig(
            warmup_runs=2,
            timed_runs=max(5, len(images)),
            image_size=inferred_size,
        )
    )
    hardware_tag = (
        cfg.hardware_tag if cfg.hardware_tag is not None else detect_hardware_tag(providers)
    )

    predictors: tuple[tuple[str, DefectPredictor], ...] = (
        ("pytorch_fp32", student),
        ("student_fp32", fp32_onnx),
        ("student_fp16", fp16_onnx),
        ("student_int8", int8_onnx),
    )

    rows: list[VariantBenchmarkRow] = []
    for variant_name, pred in predictors:
        onnx_path_str, sha256_hex, size_mb = _extract_predictor_artifact_info(pred, variant_name)
        p50_ms, p95_ms, fps, peak_rss_mb = _measure_predictor_runs(
            pred,
            images,
            warmup_runs=cfg.warmup_runs,
            timed_runs=cfg.timed_runs,
        )
        rows.append(
            VariantBenchmarkRow(
                variant=variant_name,
                onnx_path=onnx_path_str,
                onnx_sha256=sha256_hex,
                model_size_mb=size_mb,
                p50_ms=p50_ms,
                p95_ms=p95_ms,
                fps=fps,
                peak_rss_mb=peak_rss_mb,
                hardware_tag=hardware_tag,
            )
        )

    return ParetoBenchmarkReport(
        schema_version=SCHEMA_VERSION,
        hardware_tag=hardware_tag,
        image_size=cfg.image_size,
        warmup_runs=cfg.warmup_runs,
        timed_runs=cfg.timed_runs,
        rows=tuple(rows),
    )


@overload
def run_onnx_benchmark(
    variant_paths: Mapping[str, Path],
    *,
    config: BenchmarkConfig | None = None,
    providers: Sequence[str] | None = None,
) -> ParetoBenchmarkReport: ...


@overload
def run_onnx_benchmark(
    variant_paths: DefectPredictor,
    fp32_onnx: DefectPredictor,
    fp16_onnx: DefectPredictor,
    int8_onnx: DefectPredictor,
    val_samples: Sequence[tuple[np.ndarray, int, bool]],
    *,
    config: BenchmarkConfig | None = None,
    providers: Sequence[str] | None = None,
) -> ParetoBenchmarkReport: ...


def run_onnx_benchmark(
    variant_paths: Mapping[str, Path] | DefectPredictor,
    fp32_onnx: DefectPredictor | None = None,
    fp16_onnx: DefectPredictor | None = None,
    int8_onnx: DefectPredictor | None = None,
    val_samples: Sequence[tuple[np.ndarray, int, bool]] | None = None,
    *,
    config: BenchmarkConfig | None = None,
    providers: Sequence[str] | None = None,
) -> ParetoBenchmarkReport:
    """Benchmark an ordered mapping of ONNX variants (or the 4-predictor Colab Cell 4 tuple)."""
    if isinstance(variant_paths, Mapping):
        if any(arg is not None for arg in (fp32_onnx, fp16_onnx, int8_onnx, val_samples)):
            raise TypeError("Unexpected positional arguments when variant_paths is a Mapping")
        if not variant_paths:
            raise ValueError("variant_paths must be non-empty")

        cfg = config if config is not None else BenchmarkConfig()
        hardware_tag = (
            cfg.hardware_tag if cfg.hardware_tag is not None else detect_hardware_tag(providers)
        )
        rows = tuple(
            benchmark_onnx_variant(
                Path(onnx_path),
                variant=variant_name,
                config=cfg,
                providers=providers,
            )
            for variant_name, onnx_path in variant_paths.items()
        )
        return ParetoBenchmarkReport(
            schema_version=SCHEMA_VERSION,
            hardware_tag=hardware_tag,
            image_size=cfg.image_size,
            warmup_runs=cfg.warmup_runs,
            timed_runs=cfg.timed_runs,
            rows=rows,
        )

    if (
        fp32_onnx is None
        or fp16_onnx is None
        or int8_onnx is None
        or val_samples is None
    ):
        raise TypeError(
            "run_onnx_benchmark expects either Mapping[str, Path] or "
            "(student, fp32_onnx, fp16_onnx, int8_onnx, val_samples)"
        )

    return _benchmark_predictor_quad(
        variant_paths,
        fp32_onnx,
        fp16_onnx,
        int8_onnx,
        val_samples,
        config=config,
        providers=providers,
    )


def run_fixture_pareto_benchmark(
    *,
    output_dir: Path = Path("artifacts/eval_tmp/bench"),
    config: BenchmarkConfig | None = None,
) -> ParetoBenchmarkReport:
    """Export StudentDefectNet to FP32/FP16/INT8 (cal-only) and run ONNX Pareto benchmark."""
    from defectops.data.fixtures import CATEGORIES, generate_sample_arrays
    from defectops.export import (
        QuantizationCalSample,
        convert_onnx_to_fp16,
        export_model_to_onnx,
        quantize_onnx_int8_static,
    )
    from defectops.models.distill import StudentConfig, StudentDefectNet

    cfg = config if config is not None else BenchmarkConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    student_cfg = StudentConfig(image_size=cfg.image_size, seed=cfg.seed, device="cpu")
    student_net = StudentDefectNet(student_cfg).eval()

    fp32_path = out_dir / "student_fp32.onnx"
    fp16_path = out_dir / "student_fp16.onnx"
    int8_path = out_dir / "student_int8.onnx"

    export_model_to_onnx(
        student_net,
        fp32_path,
        image_size=cfg.image_size,
        opset_version=17,
        verify_parity=True,
        seed=cfg.seed,
    )
    convert_onnx_to_fp16(fp32_path, fp16_path)

    cal_samples: list[QuantizationCalSample] = []
    for category in CATEGORIES:
        for idx, label in _CAL_SPLIT_SCHEDULE:
            rgb, _, _ = generate_sample_arrays(
                category=category,
                split="cal",
                index=idx,
                label=label,
                seed=cfg.seed,
                image_size=cfg.image_size,
            )
            cal_samples.append(
                QuantizationCalSample(
                    sample_id=f"{category}_cal_{idx:02d}",
                    split="cal",
                    image=rgb,
                )
            )

    quantize_onnx_int8_static(
        fp32_path,
        int8_path,
        cal_samples,
        image_size=cfg.image_size,
    )

    return run_onnx_benchmark(
        {
            "student_fp32": fp32_path,
            "student_fp16": fp16_path,
            "student_int8": int8_path,
        },
        config=cfg,
    )


def format_benchmark_markdown(report: ParetoBenchmarkReport) -> str:
    """Format a ParetoBenchmarkReport as a clean GitHub-flavored Markdown table."""
    lines: list[str] = [
        "## DefectOps ONNX Pareto Benchmark Report",
        "",
        f"- **Schema Version:** `{report.schema_version}`",
        f"- **Hardware:** `{report.hardware_tag}`",
        f"- **Image Size:** `{report.image_size}x{report.image_size}`",
        f"- **Runs:** `{report.warmup_runs}` warmup / `{report.timed_runs}` timed",
        "",
        "| Variant | Size (MB) | p50 (ms) | p95 (ms) | FPS | Peak RSS (MB) | SHA-256 | Hardware |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in report.rows:
        short_sha = row.onnx_sha256[:12]
        lines.append(
            f"| `{row.variant}` | {row.model_size_mb:.3f} | {row.p50_ms:.3f} | "
            f"{row.p95_ms:.3f} | {row.fps:.2f} | {row.peak_rss_mb:.2f} | "
            f"`{short_sha}` | `{row.hardware_tag}` |"
        )
    return "\n".join(lines)


__all__ = [
    "BenchmarkConfig",
    "ParetoBenchmarkReport",
    "SCHEMA_VERSION",
    "VariantBenchmarkRow",
    "benchmark_onnx_variant",
    "detect_hardware_tag",
    "format_benchmark_markdown",
    "run_fixture_pareto_benchmark",
    "run_onnx_benchmark",
]
