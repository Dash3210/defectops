"""PyTorch-free FastAPI inference server and artifact preparation for DefectOps."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from defectops import __version__
from defectops.data.fetch import _validate_single_path_component
from defectops.data.fixtures import CATEGORIES, generate_sample_arrays
from defectops.eval.calibrate import IsotonicCalibrator
from defectops.eval.metrics import (
    _label_4_connected,
    _reject_bool_input,
    _validate_non_bool_int,
)
from defectops.export.onnx_export import OnnxDefectPredictor

STATIC_INDEX_PATH: Path = Path(__file__).with_name("static") / "index.html"

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_UPLOAD_CHUNK_SIZE: int = 64 * 1024
_DEFAULT_SAMPLE_IMAGE_SIZE: int = 128
_CAL_SPLIT_SCHEDULE: tuple[tuple[int, int], ...] = ((0, 0), (1, 0), (2, 1), (3, 1))
_ALLOWED_OUTCOMES: frozenset[str] = frozenset({"normal", "defect"})
_EVAL_METRIC_KEYS: tuple[str, ...] = (
    "model_size_mb",
    "p50_ms",
    "p95_ms",
    "fps",
    "peak_rss_mb",
)
_HEATMAP_STOPS: np.ndarray = np.asarray([0.0, 0.35, 0.70, 1.0], dtype=np.float32)
_HEATMAP_RGB: np.ndarray = np.asarray(
    [
        [20.0, 32.0, 48.0],
        [38.0, 120.0, 168.0],
        [217.0, 146.0, 59.0],
        [229.0, 83.0, 75.0],
    ],
    dtype=np.float32,
)
_FALLBACK_HTML: str = (
    "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
    "<title>DefectOps Inspection Console</title></head>"
    "<body><h1>DefectOps Inspection API</h1>"
    "<p>Static workbench UI is not installed at src/defectops/static/index.html.</p>"
    "</body></html>"
)


def _normalize_sha256(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a hex string")
    normalized = value.strip().lower()
    if not _SHA256_HEX_RE.fullmatch(normalized):
        raise ValueError(f"{field_name} must be a 64-character lowercase hex SHA-256 digest")
    return normalized


def _canonical_eval_sha256(eval_summary: dict[str, Any]) -> str:
    canonical_json = json.dumps(eval_summary, sort_keys=True)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


class ServeVariantSpec(BaseModel):
    """Immutable ONNX variant specification pinned inside ``serve_manifest.json``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    onnx_filename: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)
    image_size: int = Field(ge=1)

    @field_validator("image_size", mode="before")
    @classmethod
    def _reject_bool_image_size(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("onnx_filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        return _validate_single_path_component(value.strip(), "onnx_filename")

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        return _normalize_sha256(value, "sha256")


class ServeManifest(BaseModel):
    """Immutable deployment manifest tying ONNX variants, calibrator, and eval telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0"
    default_variant: str = "student_int8"
    variants: dict[str, ServeVariantSpec]
    calibrator: IsotonicCalibrator
    eval_summary: dict[str, Any]
    eval_sha256: str = Field(min_length=64, max_length=64)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != "1.0":
            raise ValueError(f"Unsupported manifest schema_version {value!r}; expected '1.0'")
        return value

    @field_validator("default_variant")
    @classmethod
    def _validate_default_variant(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("default_variant must be non-blank")
        return value.strip()

    @field_validator("eval_sha256")
    @classmethod
    def _validate_eval_sha256(cls, value: str) -> str:
        return _normalize_sha256(value, "eval_sha256")

    @model_validator(mode="after")
    def _validate_manifest_consistency(self) -> ServeManifest:
        if not self.variants:
            raise ValueError("variants must be non-empty")
        for key in self.variants:
            if not isinstance(key, str) or not key.strip():
                raise ValueError("variant names must be non-blank strings")
        if self.default_variant not in self.variants:
            raise ValueError(
                f"default_variant {self.default_variant!r} is missing from variants"
            )
        return self


class ServeConfig(BaseModel):
    """Immutable runtime configuration for the FastAPI inference service."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifacts_dir: Path = Path("artifacts/serve")
    default_variant: str = "student_int8"
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    max_image_pixels: int = Field(default=16_000_000, ge=1)

    @field_validator("max_upload_bytes", "max_image_pixels", mode="before")
    @classmethod
    def _reject_numeric_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("default_variant")
    @classmethod
    def _validate_default_variant(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("default_variant must be non-blank")
        return value.strip()


@dataclass(frozen=True)
class _LiveServeState:
    ready: bool
    default_variant: str
    predictors: dict[str, OnnxDefectPredictor]
    calibrator: IsotonicCalibrator | None
    artifact_hashes: dict[str, str]
    eval_summary: dict[str, Any]
    eval_sha256: str
    not_ready_reason: str


def _has_valid_image_magic(raw_bytes: bytes) -> bool:
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return True
    return len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP"


def _decode_and_validate_image(raw_bytes: bytes, max_image_pixels: int) -> np.ndarray:
    if not raw_bytes:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")
    if not _has_valid_image_magic(raw_bytes):
        raise HTTPException(
            status_code=422,
            detail="Unsupported image format; expected PNG, JPEG, or WEBP.",
        )

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise HTTPException(status_code=422, detail="Image dimensions must be positive.")
            if width * height > max_image_pixels:
                raise HTTPException(
                    status_code=422,
                    detail=f"Image pixel count exceeds maximum allowed ({max_image_pixels}).",
                )
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except HTTPException:
        raise
    except (
        Image.DecompressionBombError,
        Image.UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid or corrupted image file.",
        ) from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
        raise HTTPException(status_code=422, detail="Decoded image must be non-empty RGB.")
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _render_heatmap_png_b64(anomaly_map: np.ndarray) -> str:
    clipped = np.clip(np.asarray(anomaly_map, dtype=np.float32), 0.0, 1.0)
    flat = clipped.ravel()
    r = np.interp(flat, _HEATMAP_STOPS, _HEATMAP_RGB[:, 0]).reshape(clipped.shape)
    g = np.interp(flat, _HEATMAP_STOPS, _HEATMAP_RGB[:, 1]).reshape(clipped.shape)
    b = np.interp(flat, _HEATMAP_STOPS, _HEATMAP_RGB[:, 2]).reshape(clipped.shape)
    a = np.clip(48.0 + 207.0 * clipped, 48.0, 255.0)
    rgba = np.stack((r, g, b, a), axis=-1).astype(np.uint8)

    buf = BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_defect_boxes(
    anomaly_map: np.ndarray,
    *,
    mask_threshold: float = 0.5,
    max_boxes: int = 20,
) -> list[dict[str, Any]]:
    orig_h, orig_w = anomaly_map.shape
    work_map = np.asarray(anomaly_map, dtype=np.float32)
    scale_x = 1.0
    scale_y = 1.0

    max_dim = max(orig_h, orig_w)
    if max_dim > 256:
        scale = 256.0 / float(max_dim)
        work_w = max(1, int(round(orig_w * scale)))
        work_h = max(1, int(round(orig_h * scale)))
        resized = Image.fromarray(work_map, mode="F").resize(
            (work_w, work_h), resample=Image.Resampling.BILINEAR
        )
        work_map = np.asarray(resized, dtype=np.float32)
        scale_x = float(orig_w) / float(work_w)
        scale_y = float(orig_h) / float(work_h)

    fg_mask = work_map >= mask_threshold
    if not bool(np.any(fg_mask)):
        return []

    comp_map, num_comps = _label_4_connected(fg_mask, 0)
    boxes: list[dict[str, Any]] = []
    for comp_id in range(1, num_comps + 1):
        ys, xs = np.where(comp_map == comp_id)
        if ys.size == 0:
            continue
        x0 = max(0, min(orig_w - 1, int(math.floor(float(xs.min()) * scale_x))))
        y0 = max(0, min(orig_h - 1, int(math.floor(float(ys.min()) * scale_y))))
        x1 = max(x0 + 1, min(orig_w, int(math.ceil(float(xs.max() + 1) * scale_x))))
        y1 = max(y0 + 1, min(orig_h, int(math.ceil(float(ys.max() + 1) * scale_y))))
        peak_score = float(np.max(work_map[ys, xs]))
        boxes.append(
            {
                "x": x0,
                "y": y0,
                "w": x1 - x0,
                "h": y1 - y0,
                "peak_score": round(peak_score, 6),
            }
        )

    boxes.sort(key=lambda item: (-float(item["peak_score"]), int(item["y"]), int(item["x"])))
    return boxes[:max_boxes]


def _compute_quality_warning(rgb: np.ndarray) -> str | None:
    orig_h, orig_w = rgb.shape[:2]
    if min(orig_h, orig_w) < 32:
        return "Image resolution is below 32px; upsampling may blur fine defects."

    rgb_f = rgb.astype(np.float32, copy=False)
    luma = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    mean_luma = float(np.mean(luma))
    std_luma = float(np.std(luma))
    if mean_luma < 15.0:
        return "Low image brightness detected; inspection confidence may be degraded."
    if mean_luma > 245.0:
        return "Overexposed image detected; inspection confidence may be degraded."
    if std_luma < 5.0:
        return "Low image contrast detected; surface texture may be indistinct."
    return None


def _build_fixture_samples_payload() -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for category in CATEGORIES:
        for index, label in ((0, 0), (2, 1)):
            rgb, _, defect_type = generate_sample_arrays(
                category=category,
                split="test",
                index=index,
                label=label,
                seed=42,
                image_size=_DEFAULT_SAMPLE_IMAGE_SIZE,
            )
            buf = BytesIO()
            Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
            samples.append(
                {
                    "sample_id": f"{category}_test_{index:02d}",
                    "category": category,
                    "label": label,
                    "defect_type": defect_type,
                    "image_png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                }
            )
    return samples


def _load_serve_state(config: ServeConfig) -> _LiveServeState:
    artifacts_root = Path(config.artifacts_dir).resolve()
    manifest_path = artifacts_root / "serve_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("serve_manifest.json not found")

    manifest = ServeManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if _canonical_eval_sha256(manifest.eval_summary) != manifest.eval_sha256:
        raise ValueError("eval_sha256 mismatch against eval_summary")

    if config.default_variant not in manifest.variants:
        raise ValueError(
            f"Configured default_variant {config.default_variant!r} not found in manifest"
        )

    predictors: dict[str, OnnxDefectPredictor] = {}
    artifact_hashes: dict[str, str] = {}
    for variant_name, spec in manifest.variants.items():
        candidate = (artifacts_root / spec.onnx_filename).resolve()
        try:
            candidate.relative_to(artifacts_root)
        except ValueError as exc:
            raise ValueError(
                f"ONNX path escapes artifacts_dir for variant {variant_name!r}"
            ) from exc

        predictor = OnnxDefectPredictor(
            candidate,
            image_size=spec.image_size,
            variant=variant_name,
            expected_sha256=spec.sha256,
        )
        dummy = np.zeros((spec.image_size, spec.image_size, 3), dtype=np.uint8)
        check = predictor.predict(dummy)
        if not math.isfinite(check.image_score):
            raise ValueError(f"Non-finite self-check score for variant {variant_name!r}")
        if check.anomaly_map.shape != (spec.image_size, spec.image_size):
            raise ValueError(f"Unexpected self-check map shape for variant {variant_name!r}")

        predictors[variant_name] = predictor
        artifact_hashes[variant_name] = predictor.onnx_sha256

    return _LiveServeState(
        ready=True,
        default_variant=config.default_variant,
        predictors=predictors,
        calibrator=manifest.calibrator,
        artifact_hashes=artifact_hashes,
        eval_summary=manifest.eval_summary,
        eval_sha256=manifest.eval_sha256,
        not_ready_reason="",
    )


def _extract_reload_token(
    authorization: str | None,
    x_reload_token: str | None,
) -> str | None:
    if authorization is not None:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1]:
            return parts[1]
    if x_reload_token is not None and x_reload_token:
        return x_reload_token
    return None


def prepare_default_serve_artifacts(
    artifacts_dir: Path,
    *,
    image_size: int = 64,
    seed: int = 42,
    warmup_runs: int = 2,
    timed_runs: int = 5,
) -> Path:
    """Export FP32/FP16/INT8 student models, fit cal-only calibrator, and write manifest."""
    size = _validate_non_bool_int(image_size, "image_size", min_value=32)
    if size % 8 != 0:
        raise ValueError(f"image_size ({size}) must be divisible by 8")
    seed_val = _validate_non_bool_int(seed, "seed", min_value=0)
    warmup = _validate_non_bool_int(warmup_runs, "warmup_runs", min_value=1)
    timed = _validate_non_bool_int(timed_runs, "timed_runs", min_value=5)

    from defectops.eval.benchmark import BenchmarkConfig, run_onnx_benchmark
    from defectops.eval.calibrate import CalibrationInput, fit_calibrator
    from defectops.export.onnx_export import export_model_to_onnx
    from defectops.export.quantize import (
        QuantizationCalSample,
        convert_onnx_to_fp16,
        quantize_onnx_int8_static,
    )
    from defectops.models.distill import StudentConfig, StudentDefectNet

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    student_cfg = StudentConfig(image_size=size, seed=seed_val, device="cpu")
    student_net = StudentDefectNet(student_cfg).eval()

    fp32_path = out_dir / "student_fp32.onnx"
    fp16_path = out_dir / "student_fp16.onnx"
    int8_path = out_dir / "student_int8.onnx"

    fp32_result = export_model_to_onnx(
        student_net,
        fp32_path,
        image_size=size,
        opset_version=17,
        verify_parity=True,
        seed=seed_val,
    )
    fp16_result = convert_onnx_to_fp16(fp32_path, fp16_path)

    cal_samples: list[QuantizationCalSample] = []
    cal_records_meta: list[tuple[str, int, np.ndarray]] = []
    for category in CATEGORIES:
        for idx, label in _CAL_SPLIT_SCHEDULE:
            rgb, _, _ = generate_sample_arrays(
                category=category,
                split="cal",
                index=idx,
                label=label,
                seed=seed_val,
                image_size=size,
            )
            sample_id = f"{category}_cal_{idx:02d}"
            cal_samples.append(
                QuantizationCalSample(sample_id=sample_id, split="cal", image=rgb)
            )
            cal_records_meta.append((sample_id, label, rgb))

    int8_result = quantize_onnx_int8_static(
        fp32_path,
        int8_path,
        cal_samples,
        image_size=size,
    )

    int8_predictor = OnnxDefectPredictor(
        int8_path,
        image_size=size,
        variant="student_int8",
        expected_sha256=int8_result.output_sha256,
    )
    cal_inputs = [
        CalibrationInput(
            sample_id=sample_id,
            split="cal",
            label=label,
            raw_score=float(int8_predictor.predict(rgb).image_score),
        )
        for sample_id, label, rgb in cal_records_meta
    ]
    calibrator = fit_calibrator(cal_inputs)

    bench_report = run_onnx_benchmark(
        {
            "student_fp32": fp32_path,
            "student_fp16": fp16_path,
            "student_int8": int8_path,
        },
        config=BenchmarkConfig(
            warmup_runs=warmup,
            timed_runs=timed,
            image_size=size,
            seed=seed_val,
        ),
    )
    eval_summary = bench_report.model_dump(mode="json")
    eval_sha256 = _canonical_eval_sha256(eval_summary)

    manifest = ServeManifest(
        default_variant="student_int8",
        variants={
            "student_fp32": ServeVariantSpec(
                onnx_filename=fp32_path.name,
                sha256=fp32_result.onnx_sha256,
                image_size=size,
            ),
            "student_fp16": ServeVariantSpec(
                onnx_filename=fp16_path.name,
                sha256=fp16_result.output_sha256,
                image_size=size,
            ),
            "student_int8": ServeVariantSpec(
                onnx_filename=int8_path.name,
                sha256=int8_result.output_sha256,
                image_size=size,
            ),
        },
        calibrator=calibrator,
        eval_summary=eval_summary,
        eval_sha256=eval_sha256,
    )
    manifest_path = out_dir / "serve_manifest.json"
    _atomic_write_text(manifest_path, manifest.model_dump_json(indent=2) + "\n")
    return manifest_path


def create_app(config: ServeConfig | None = None) -> FastAPI:
    """Build the PyTorch-free FastAPI inference application."""
    cfg = config if config is not None else ServeConfig()
    lock = threading.RLock()

    try:
        initial_state = _load_serve_state(cfg)
    except Exception:
        initial_state = _LiveServeState(
            ready=False,
            default_variant=cfg.default_variant,
            predictors={},
            calibrator=None,
            artifact_hashes={},
            eval_summary={},
            eval_sha256="",
            not_ready_reason="Service artifacts unavailable or failed verification.",
        )

    state_holder: list[_LiveServeState] = [initial_state]
    samples_cache = _build_fixture_samples_payload()
    variant_counts: dict[str, list[int]] = {}

    registry = CollectorRegistry()
    inspections_total = Counter(
        "defectops_inspections_total",
        "Total inspections processed by model variant and outcome.",
        labelnames=("variant", "outcome"),
        registry=registry,
    )
    defect_rate_gauge = Gauge(
        "defectops_defect_rate",
        "Observed defect rate per model variant.",
        labelnames=("variant",),
        registry=registry,
    )
    inspection_latency_hist = Histogram(
        "defectops_inspection_latency_seconds",
        "Inspection latency in seconds per model variant.",
        labelnames=("variant",),
        registry=registry,
    )
    eval_metric_gauge = Gauge(
        "defectops_eval_metric",
        "Offline Pareto benchmark metrics per model variant.",
        labelnames=("variant", "metric"),
        registry=registry,
    )

    def _sync_metrics(live: _LiveServeState) -> None:
        if not live.ready:
            return
        for variant_name in live.predictors:
            counts = variant_counts.setdefault(variant_name, [0, 0])
            rate = (counts[1] / counts[0]) if counts[0] > 0 else 0.0
            defect_rate_gauge.labels(variant=variant_name).set(rate)

        rows = live.eval_summary.get("rows", [])
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                row_variant = row.get("variant")
                if not isinstance(row_variant, str) or row_variant not in live.predictors:
                    continue
                for metric_key in _EVAL_METRIC_KEYS:
                    raw_val = row.get(metric_key)
                    if isinstance(raw_val, int | float) and not isinstance(raw_val, bool):
                        eval_metric_gauge.labels(
                            variant=row_variant, metric=metric_key
                        ).set(float(raw_val))

    with lock:
        _sync_metrics(state_holder[0])

    app = FastAPI(title="DefectOps Inference Service", version=__version__)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        if STATIC_INDEX_PATH.is_file():
            return HTMLResponse(
                content=STATIC_INDEX_PATH.read_text(encoding="utf-8"),
                status_code=200,
            )
        return HTMLResponse(content=_FALLBACK_HTML, status_code=200)

    @app.get("/samples")
    async def samples() -> dict[str, Any]:
        return {"samples": samples_cache}

    @app.get("/health")
    async def health() -> dict[str, Any]:
        with lock:
            live = state_holder[0]
            return {
                "status": "ok" if live.ready else "degraded",
                "version": __version__,
                "device": "cpu",
                "ready": live.ready,
                "default_variant": live.default_variant,
                "loaded_variants": list(live.predictors.keys()),
                "artifact_hashes": dict(live.artifact_hashes),
            }

    @app.get("/ready")
    async def ready() -> JSONResponse:
        with lock:
            live = state_holder[0]
            if live.ready and live.calibrator is not None:
                return JSONResponse(
                    status_code=200,
                    content={
                        "status": "ready",
                        "loaded_variants": list(live.predictors.keys()),
                        "threshold": float(live.calibrator.threshold),
                    },
                )
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "reason": live.not_ready_reason or "Service not ready.",
                },
            )

    @app.get("/eval")
    async def eval_summary() -> JSONResponse:
        with lock:
            live = state_holder[0]
            if not live.ready:
                return JSONResponse(
                    status_code=503,
                    content={"detail": "Service is not ready."},
                )
            return JSONResponse(
                status_code=200,
                content={
                    "eval_sha256": live.eval_sha256,
                    "eval_summary": live.eval_summary,
                },
            )

    @app.post("/inspect")
    async def inspect(
        file: Annotated[UploadFile, File(...)],
        variant: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        with lock:
            live = state_holder[0]
            if not live.ready or live.calibrator is None:
                raise HTTPException(status_code=503, detail="Service is not ready.")
            target_variant = (
                live.default_variant if variant is None or variant == "" else variant.strip()
            )
            predictor = live.predictors.get(target_variant)
            calibrator = live.calibrator

        if predictor is None:
            raise HTTPException(status_code=422, detail="Unknown or unloaded model variant.")

        chunks: list[bytes] = []
        total_bytes = 0
        try:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > cfg.max_upload_bytes:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"Uploaded file exceeds maximum size of {cfg.max_upload_bytes} bytes."
                        ),
                    )
                chunks.append(chunk)
        finally:
            await file.close()
        raw_bytes = b"".join(chunks)

        def _run_inference() -> dict[str, Any]:
            rgb = _decode_and_validate_image(raw_bytes, cfg.max_image_pixels)
            start = time.perf_counter()
            prediction = predictor.predict(rgb)
            elapsed_ms = max(float(prediction.latency_ms), (time.perf_counter() - start) * 1000.0)

            raw_score = float(prediction.image_score)
            confidence = float(calibrator.predict_proba([raw_score])[0])
            threshold = float(calibrator.threshold)
            is_defect = bool(confidence >= threshold)

            defect_boxes = _extract_defect_boxes(prediction.anomaly_map)
            heatmap_b64 = _render_heatmap_png_b64(prediction.anomaly_map)
            quality_warning = _compute_quality_warning(rgb)

            return {
                "is_defect": is_defect,
                "anomaly_score": raw_score,
                "threshold": threshold,
                "confidence_calibrated": confidence,
                "variant": target_variant,
                "latency_ms": elapsed_ms,
                "defect_boxes": defect_boxes,
                "heatmap_png_b64": heatmap_b64,
                "quality_warning": quality_warning,
            }

        payload = await run_in_threadpool(_run_inference)
        outcome = "defect" if payload["is_defect"] else "normal"
        if target_variant in live.predictors and outcome in _ALLOWED_OUTCOMES:
            with lock:
                inspections_total.labels(variant=target_variant, outcome=outcome).inc()
                counts = variant_counts.setdefault(target_variant, [0, 0])
                counts[0] += 1
                if outcome == "defect":
                    counts[1] += 1
                defect_rate_gauge.labels(variant=target_variant).set(counts[1] / counts[0])
                inspection_latency_hist.labels(variant=target_variant).observe(
                    float(payload["latency_ms"]) / 1000.0
                )
        return payload

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/reload")
    async def reload_artifacts(
        authorization: Annotated[str | None, Header()] = None,
        x_reload_token: Annotated[str | None, Header(alias="X-Reload-Token")] = None,
    ) -> JSONResponse:
        expected_token = os.environ.get("DEFECTOPS_RELOAD_TOKEN")
        if expected_token is None or not expected_token.strip():
            return JSONResponse(
                status_code=503,
                content={"detail": "Reload endpoint is disabled; DEFECTOPS_RELOAD_TOKEN is unset."},
            )

        provided_token = _extract_reload_token(authorization, x_reload_token)
        if provided_token is None or not hmac.compare_digest(
            provided_token.encode("utf-8"), expected_token.encode("utf-8")
        ):
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing reload token."},
            )

        with lock:
            try:
                new_state = _load_serve_state(cfg)
            except Exception:
                return JSONResponse(
                    status_code=422,
                    content={
                        "detail": "Artifact reload rejected; manifest or ONNX verification failed."
                    },
                )
            state_holder[0] = new_state
            _sync_metrics(new_state)
            return JSONResponse(
                status_code=200,
                content={
                    "status": "reloaded",
                    "default_variant": new_state.default_variant,
                    "loaded_variants": list(new_state.predictors.keys()),
                    "artifact_hashes": dict(new_state.artifact_hashes),
                },
            )

    return app


def run_server(
    config: ServeConfig | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    auto_prepare: bool = False,
) -> None:
    """Optionally bootstrap default serving artifacts and start Uvicorn."""
    cfg = config if config is not None else ServeConfig()
    manifest_path = cfg.artifacts_dir / "serve_manifest.json"
    if auto_prepare and not manifest_path.is_file():
        prepare_default_serve_artifacts(cfg.artifacts_dir)
    uvicorn.run(create_app(cfg), host=host, port=port)


__all__ = [
    "STATIC_INDEX_PATH",
    "ServeConfig",
    "ServeManifest",
    "ServeVariantSpec",
    "create_app",
    "prepare_default_serve_artifacts",
    "run_server",
]
