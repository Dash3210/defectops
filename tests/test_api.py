"""Tests for PyTorch-free FastAPI inference server and artifact preparation."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from defectops import __version__
from defectops.data.fixtures import CATEGORIES, generate_sample_arrays
from defectops.serve import (
    ServeConfig,
    ServeManifest,
    ServeVariantSpec,
    create_app,
    prepare_default_serve_artifacts,
)


def _encode_image(rgb: np.ndarray, fmt: str) -> bytes:
    buf = BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(scope="module")
def prepared_artifacts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Prepare deterministic ONNX + calibrator + eval artifacts once per test module."""
    out_dir = tmp_path_factory.mktemp("serve_artifacts")
    manifest_path = prepare_default_serve_artifacts(
        out_dir,
        image_size=64,
        seed=42,
        warmup_runs=1,
        timed_runs=5,
    )
    assert manifest_path == out_dir / "serve_manifest.json"
    assert manifest_path.is_file()
    return out_dir


@pytest.fixture()
def sample_rgb() -> np.ndarray:
    """Return a deterministic defective PCB image for API inference tests."""
    rgb, _, _ = generate_sample_arrays(
        category="pcb_micro",
        split="test",
        index=2,
        label=1,
        seed=42,
        image_size=64,
    )
    return rgb


def test_serve_module_and_create_app_are_pytorch_free(prepared_artifacts_dir: Path) -> None:
    """Importing defectops.serve and calling create_app must NOT load torch."""
    artifacts_str = str(prepared_artifacts_dir)
    script = (
        "import sys; "
        "from pathlib import Path; "
        "import defectops.serve as serve; "
        "assert 'torch' not in sys.modules, 'torch imported at module import'; "
        f"app = serve.create_app(serve.ServeConfig(artifacts_dir=Path({artifacts_str!r}))); "
        "assert app is not None; "
        "assert 'torch' not in sys.modules, 'torch imported during create_app'; "
        "print('SERVE_TORCH_FREE_OK')"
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
    assert "SERVE_TORCH_FREE_OK" in proc.stdout


def test_prepare_default_serve_artifacts_manifest_schema(prepared_artifacts_dir: Path) -> None:
    """Manifest contains fp32, fp16, int8 variants, calibrator, and canonical eval hash."""
    manifest_path = prepared_artifacts_dir / "serve_manifest.json"
    manifest = ServeManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    assert manifest.schema_version == "1.0"
    assert manifest.default_variant == "student_int8"
    assert set(manifest.variants.keys()) == {"student_fp32", "student_fp16", "student_int8"}
    for spec in manifest.variants.values():
        assert (prepared_artifacts_dir / spec.onnx_filename).is_file()
        assert len(spec.sha256) == 64
        assert spec.image_size == 64

    recomputed = hashlib.sha256(
        json.dumps(manifest.eval_summary, sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert manifest.eval_sha256 == recomputed


def test_health_and_ready_on_valid_artifacts(prepared_artifacts_dir: Path) -> None:
    """GET /health and GET /ready return 200 with loaded variants, hashes, and threshold."""
    app = create_app(ServeConfig(artifacts_dir=prepared_artifacts_dir))
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["version"] == __version__
    assert health["device"] == "cpu"
    assert health["ready"] is True
    assert health["default_variant"] == "student_int8"
    assert set(health["loaded_variants"]) == {"student_fp32", "student_fp16", "student_int8"}
    assert set(health["artifact_hashes"].keys()) == {
        "student_fp32",
        "student_fp16",
        "student_int8",
    }
    for digest in health["artifact_hashes"].values():
        assert len(digest) == 64
        assert all(ch in "0123456789abcdef" for ch in digest)

    ready_resp = client.get("/ready")
    assert ready_resp.status_code == 200
    ready = ready_resp.json()
    assert ready["status"] == "ready"
    assert set(ready["loaded_variants"]) == {"student_fp32", "student_fp16", "student_int8"}
    assert isinstance(ready["threshold"], float)


def test_ready_returns_503_when_artifacts_missing_or_corrupt(
    prepared_artifacts_dir: Path,
    tmp_path: Path,
) -> None:
    """Missing artifacts dir, corrupt manifest, or corrupt ONNX makes /ready return 503."""
    missing_dir = tmp_path / "missing_artifacts"
    app_missing = create_app(ServeConfig(artifacts_dir=missing_dir))
    client_missing = TestClient(app_missing)
    assert client_missing.get("/ready").status_code == 503
    assert client_missing.get("/health").json()["status"] == "degraded"
    assert client_missing.get("/health").json()["ready"] is False

    corrupt_manifest_dir = tmp_path / "corrupt_manifest"
    shutil.copytree(prepared_artifacts_dir, corrupt_manifest_dir)
    (corrupt_manifest_dir / "serve_manifest.json").write_text("{bad json", encoding="utf-8")
    client_bad_manifest = TestClient(create_app(ServeConfig(artifacts_dir=corrupt_manifest_dir)))
    assert client_bad_manifest.get("/ready").status_code == 503

    corrupt_onnx_dir = tmp_path / "corrupt_onnx"
    shutil.copytree(prepared_artifacts_dir, corrupt_onnx_dir)
    (corrupt_onnx_dir / "student_int8.onnx").write_bytes(b"corrupted-onnx-bytes")
    client_bad_onnx = TestClient(create_app(ServeConfig(artifacts_dir=corrupt_onnx_dir)))
    assert client_bad_onnx.get("/ready").status_code == 503


@pytest.mark.parametrize(
    ("fmt", "mime"),
    [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")],
)
def test_inspect_valid_formats_and_determinism(
    prepared_artifacts_dir: Path,
    sample_rgb: np.ndarray,
    fmt: str,
    mime: str,
) -> None:
    """POST /inspect accepts PNG, JPEG, WEBP and returns deterministic schema + PNG heatmap."""
    client = TestClient(create_app(ServeConfig(artifacts_dir=prepared_artifacts_dir)))
    payload_bytes = _encode_image(sample_rgb, fmt)

    resp1 = client.post(
        "/inspect",
        files={"file": (f"sample.{fmt.lower()}", payload_bytes, mime)},
    )
    assert resp1.status_code == 200
    body1 = resp1.json()

    required_keys = {
        "is_defect",
        "anomaly_score",
        "threshold",
        "confidence_calibrated",
        "variant",
        "latency_ms",
        "defect_boxes",
        "heatmap_png_b64",
        "quality_warning",
    }
    assert required_keys.issubset(body1.keys())
    assert isinstance(body1["is_defect"], bool)
    assert isinstance(body1["anomaly_score"], float)
    assert isinstance(body1["threshold"], float)
    assert 0.0 <= body1["confidence_calibrated"] <= 1.0
    assert body1["variant"] == "student_int8"
    assert body1["latency_ms"] >= 0.0
    assert isinstance(body1["defect_boxes"], list)
    for box in body1["defect_boxes"]:
        assert {"x", "y", "w", "h", "peak_score"}.issubset(box.keys())

    heatmap_bytes = base64.b64decode(body1["heatmap_png_b64"])
    assert heatmap_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(BytesIO(heatmap_bytes)) as hm:
        assert hm.size == (sample_rgb.shape[1], sample_rgb.shape[0])

    # Determinism check on identical payload
    resp2 = client.post(
        "/inspect",
        files={"file": (f"sample.{fmt.lower()}", payload_bytes, mime)},
    )
    assert resp2.status_code == 200
    body2 = resp2.json()
    for key in (
        "is_defect",
        "anomaly_score",
        "threshold",
        "confidence_calibrated",
        "variant",
        "defect_boxes",
        "heatmap_png_b64",
        "quality_warning",
    ):
        assert body1[key] == body2[key]


def test_inspect_variant_selection(prepared_artifacts_dir: Path, sample_rgb: np.ndarray) -> None:
    """POST /inspect supports selecting fp32, fp16, or int8 variant."""
    client = TestClient(create_app(ServeConfig(artifacts_dir=prepared_artifacts_dir)))
    png_bytes = _encode_image(sample_rgb, "PNG")

    for variant in ("student_fp32", "student_fp16", "student_int8"):
        resp = client.post(
            "/inspect",
            files={"file": ("part.png", png_bytes, "image/png")},
            data={"variant": variant},
        )
        assert resp.status_code == 200
        assert resp.json()["variant"] == variant


def test_inspect_rejects_invalid_inputs_with_422(
    prepared_artifacts_dir: Path,
    sample_rgb: np.ndarray,
) -> None:
    """Invalid payloads, size/pixel limits, empty files, and bad variants return 422."""
    client = TestClient(create_app(ServeConfig(artifacts_dir=prepared_artifacts_dir)))
    valid_png = _encode_image(sample_rgb, "PNG")

    # Corrupt bytes with valid PNG header
    r_corrupt = client.post(
        "/inspect",
        files={"file": ("corrupt.png", b"\x89PNG\r\n\x1a\ncorrupt-payload", "image/png")},
    )
    assert r_corrupt.status_code == 422
    assert "Traceback" not in r_corrupt.text

    # Plain text disguised as .png (bad magic bytes)
    r_text = client.post(
        "/inspect",
        files={"file": ("fake.png", b"hello this is plain text", "image/png")},
    )
    assert r_text.status_code == 422

    # Empty file
    r_empty = client.post(
        "/inspect",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert r_empty.status_code == 422

    # Unknown variant
    r_var = client.post(
        "/inspect",
        files={"file": ("valid.png", valid_png, "image/png")},
        data={"variant": "unknown_variant"},
    )
    assert r_var.status_code == 422

    # Payload exceeding max_upload_bytes (small config override for speed)
    small_byte_client = TestClient(
        create_app(ServeConfig(artifacts_dir=prepared_artifacts_dir, max_upload_bytes=1024))
    )
    oversized_payload = b"\x89PNG\r\n\x1a\n" + (b"\x00" * 2048)
    r_big = small_byte_client.post(
        "/inspect",
        files={"file": ("big.png", oversized_payload, "image/png")},
    )
    assert r_big.status_code == 422

    # Decompression-bomb pixel limit (small config override for speed)
    small_pixel_client = TestClient(
        create_app(ServeConfig(artifacts_dir=prepared_artifacts_dir, max_image_pixels=100))
    )
    bomb_img = np.zeros((20, 20, 3), dtype=np.uint8)  # 400 pixels > 100
    r_bomb = small_pixel_client.post(
        "/inspect",
        files={"file": ("bomb.png", _encode_image(bomb_img, "PNG"), "image/png")},
    )
    assert r_bomb.status_code == 422


def test_metrics_prometheus_and_no_filename_leak(
    prepared_artifacts_dir: Path,
    sample_rgb: np.ndarray,
) -> None:
    """GET /metrics exposes Prometheus metrics with bounded labels and zero filename leaks."""
    client = TestClient(create_app(ServeConfig(artifacts_dir=prepared_artifacts_dir)))
    png_bytes = _encode_image(sample_rgb, "PNG")

    inspect_resp = client.post(
        "/inspect",
        files={"file": ("evil_secret_filename.png", png_bytes, "image/png")},
    )
    assert inspect_resp.status_code == 200

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    text = metrics_resp.text
    assert "defectops_inspections_total" in text
    assert "defectops_defect_rate" in text
    assert "defectops_inspection_latency_seconds" in text
    assert "defectops_eval_metric" in text
    assert "evil_secret_filename.png" not in text


def test_eval_endpoint_canonical_sha256(prepared_artifacts_dir: Path) -> None:
    """GET /eval returns eval_summary whose canonical SHA-256 matches eval_sha256."""
    client = TestClient(create_app(ServeConfig(artifacts_dir=prepared_artifacts_dir)))
    resp = client.get("/eval")
    assert resp.status_code == 200
    data = resp.json()
    recomputed = hashlib.sha256(
        json.dumps(data["eval_summary"], sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert data["eval_sha256"] == recomputed
    assert "rows" in data["eval_summary"]


def test_reload_auth_and_atomic_preservation(
    prepared_artifacts_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /reload enforces 503 unset / 401 bad token / 200 valid / 422 corrupt preserves live."""
    work_dir = tmp_path / "reload_work"
    shutil.copytree(prepared_artifacts_dir, work_dir)
    client = TestClient(create_app(ServeConfig(artifacts_dir=work_dir)))

    # 1. Token unset or blank -> 503
    monkeypatch.delenv("DEFECTOPS_RELOAD_TOKEN", raising=False)
    assert client.post("/reload").status_code == 503
    monkeypatch.setenv("DEFECTOPS_RELOAD_TOKEN", "   ")
    assert client.post("/reload").status_code == 503

    # 2. Token set -> missing/wrong tokens return 401
    monkeypatch.setenv("DEFECTOPS_RELOAD_TOKEN", "top-secret-reload-token")
    assert client.post("/reload").status_code == 401
    assert (
        client.post("/reload", headers={"Authorization": "Bearer wrong-token"}).status_code
        == 401
    )
    assert (
        client.post("/reload", headers={"X-Reload-Token": "wrong-token"}).status_code
        == 401
    )

    # 3. Valid Bearer and X-Reload-Token -> 200 with artifact_hashes
    r_bearer = client.post(
        "/reload",
        headers={"Authorization": "Bearer top-secret-reload-token"},
    )
    assert r_bearer.status_code == 200
    assert set(r_bearer.json()["artifact_hashes"].keys()) == {
        "student_fp32",
        "student_fp16",
        "student_int8",
    }

    r_header = client.post(
        "/reload",
        headers={"X-Reload-Token": "top-secret-reload-token"},
    )
    assert r_header.status_code == 200
    assert r_header.json()["artifact_hashes"] == r_bearer.json()["artifact_hashes"]

    # 4. Corrupt ONNX on disk -> 422, while GET /ready stays 200 on preserved live state!
    (work_dir / "student_int8.onnx").write_bytes(b"corrupted-on-disk")
    r_corrupt = client.post(
        "/reload",
        headers={"Authorization": "Bearer top-secret-reload-token"},
    )
    assert r_corrupt.status_code == 422
    assert client.get("/ready").status_code == 200


def test_root_html_and_samples_endpoint(prepared_artifacts_dir: Path) -> None:
    """GET / returns 200 HTML and GET /samples returns 6 deterministic fixture samples."""
    client = TestClient(create_app(ServeConfig(artifacts_dir=prepared_artifacts_dir)))

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers["content-type"]

    samples_resp = client.get("/samples")
    assert samples_resp.status_code == 200
    samples = samples_resp.json()["samples"]
    assert len(samples) == 6
    categories = {s["category"] for s in samples}
    assert categories == set(CATEGORIES)
    for sample in samples:
        assert {"sample_id", "category", "label", "defect_type", "image_png_b64"}.issubset(
            sample.keys()
        )
        raw_png = base64.b64decode(sample["image_png_b64"])
        assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")


def test_serve_models_validation_and_degraded_endpoints(
    prepared_artifacts_dir: Path,
    sample_rgb: np.ndarray,
    tmp_path: Path,
) -> None:
    """Config/manifest schemas reject path traversal, bad digests, bools; degraded -> 503."""
    with pytest.raises(ValidationError):
        ServeVariantSpec(
            onnx_filename="../evil.onnx",
            sha256="a" * 64,
            image_size=64,
        )
    with pytest.raises(ValidationError):
        ServeVariantSpec(
            onnx_filename="model.onnx",
            sha256="not-a-sha256",
            image_size=64,
        )
    with pytest.raises(ValidationError):
        ServeConfig.model_validate({"max_upload_bytes": True})

    missing_client = TestClient(create_app(ServeConfig(artifacts_dir=tmp_path / "none")))
    assert missing_client.get("/eval").status_code == 503
    assert (
        missing_client.post(
            "/inspect",
            files={"file": ("part.png", _encode_image(sample_rgb, "PNG"), "image/png")},
        ).status_code
        == 503
    )

    # Dark image triggers quality_warning while still returning 200
    ready_client = TestClient(create_app(ServeConfig(artifacts_dir=prepared_artifacts_dir)))
    dark_img = np.zeros((64, 64, 3), dtype=np.uint8)
    dark_resp = ready_client.post(
        "/inspect",
        files={"file": ("dark.png", _encode_image(dark_img, "PNG"), "image/png")},
    )
    assert dark_resp.status_code == 200
    assert dark_resp.json()["quality_warning"] is not None
