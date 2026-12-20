"""Tests for ONNX export, PyTorch-free serving, FP16/INT8 PTQ, and collapse guards."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import numpy_helper
from pydantic import ValidationError

from defectops.data.fetch import file_sha256
from defectops.eval.calibrate import CalibrationLeakageError
from defectops.export import (
    OnnxDefectPredictor,
    OnnxExportResult,
    OnnxParityError,
    QuantizationAuditResult,
    QuantizationCalSample,
    QuantizationCollapseError,
    QuantizedArtifactResult,
    convert_onnx_to_fp16,
    export_model_to_onnx,
    preprocess_rgb_for_onnx,
    quantize_onnx_int8_static,
    verify_int8_no_collapse,
    verify_onnx_parity,
)
from defectops.models.base import DefectPredictor, PredictionOutput


class _TinyDefectStudent(nn.Module):
    """Deterministic two-head CNN student for ONNX export and quantization tests."""

    def __init__(self, *, seed: int = 123) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.img_head = nn.Linear(64, 1)
        self.mask_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.enc(x)
        pooled = feat.mean(dim=(2, 3))
        image_logits = self.img_head(pooled)
        mask_logits = F.interpolate(
            self.mask_head(feat),
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return image_logits, mask_logits


class _BrightSpotStudent(nn.Module):
    """Two-head CNN sensitive to high-intensity defects for PTQ collapse verification."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(16, 8, kernel_size=3, stride=2, padding=1)
        self.img_head = nn.Linear(8, 1)
        self.mask_head = nn.Conv2d(8, 1, kernel_size=1)
        self._init_discriminative_weights()

    def _init_discriminative_weights(self) -> None:
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, (nn.Conv2d, nn.Linear)):
                    module.weight.zero_()
                    if module.bias is not None:
                        module.bias.zero_()
            # Positive response on bright anomaly patches in channel 0
            assert self.conv1.bias is not None
            assert self.img_head.bias is not None
            assert self.mask_head.bias is not None
            self.conv1.weight[0, 0, 1, 1] = 2.0
            self.conv1.bias[0] = -0.5
            self.conv2.weight[0, 0, 1, 1] = 1.5
            self.conv3.weight[0, 0, 1, 1] = 1.5
            self.img_head.weight[0, 0] = 6.0
            self.img_head.bias[0] = -2.0
            self.mask_head.weight[0, 0, 0, 0] = 3.0
            self.mask_head.bias[0] = -1.5

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = F.relu(self.conv1(x))
        feat = F.relu(self.conv2(feat))
        feat = F.relu(self.conv3(feat))
        # Combine max and mean so localized micro-defects also elevate image_logits
        max_pool = F.adaptive_max_pool2d(feat, 1).flatten(1)
        mean_pool = feat.mean(dim=(2, 3))
        image_logits = self.img_head(0.8 * max_pool + 0.2 * mean_pool)
        mask_logits = F.interpolate(
            self.mask_head(feat),
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return image_logits, mask_logits


class _FakePredictor:
    """Minimal DefectPredictor stub for testing collapse thresholds cleanly."""

    def __init__(self, scores: list[float], *, variant: str = "fake") -> None:
        self._scores = scores
        self._variant = variant
        self._idx = 0

    @property
    def model_name(self) -> str:
        return "fake_student"

    @property
    def variant(self) -> str:
        return self._variant

    def predict(self, rgb: np.ndarray) -> PredictionOutput:
        score = self._scores[self._idx % len(self._scores)]
        self._idx += 1
        amap = np.full(rgb.shape[:2], min(1.0, max(0.0, score)), dtype=np.float32)
        return PredictionOutput(
            image_score=score,
            anomaly_map=amap,
            model_name=self.model_name,
            variant=self.variant,
            latency_ms=0.1,
        )

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[PredictionOutput]:
        return [self.predict(img) for img in images]


def _make_synthetic_dataset(
    seed: int = 7,
    *,
    num_normal: int = 12,
    num_macro: int = 6,
    num_micro: int = 6,
    size: int = 112,
) -> list[tuple[np.ndarray, int, bool]]:
    """Create deterministic (rgb_uint8, label, is_micro_defect) samples."""
    rng = np.random.default_rng(seed)
    samples: list[tuple[np.ndarray, int, bool]] = []
    for _ in range(num_normal):
        img = rng.integers(30, 70, size=(size, size, 3), dtype=np.uint8)
        samples.append((img, 0, False))
    for i in range(num_macro):
        img = rng.integers(30, 70, size=(size, size, 3), dtype=np.uint8)
        y0 = 16 + (i * 7) % 40
        x0 = 16 + (i * 11) % 40
        img[y0 : y0 + 24, x0 : x0 + 24, :] = 245
        samples.append((img, 1, False))
    for i in range(num_micro):
        img = rng.integers(30, 70, size=(size, size, 3), dtype=np.uint8)
        y0 = 20 + (i * 13) % 60
        x0 = 20 + (i * 17) % 60
        img[y0 : y0 + 6, x0 : x0 + 6, :] = 250
        samples.append((img, 1, True))
    return samples


def test_preprocess_rgb_for_onnx_validation_and_immutability() -> None:
    """preprocess_rgb_for_onnx validates uint8 RGB, preserves input, and normalizes."""
    rng = np.random.default_rng(11)
    rgb = rng.integers(0, 256, size=(80, 140, 3), dtype=np.uint8)
    rgb_copy = rgb.copy()

    out = preprocess_rgb_for_onnx(rgb, image_size=112)
    assert np.array_equal(rgb, rgb_copy)
    assert out.shape == (1, 3, 112, 112)
    assert out.dtype == np.float32
    assert out.flags["C_CONTIGUOUS"]
    assert np.isfinite(out).all()

    # Exact ImageNet normalization check when size matches
    square = np.full((112, 112, 3), 255, dtype=np.uint8)
    norm_sq = preprocess_rgb_for_onnx(square, image_size=112)
    expected_r = (1.0 - 0.485) / 0.229
    expected_g = (1.0 - 0.456) / 0.224
    expected_b = (1.0 - 0.406) / 0.225
    assert np.allclose(norm_sq[0, 0], expected_r, atol=1e-5)
    assert np.allclose(norm_sq[0, 1], expected_g, atol=1e-5)
    assert np.allclose(norm_sq[0, 2], expected_b, atol=1e-5)

    with pytest.raises(ValueError):
        preprocess_rgb_for_onnx(rgb.astype(np.float32), image_size=112)
    with pytest.raises(ValueError):
        preprocess_rgb_for_onnx(rgb[:, :, :1], image_size=112)
    with pytest.raises(ValueError):
        preprocess_rgb_for_onnx(rgb, image_size=0)
    with pytest.raises(ValueError):
        preprocess_rgb_for_onnx(rgb, image_size=True)


def test_export_model_to_onnx_and_parity_positive_and_negative(tmp_path: Path) -> None:
    """ONNX opset 17 export passes strict parity and fails loudly when corrupted."""
    model = _TinyDefectStudent(seed=42).eval()
    onnx_path = tmp_path / "student_fp32.onnx"

    result = export_model_to_onnx(
        model,
        onnx_path,
        image_size=112,
        opset_version=17,
        verify_parity=True,
        atol=1e-4,
        rtol=1e-3,
        seed=42,
    )
    assert isinstance(result, OnnxExportResult)
    assert onnx_path.is_file()
    assert result.onnx_path == str(onnx_path)
    assert result.onnx_sha256 == file_sha256(onnx_path)
    assert result.model_size_mb > 0.0
    assert result.opset_version == 17
    assert result.image_size == 112
    assert result.parity_passed is True
    assert result.max_abs_diff_score < 1e-4
    assert result.max_abs_diff_map < 1e-4

    # Explicit verify_onnx_parity also passes
    diff_score, diff_map = verify_onnx_parity(model, onnx_path, image_size=112, atol=1e-4)
    assert diff_score < 1e-4
    assert diff_map < 1e-4

    # Negative test: perturb output bias in ONNX model and confirm OnnxParityError
    corrupted_path = tmp_path / "student_corrupted.onnx"
    proto = onnx.load(str(onnx_path))
    perturbed = False
    for init in proto.graph.initializer:
        if init.name == "img_head.bias":
            arr = numpy_helper.to_array(init).copy()
            arr = arr + np.array([2.5], dtype=np.float32)
            init.CopyFrom(numpy_helper.from_array(arr, name=init.name))
            perturbed = True
            break
    assert perturbed
    onnx.save(proto, str(corrupted_path))

    with pytest.raises(OnnxParityError):
        verify_onnx_parity(model, corrupted_path, image_size=112, atol=1e-4)


def test_onnx_defect_predictor_protocol_sha256_and_torch_free(tmp_path: Path) -> None:
    """OnnxDefectPredictor satisfies DefectPredictor, verifies SHA-256, and never imports torch."""
    model = _TinyDefectStudent(seed=9).eval()
    onnx_path = tmp_path / "student.onnx"
    export_res = export_model_to_onnx(model, onnx_path, image_size=112)

    # Mismatched expected_sha256 must fail BEFORE session load
    with pytest.raises(ValueError, match="SHA-256"):
        OnnxDefectPredictor(onnx_path, expected_sha256="0" * 64)

    predictor = OnnxDefectPredictor(
        onnx_path,
        image_size=112,
        model_name="student_distilled",
        variant="fp32",
        expected_sha256=export_res.onnx_sha256,
    )
    assert isinstance(predictor, DefectPredictor)
    assert predictor.model_name == "student_distilled"
    assert predictor.variant == "fp32"

    rng = np.random.default_rng(5)
    rgb_a = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)
    rgb_b = rng.integers(0, 256, size=(112, 112, 3), dtype=np.uint8)
    pred = predictor.predict(rgb_a)
    assert isinstance(pred, PredictionOutput)
    assert 0.0 <= pred.image_score <= 1.0
    assert pred.anomaly_map.shape == (96, 128)
    assert pred.anomaly_map.dtype == np.float32
    assert pred.metadata["onnx_sha256"] == export_res.onnx_sha256
    assert pred.metadata["image_size"] == 112

    # Numerical match vs PyTorch reference (exact on native 112x112, tight on Pillow resize)
    inp_b = torch.from_numpy(preprocess_rgb_for_onnx(rgb_b, 112))
    with torch.no_grad():
        t_img_b, t_mask_b = model(inp_b)
    pred_b = predictor.predict(rgb_b)
    assert abs(pred_b.image_score - float(torch.sigmoid(t_img_b).item())) < 1e-5
    ref_map_b = torch.sigmoid(t_mask_b).squeeze().numpy()
    assert np.max(np.abs(pred_b.anomaly_map - ref_map_b)) < 1e-5

    inp = torch.from_numpy(preprocess_rgb_for_onnx(rgb_a, 112))
    with torch.no_grad():
        t_img, t_mask = model(inp)
    ref_score = float(torch.sigmoid(t_img).item())
    assert abs(pred.image_score - ref_score) < 1e-4
    ref_map = (
        F.interpolate(torch.sigmoid(t_mask), size=(96, 128), mode="bilinear", align_corners=False)
        .squeeze()
        .numpy()
    )
    assert np.max(np.abs(pred.anomaly_map - ref_map)) < 5e-4

    assert predictor.predict_batch([]) == []
    batch = predictor.predict_batch([rgb_a, rgb_b])
    assert len(batch) == 2
    assert batch[0].anomaly_map.shape == (96, 128)
    assert batch[1].anomaly_map.shape == (112, 112)

    # Fresh subprocess: import defectops.export & run OnnxDefectPredictor with zero torch
    script = (
        "import sys, numpy as np; "
        "from pathlib import Path; "
        "import defectops.export as exp; "
        "from defectops.models.base import DefectPredictor; "
        "assert 'torch' not in sys.modules, f'torch loaded on import: {list(sys.modules)}'; "
        f"p = exp.OnnxDefectPredictor(Path({str(onnx_path)!r}), image_size=112); "
        "assert isinstance(p, DefectPredictor); "
        "out = p.predict(np.zeros((64, 64, 3), dtype=np.uint8)); "
        "assert out.anomaly_map.shape == (64, 64); "
        "assert 'torch' not in sys.modules, 'torch imported during OnnxDefectPredictor inference'; "
        "print('TORCH_FREE_OK')"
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
    assert "TORCH_FREE_OK" in proc.stdout


def test_convert_onnx_to_fp16_cpu_execution_and_size_reduction(tmp_path: Path) -> None:
    """FP16 conversion shrinks artifact size, preserves I/O float32, and runs on CPU ORT."""
    model = _TinyDefectStudent(seed=3).eval()
    fp32_path = tmp_path / "model_fp32.onnx"
    fp16_path = tmp_path / "model_fp16.onnx"
    export_model_to_onnx(model, fp32_path, image_size=112)

    res = convert_onnx_to_fp16(fp32_path, fp16_path)
    assert isinstance(res, QuantizedArtifactResult)
    assert res.variant == "fp16"
    assert fp16_path.is_file()
    assert res.output_sha256 == file_sha256(fp16_path)
    assert res.output_size_mb < res.source_size_mb
    assert res.size_ratio < 0.65

    # Graph I/O stays FLOAT (keep_io_types=True) and weights are FLOAT16
    fp16_proto = onnx.load(str(fp16_path))
    onnx.checker.check_model(fp16_proto)
    assert fp16_proto.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert fp16_proto.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert any(
        init.data_type == onnx.TensorProto.FLOAT16 for init in fp16_proto.graph.initializer
    )

    # Runs cleanly on CPUExecutionProvider and tracks FP32 closely
    fp32_pred = OnnxDefectPredictor(fp32_path, image_size=112, variant="fp32")
    fp16_pred = OnnxDefectPredictor(fp16_path, image_size=112, variant="fp16")
    rgb = np.random.default_rng(19).integers(0, 256, size=(112, 112, 3), dtype=np.uint8)
    out32 = fp32_pred.predict(rgb)
    out16 = fp16_pred.predict(rgb)
    assert abs(out32.image_score - out16.image_score) < 1e-3
    assert np.max(np.abs(out32.anomaly_map - out16.anomaly_map)) < 1e-3


def test_quantize_onnx_int8_static_split_guard_and_ptq(tmp_path: Path) -> None:
    """Static INT8 PTQ blocks non-'cal' splits with CalibrationLeakageError and runs valid PTQ."""
    model = _TinyDefectStudent(seed=17).eval()
    fp32_path = tmp_path / "model_fp32.onnx"
    int8_path = tmp_path / "model_int8.onnx"
    export_model_to_onnx(model, fp32_path, image_size=112)

    rng = np.random.default_rng(21)
    cal_img = rng.integers(0, 256, size=(112, 112, 3), dtype=np.uint8)

    with pytest.raises(ValidationError):
        QuantizationCalSample(sample_id="bad", split="cal", image=cal_img.astype(np.float32))
    with pytest.raises(ValidationError):
        QuantizationCalSample(sample_id="   ", split="cal", image=cal_img)

    # Empty cal_samples raises CalibrationLeakageError
    with pytest.raises(CalibrationLeakageError):
        quantize_onnx_int8_static(fp32_path, int8_path, [], image_size=112)

    # Any split != "cal" raises CalibrationLeakageError
    for forbidden_split in ("test", "train", "val"):
        bad_samples = [
            QuantizationCalSample(sample_id="c0", split="cal", image=cal_img),
            QuantizationCalSample(sample_id="leak", split=forbidden_split, image=cal_img),
        ]
        with pytest.raises(CalibrationLeakageError):
            quantize_onnx_int8_static(fp32_path, int8_path, bad_samples, image_size=112)
        assert not int8_path.exists()

    cal_samples = [
        QuantizationCalSample(
            sample_id=f"cal_{i}",
            split="cal",
            image=rng.integers(0, 256, size=(112, 112, 3), dtype=np.uint8),
        )
        for i in range(6)
    ]
    res = quantize_onnx_int8_static(fp32_path, int8_path, cal_samples, image_size=112)
    assert isinstance(res, QuantizedArtifactResult)
    assert res.variant == "int8_ptq"
    assert res.num_cal_samples == 6
    assert res.output_sha256 == file_sha256(int8_path)
    assert res.output_size_mb < res.source_size_mb

    int8_pred = OnnxDefectPredictor(int8_path, image_size=112, variant="int8_ptq")
    out = int8_pred.predict(cal_img)
    assert 0.0 <= out.image_score <= 1.0
    assert out.anomaly_map.shape == (112, 112)


def test_verify_int8_no_collapse_passes_and_fails_loudly(tmp_path: Path) -> None:
    """verify_int8_no_collapse passes on healthy INT8 and raises on collapsed INT8."""
    model = _BrightSpotStudent().eval()
    fp32_path = tmp_path / "bright_fp32.onnx"
    int8_path = tmp_path / "bright_int8.onnx"
    export_model_to_onnx(model, fp32_path, image_size=112)

    cal_raw = _make_synthetic_dataset(seed=99, num_normal=6, num_macro=3, num_micro=3)
    eval_samples = _make_synthetic_dataset(seed=33, num_normal=20, num_macro=6, num_micro=6)
    cal_samples = [
        QuantizationCalSample(sample_id=f"cal_{idx}", split="cal", image=img)
        for idx, (img, _lbl, _micro) in enumerate(cal_raw)
    ]
    quantize_onnx_int8_static(fp32_path, int8_path, cal_samples, image_size=112)

    fp32_pred = OnnxDefectPredictor(fp32_path, image_size=112, variant="fp32")
    int8_pred = OnnxDefectPredictor(int8_path, image_size=112, variant="int8_ptq")

    audit = verify_int8_no_collapse(fp32_pred, int8_pred, eval_samples)
    assert isinstance(audit, QuantizationAuditResult)
    assert audit.passed is True
    assert audit.fp32_auroc >= 0.95
    assert audit.int8_auroc >= 0.95
    assert audit.auroc_retention >= 0.97
    assert audit.micro_recall_drop <= 0.03
    assert audit.reasons == ()

    # Sabotage INT8 ONNX model so weights collapse to constant output
    sabotaged_path = tmp_path / "bright_int8_collapsed.onnx"
    proto = onnx.load(str(int8_path))
    zeroed = 0
    for init in proto.graph.initializer:
        if "img_head" in init.name and init.data_type in (
            onnx.TensorProto.INT8,
            onnx.TensorProto.FLOAT,
        ):
            arr = numpy_helper.to_array(init)
            init.CopyFrom(numpy_helper.from_array(np.zeros_like(arr), name=init.name))
            zeroed += 1
    assert zeroed > 0
    onnx.save(proto, str(sabotaged_path))

    collapsed_pred = OnnxDefectPredictor(sabotaged_path, image_size=112, variant="int8_collapsed")
    # Mutation precondition: collapsed predictions actually degrade AUROC
    collapsed_scores = [collapsed_pred.predict(img).image_score for img, _, _ in eval_samples]
    assert max(collapsed_scores) - min(collapsed_scores) < 1e-5

    with pytest.raises(QuantizationCollapseError):
        verify_int8_no_collapse(fp32_pred, collapsed_pred, eval_samples, raise_on_collapse=True)

    failed_audit = verify_int8_no_collapse(
        fp32_pred, collapsed_pred, eval_samples, raise_on_collapse=False
    )
    assert failed_audit.passed is False
    assert failed_audit.needs_qat is True
    assert failed_audit.auroc_retention < 0.97
    assert len(failed_audit.reasons) >= 1


def test_verify_int8_no_collapse_needs_qat_boundary() -> None:
    """Retention in [0.97, 0.98) passes min_auroc_retention=0.97 but flags needs_qat=True."""
    # Construct 40 samples (30 normal, 10 micro defects)
    rng = np.random.default_rng(1)
    samples = [
        (rng.integers(0, 50, size=(32, 32, 3), dtype=np.uint8), 1 if i >= 30 else 0, i >= 30)
        for i in range(40)
    ]
    # FP32 AUROC = 1.0 (normals 0.1, defects 0.9)
    fp32_scores = [0.1] * 30 + [0.9] * 10
    # INT8 AUROC = 0.9733 (one defect ranked below 8 normals -> 8/(30*10) = 0.0267 drop)
    int8_scores = [0.1] * 22 + [0.5] * 8 + [0.4] + [0.9] * 9
    fp32_fake = _FakePredictor(fp32_scores, variant="fp32")
    int8_fake = _FakePredictor(int8_scores, variant="int8")

    audit = verify_int8_no_collapse(
        fp32_fake,
        int8_fake,
        samples,
        min_auroc_retention=0.97,
        max_micro_recall_drop=0.20,
        raise_on_collapse=True,
    )
    assert 0.97 <= audit.auroc_retention < 0.98
    assert audit.passed is True
    assert audit.needs_qat is True


def test_export_package_lazy_imports_without_onnx_or_torch() -> None:
    """Serving imports succeed with onnx, torch, and torchvision blocked."""
    script = (
        "import sys; "
        "sys.modules['onnx'] = None; "
        "sys.modules['torch'] = None; "
        "sys.modules['torchvision'] = None; "
        "import defectops.export; "
        "from defectops.export.onnx_export import OnnxDefectPredictor; "
        "from defectops.serve import create_app; "
        "assert 'defectops.export.quantize' not in sys.modules; "
        "assert 'onnx' not in sys.modules or sys.modules['onnx'] is None; "
        "assert 'torch' not in sys.modules or sys.modules['torch'] is None; "
        "assert callable(OnnxDefectPredictor) and callable(create_app); "
        "print('SERVE_LAZY_IMPORT_OK')"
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
    assert "SERVE_LAZY_IMPORT_OK" in proc.stdout


def test_export_package_lazy_getattr_resolves_all_exports() -> None:
    """Every public name in defectops.export.__all__ resolves cleanly via __getattr__."""
    import defectops.export as export_pkg

    for name in export_pkg.__all__:
        resolved = getattr(export_pkg, name)
        assert resolved is not None

    missing_name = "nonexistent_export_symbol"
    with pytest.raises(AttributeError):
        getattr(export_pkg, missing_name)
