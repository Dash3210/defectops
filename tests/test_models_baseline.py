"""Tests for model base contracts and ResNet-18 PatchCore baseline."""

from __future__ import annotations

import math
import random
import subprocess
import sys

import numpy as np
import pytest
import torch
from pydantic import ValidationError

import defectops.models as models_pkg
from defectops.data.fixtures import generate_sample_arrays
from defectops.models import (
    DefectPredictor,
    PatchCoreConfig,
    PredictionOutput,
    ResNet18PatchCore,
)
from defectops.models.base import DefectPredictor as BaseDefectPredictor
from defectops.models.base import PredictionOutput as BasePredictionOutput


def test_models_package_and_base_import_stay_torch_free() -> None:
    """Importing defectops.models and defectops.models.base must not import torch."""
    code = (
        "import sys; "
        "import defectops.models; "
        "import defectops.models.base; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'torchvision' not in sys.modules, 'torchvision was imported eagerly'; "
        "import numpy as np; "
        "out = defectops.models.PredictionOutput("
        "image_score=0.5, "
        "anomaly_map=np.zeros((4, 4), dtype=np.float32), "
        "model_name='dummy', "
        "variant='fp32', "
        "latency_ms=1.0"
        "); "
        "assert out.image_score == 0.5; "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"

    with pytest.raises(AttributeError):
        _ = models_pkg.NonExistentModelSymbol


def test_prediction_output_contract_and_validation() -> None:
    """PredictionOutput enforces finiteness, non-negativity, float32 2D map, and immutability."""
    assert PredictionOutput is BasePredictionOutput
    assert DefectPredictor is BaseDefectPredictor

    amap = np.full((8, 8), 0.25, dtype=np.float32)
    out = PredictionOutput(
        image_score=0.5,
        anomaly_map=amap,
        model_name="baseline_resnet18_patchcore",
        variant="fp32",
        latency_ms=1.25,
        metadata={"coreset_size": 10, "k_neighbors": 3, "image_size": 128},
    )
    assert out.image_score == 0.5
    assert out.anomaly_map.shape == (8, 8)
    assert out.anomaly_map.dtype == np.float32
    assert out.metadata["coreset_size"] == 10

    with pytest.raises(AttributeError):
        out.image_score = 1.0  # type: ignore[misc]

    for bad_score in (-0.1, math.nan, math.inf, True):
        with pytest.raises(ValueError):
            PredictionOutput(
                image_score=bad_score,
                anomaly_map=amap,
                model_name="m",
                variant="fp32",
                latency_ms=0.0,
            )

    for bad_map in (
        [[0.0]],
        amap.astype(np.float64),
        np.zeros((1, 8, 8), dtype=np.float32),
        np.array([[0.0, -0.1]], dtype=np.float32),
        np.array([[0.0, math.nan]], dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            PredictionOutput(
                image_score=0.1,
                anomaly_map=bad_map,  # type: ignore[arg-type]
                model_name="m",
                variant="fp32",
                latency_ms=0.0,
            )

    with pytest.raises(ValueError):
        PredictionOutput(
            image_score=0.1,
            anomaly_map=amap,
            model_name="  ",
            variant="fp32",
            latency_ms=0.0,
        )

    with pytest.raises(ValueError):
        PredictionOutput(
            image_score=0.1,
            anomaly_map=amap,
            model_name="m",
            variant="",
            latency_ms=0.0,
        )

    for bad_latency in (-1.0, math.nan, False):
        with pytest.raises(ValueError):
            PredictionOutput(
                image_score=0.1,
                anomaly_map=amap,
                model_name="m",
                variant="fp32",
                latency_ms=bad_latency,
            )


def test_patchcore_config_validation_and_bool_rejection() -> None:
    """PatchCoreConfig validates bounds, divisibility by 8, extra fields, and bools."""
    cfg = PatchCoreConfig()
    assert cfg.image_size == 256
    assert cfg.coreset_ratio == pytest.approx(0.10)
    assert cfg.k_neighbors == 3
    assert cfg.seed == 42
    assert cfg.pretrained is False
    assert cfg.device == "cpu"

    with pytest.raises(ValidationError):
        cfg.seed = 99

    with pytest.raises(ValidationError):
        PatchCoreConfig.model_validate({"unknown_field": 1})

    for bad_kwargs in (
        {"image_size": 24},
        {"image_size": 100},
        {"image_size": True},
        {"coreset_ratio": 0.0},
        {"coreset_ratio": 1.1},
        {"coreset_ratio": True},
        {"k_neighbors": 0},
        {"k_neighbors": True},
        {"seed": -1},
        {"seed": False},
    ):
        with pytest.raises(ValidationError):
            PatchCoreConfig(**bad_kwargs)


def test_resnet18_patchcore_protocol_and_error_handling() -> None:
    """ResNet18PatchCore conforms to DefectPredictor and validates state and inputs."""
    model = ResNet18PatchCore(PatchCoreConfig(image_size=64, seed=42, pretrained=False))
    assert isinstance(model, DefectPredictor)
    assert model.model_name == "baseline_resnet18_patchcore"
    assert model.variant == "fp32"
    assert model.is_fitted is False

    valid_img, _, _ = generate_sample_arrays("pcb_micro", "train", 0, 0, seed=42, image_size=64)

    with pytest.raises(RuntimeError, match="fit"):
        model.predict(valid_img)

    with pytest.raises(RuntimeError, match="fit"):
        model.predict_batch([valid_img])

    with pytest.raises(ValueError):
        model.fit([])

    invalid_images: list[object] = [
        [[[0, 0, 0]]],
        np.zeros((64, 64), dtype=np.uint8),
        np.zeros((64, 64, 4), dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.float32),
        np.zeros((0, 64, 3), dtype=np.uint8),
    ]
    for bad_img in invalid_images:
        with pytest.raises(ValueError):
            model.fit([bad_img])  # type: ignore[list-item]

    fitted = model.fit([valid_img])
    assert fitted is model
    assert model.is_fitted is True

    for bad_img in invalid_images:
        with pytest.raises(ValueError):
            model.predict(bad_img)


def test_device_resolution_auto_and_cuda() -> None:
    """device='auto' succeeds; device='cuda' succeeds if available or raises RuntimeError."""
    auto_model = ResNet18PatchCore(
        PatchCoreConfig(image_size=64, seed=42, pretrained=False, device="auto")
    )
    assert auto_model.model_name == "baseline_resnet18_patchcore"

    if torch.cuda.is_available():
        cuda_model = ResNet18PatchCore(
            PatchCoreConfig(image_size=64, seed=42, pretrained=False, device="cuda")
        )
        assert cuda_model.model_name == "baseline_resnet18_patchcore"
    else:
        with pytest.raises(RuntimeError, match="CUDA"):
            ResNet18PatchCore(
                PatchCoreConfig(image_size=64, seed=42, pretrained=False, device="cuda")
            )


def test_predict_does_not_mutate_input_and_supports_readonly_arrays() -> None:
    """fit and predict never mutate caller arrays and accept read-only inputs."""
    train_img, _, _ = generate_sample_arrays("tile_surface", "train", 0, 0, seed=42, image_size=64)
    test_img, _, _ = generate_sample_arrays("tile_surface", "test", 2, 1, seed=42, image_size=64)
    train_ro = train_img.copy()
    train_ro.setflags(write=False)
    test_ro = test_img.copy()
    test_ro.setflags(write=False)

    model = ResNet18PatchCore(PatchCoreConfig(image_size=64, seed=42, pretrained=False))
    model.fit([train_ro])
    out = model.predict(test_ro)

    assert np.array_equal(train_ro, train_img)
    assert np.array_equal(test_ro, test_img)
    assert out.anomaly_map.shape == (64, 64)
    assert out.anomaly_map.dtype == np.float32


def test_determinism_and_global_rng_isolation() -> None:
    """Two independent runs with identical seed match exactly without mutating global RNG."""
    train_imgs = [
        generate_sample_arrays("metal_nut", "train", idx, 0, seed=42, image_size=128)[0]
        for idx in range(4)
    ]
    probe_img, _, _ = generate_sample_arrays("metal_nut", "test", 2, 1, seed=42, image_size=128)

    torch.manual_seed(1337)
    np.random.seed(1337)
    random.seed(1337)

    torch_state_before = torch.get_rng_state()
    np_state_before = np.random.get_state()
    py_state_before = random.getstate()

    model_a = ResNet18PatchCore(PatchCoreConfig(image_size=128, seed=42, pretrained=False))
    model_a.fit(train_imgs)
    out_a = model_a.predict(probe_img)

    torch_state_after = torch.get_rng_state()
    np_state_after = np.random.get_state()
    py_state_after = random.getstate()

    assert torch.equal(torch_state_before, torch_state_after)
    assert isinstance(np_state_before, tuple)
    assert isinstance(np_state_after, tuple)
    assert np_state_before[0] == np_state_after[0]
    assert np.array_equal(np_state_before[1], np_state_after[1])
    assert np_state_before[2:] == np_state_after[2:]
    assert py_state_before == py_state_after

    model_b = ResNet18PatchCore(PatchCoreConfig(image_size=128, seed=42, pretrained=False))
    model_b.fit(train_imgs)
    out_b = model_b.predict(probe_img)

    assert out_a.image_score == out_b.image_score
    assert np.array_equal(out_a.anomaly_map, out_b.anomaly_map)
    assert out_a.metadata == out_b.metadata

    model_c = ResNet18PatchCore(PatchCoreConfig(image_size=128, seed=99, pretrained=False))
    model_c.fit(train_imgs)
    out_c = model_c.predict(probe_img)
    assert out_a.image_score != out_c.image_score


def test_predict_batch_and_k_clamping() -> None:
    """predict_batch returns per-image outputs matching predict and clamps k to coreset_size."""
    train_img, _, _ = generate_sample_arrays("pcb_micro", "train", 0, 0, seed=42, image_size=64)
    test_norm, _, _ = generate_sample_arrays("pcb_micro", "test", 0, 0, seed=42, image_size=64)
    test_def, _, _ = generate_sample_arrays("pcb_micro", "test", 2, 1, seed=42, image_size=64)

    cfg = PatchCoreConfig(
        image_size=32,
        coreset_ratio=0.05,
        k_neighbors=5,
        seed=42,
        pretrained=False,
    )
    model = ResNet18PatchCore(cfg).fit([train_img])
    assert model.predict_batch([]) == []

    single_norm = model.predict(test_norm)
    single_def = model.predict(test_def)
    batch_out = model.predict_batch([test_norm, test_def])

    assert len(batch_out) == 2
    assert batch_out[0].image_score == pytest.approx(single_norm.image_score)
    assert batch_out[1].image_score == pytest.approx(single_def.image_score)
    assert np.allclose(batch_out[0].anomaly_map, single_norm.anomaly_map)
    assert np.allclose(batch_out[1].anomaly_map, single_def.anomaly_map)
    assert batch_out[0].metadata == {
        "coreset_size": 1,
        "k_neighbors": 1,
        "image_size": 32,
    }


@pytest.mark.parametrize("category", ["metal_nut", "tile_surface"])
def test_synthetic_fixture_separation_256(category: str) -> None:
    """Defective test fixtures score strictly higher than normal test fixtures at image_size=256."""
    train_normals = [
        generate_sample_arrays(category, "train", idx, 0, seed=42, image_size=256)[0]
        for idx in range(4)
    ]
    model = ResNet18PatchCore(PatchCoreConfig(image_size=256, seed=42, pretrained=False))
    model.fit(train_normals)

    normal_scores: list[float] = []
    defect_scores: list[float] = []
    for idx, label in ((0, 0), (1, 0), (2, 1), (3, 1)):
        rgb, _, _ = generate_sample_arrays(category, "test", idx, label, seed=42, image_size=256)
        out = model.predict(rgb)
        assert out.anomaly_map.shape == (256, 256)
        assert out.anomaly_map.dtype == np.float32
        assert np.all(np.isfinite(out.anomaly_map))
        assert float(out.anomaly_map.min()) >= 0.0
        assert math.isfinite(out.image_score) and out.image_score >= 0.0
        assert out.latency_ms >= 0.0
        if label == 0:
            normal_scores.append(out.image_score)
        else:
            defect_scores.append(out.image_score)

    assert min(defect_scores) > max(normal_scores), (
        f"{category} @ 256 failed separation: normal={normal_scores}, defect={defect_scores}"
    )


@pytest.mark.parametrize("image_size", [128, 256])
def test_pcb_micro_output_contract(image_size: int) -> None:
    """pcb_micro predictions satisfy full PredictionOutput contract at 128 and 256."""
    train_normals = [
        generate_sample_arrays("pcb_micro", "train", idx, 0, seed=42, image_size=256)[0]
        for idx in range(4)
    ]
    model = ResNet18PatchCore(PatchCoreConfig(image_size=image_size, seed=42, pretrained=False))
    model.fit(train_normals)

    expected_grid = (image_size // 8) ** 2
    expected_coreset = max(1, int(round(4 * expected_grid * 0.10)))
    for idx, label in ((0, 0), (1, 0), (2, 1), (3, 1)):
        rgb, _, _ = generate_sample_arrays("pcb_micro", "test", idx, label, seed=42, image_size=256)
        out = model.predict(rgb)
        assert out.anomaly_map.shape == (256, 256)
        assert out.anomaly_map.dtype == np.float32
        assert np.all(np.isfinite(out.anomaly_map))
        assert float(out.anomaly_map.min()) >= 0.0
        assert math.isfinite(out.image_score) and out.image_score >= 0.0
        assert out.latency_ms >= 0.0
        assert out.metadata == {
            "coreset_size": expected_coreset,
            "k_neighbors": 3,
            "image_size": image_size,
        }
