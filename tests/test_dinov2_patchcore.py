"""Tests for frozen DINOv2 PatchCore coreset memory-bank detector."""

from __future__ import annotations

import math
import random
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from defectops.data.fixtures import generate_sample_arrays
from defectops.models import (
    DefectPredictor,
    DINOv2PatchCore,
    DINOv2PatchCoreConfig,
    PredictionOutput,
)
from defectops.models.dinov2_head import OfflineTinyViTBackbone


def test_models_package_import_stays_torch_free() -> None:
    """Importing defectops.models must not import torch or torchvision eagerly."""
    code = (
        "import sys; "
        "import defectops.models; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'torchvision' not in sys.modules, 'torchvision was imported eagerly'; "
        "assert 'DINOv2PatchCore' in defectops.models.__all__; "
        "assert 'DINOv2PatchCoreConfig' in defectops.models.__all__; "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_dinov2_patchcore_config_validation_and_defaults() -> None:
    """DINOv2PatchCoreConfig validates defaults, bounds, divisibility by 14, and bools."""
    cfg = DINOv2PatchCoreConfig()
    assert cfg.backbone_mode == "dinov2_vits14"
    assert cfg.image_size == 224
    assert cfg.coreset_ratio == pytest.approx(0.10)
    assert cfg.n_neighbors == 3
    assert cfg.top_k_ratio == pytest.approx(0.01)
    assert cfg.device == "cpu"
    assert cfg.seed == 42
    assert cfg.max_patches_per_image == 256

    with pytest.raises(ValidationError):
        cfg.seed = 99

    with pytest.raises(ValidationError):
        DINOv2PatchCoreConfig.model_validate({"unknown_field": 1})

    for bad_kwargs in (
        {"backbone_mode": "invalid"},
        {"image_size": 14},
        {"image_size": 50},
        {"image_size": 64},
        {"image_size": True},
        {"image_size": np.bool_(True)},
        {"coreset_ratio": 0.0},
        {"coreset_ratio": 1.1},
        {"coreset_ratio": math.nan},
        {"coreset_ratio": True},
        {"n_neighbors": 0},
        {"n_neighbors": False},
        {"top_k_ratio": 0.0},
        {"top_k_ratio": 1.5},
        {"top_k_ratio": True},
        {"device": "   "},
        {"seed": -1},
        {"seed": True},
        {"max_patches_per_image": 0},
        {"max_patches_per_image": True},
    ):
        with pytest.raises(ValidationError):
            DINOv2PatchCoreConfig(**bad_kwargs)


def test_dinov2_patchcore_fit_predict_and_error_handling() -> None:
    """DINOv2PatchCore conforms to DefectPredictor and validates fit state and inputs."""
    cfg = DINOv2PatchCoreConfig(backbone_mode="offline_tiny_vit", image_size=56, seed=42)
    model = DINOv2PatchCore(cfg)
    assert isinstance(model, DefectPredictor)
    assert model.model_name == "dinov2_patchcore"
    assert model.variant == "fp32"
    assert model.is_fitted is False
    assert all(not p.requires_grad for p in model._backbone.parameters())
    assert model._backbone.training is False

    valid_img, _, _ = generate_sample_arrays("pcb_micro", "train", 0, 0, seed=42, image_size=64)

    with pytest.raises(RuntimeError, match="fit"):
        model.predict(valid_img)

    with pytest.raises(RuntimeError, match="fit"):
        model.predict_batch([valid_img])

    with pytest.raises(ValueError, match="empty"):
        model.fit([])

    invalid_images: list[object] = [
        [[[0, 0, 0]]],
        np.zeros((56, 56), dtype=np.uint8),
        np.zeros((56, 56, 4), dtype=np.uint8),
        np.zeros((56, 56, 3), dtype=np.float32),
        np.zeros((0, 56, 3), dtype=np.uint8),
    ]
    for bad_img in invalid_images:
        with pytest.raises(ValueError):
            model.fit([bad_img])  # type: ignore[list-item]

    train_ro = valid_img.copy()
    train_ro.setflags(write=False)
    fitted = model.fit([train_ro])
    assert fitted is model
    assert model.is_fitted is True

    for bad_img in invalid_images:
        with pytest.raises(ValueError):
            model.predict(bad_img)

    for h, w in ((56, 56), (70, 98)):
        probe = np.random.default_rng(100 + h).integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        probe_copy = probe.copy()
        probe.setflags(write=False)

        out = model.predict(probe)
        assert isinstance(out, PredictionOutput)
        assert np.array_equal(probe, probe_copy)
        assert out.anomaly_map.shape == (h, w)
        assert out.anomaly_map.dtype == np.float32
        assert np.all(np.isfinite(out.anomaly_map))
        assert float(out.anomaly_map.min()) >= 0.0
        assert math.isfinite(out.image_score) and out.image_score >= 0.0
        assert out.model_name == "dinov2_patchcore"
        assert out.variant == "fp32"
        assert out.latency_ms >= 0.0
        assert out.metadata["backbone_mode"] == "offline_tiny_vit"
        assert out.metadata["image_size"] == 56


def test_determinism_and_global_rng_isolation() -> None:
    """Two runs with the same seed match bit-for-bit without mutating global RNG."""
    train_imgs = [
        generate_sample_arrays("metal_nut", "train", idx, 0, seed=42, image_size=84)[0]
        for idx in range(3)
    ]
    probe_img, _, _ = generate_sample_arrays("metal_nut", "test", 2, 1, seed=42, image_size=84)

    torch.manual_seed(1337)
    np.random.seed(1337)
    random.seed(1337)

    torch_before = torch.get_rng_state()
    np_before = np.random.get_state()
    py_before = random.getstate()

    cfg = DINOv2PatchCoreConfig(backbone_mode="offline_tiny_vit", image_size=56, seed=77)
    model_a = DINOv2PatchCore(cfg).fit(train_imgs)
    out_a = model_a.predict(probe_img)

    torch_after = torch.get_rng_state()
    np_after = np.random.get_state()
    py_after = random.getstate()

    assert torch.equal(torch_before, torch_after)
    assert isinstance(np_before, tuple) and isinstance(np_after, tuple)
    assert np_before[0] == np_after[0]
    assert np.array_equal(np_before[1], np_after[1])
    assert np_before[2:] == np_after[2:]
    assert py_before == py_after

    model_b = DINOv2PatchCore(cfg).fit(train_imgs)
    out_b = model_b.predict(probe_img)

    assert out_a.image_score == out_b.image_score
    assert np.array_equal(out_a.anomaly_map, out_b.anomaly_map)
    assert out_a.metadata == out_b.metadata


def test_max_patches_per_image_k_clamping_and_batch() -> None:
    """max_patches_per_image caps extracted patches and n_neighbors clamps to coreset_size."""
    train_img, _, _ = generate_sample_arrays("pcb_micro", "train", 0, 0, seed=42, image_size=56)
    test_norm, _, _ = generate_sample_arrays("pcb_micro", "test", 0, 0, seed=42, image_size=56)
    test_def, _, _ = generate_sample_arrays("pcb_micro", "test", 2, 1, seed=42, image_size=56)

    # image_size=56 -> 4x4=16 patches; capping at 8 with coreset_ratio=0.25 -> 2 coreset vectors.
    cfg = DINOv2PatchCoreConfig(
        backbone_mode="offline_tiny_vit",
        image_size=56,
        coreset_ratio=0.25,
        n_neighbors=5,
        max_patches_per_image=8,
        seed=42,
    )
    model = DINOv2PatchCore(cfg).fit([train_img])
    assert model.predict_batch([]) == []

    single_norm = model.predict(test_norm)
    single_def = model.predict(test_def)
    batch_out = model.predict_batch([test_norm, test_def])

    assert len(batch_out) == 2
    assert batch_out[0].image_score == pytest.approx(single_norm.image_score)
    assert batch_out[1].image_score == pytest.approx(single_def.image_score)
    assert np.allclose(batch_out[0].anomaly_map, single_norm.anomaly_map)
    assert np.allclose(batch_out[1].anomaly_map, single_def.anomaly_map)
    assert batch_out[0].metadata["coreset_size"] == 2
    assert batch_out[0].metadata["n_neighbors"] == 2


def test_dinov2_hub_loader_mock_and_device_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dinov2_vits14 loads via torch.hub.load, freezes weights, and handles devices."""
    hub_calls: list[tuple[str, str]] = []

    def _fake_hub_load(repo_or_dir: str, model: str, **kwargs: Any) -> nn.Module:
        hub_calls.append((repo_or_dir, model))
        return OfflineTinyViTBackbone(embed_dim=384)

    monkeypatch.setattr(torch.hub, "load", _fake_hub_load)
    cfg = DINOv2PatchCoreConfig(backbone_mode="dinov2_vits14", image_size=56, device="auto")
    model = DINOv2PatchCore(cfg)
    assert hub_calls == [("facebookresearch/dinov2", "dinov2_vits14")]
    assert all(not p.requires_grad for p in model._backbone.parameters())

    train_img, _, _ = generate_sample_arrays("tile_surface", "train", 0, 0, seed=42, image_size=56)
    model.fit([train_img])
    out = model.predict(train_img)
    assert out.anomaly_map.shape == (56, 56)
    assert out.metadata["backbone_mode"] == "dinov2_vits14"

    with pytest.raises(ValueError, match="Unsupported device"):
        DINOv2PatchCore(
            DINOv2PatchCoreConfig(backbone_mode="offline_tiny_vit", image_size=56, device="bogus")
        )

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            DINOv2PatchCore(
                DINOv2PatchCoreConfig(
                    backbone_mode="offline_tiny_vit", image_size=56, device="cuda"
                )
            )


def test_synthetic_defect_separability_offline_tiny_vit() -> None:
    """Defective spatial perturbation scores strictly higher than normal images."""
    rng = np.random.default_rng(42)
    base_pattern = np.full((56, 56, 3), 120, dtype=np.uint8)
    base_pattern[14:42, 14:42] = [140, 145, 150]

    train_normals: list[np.ndarray] = []
    for _ in range(4):
        noise = rng.integers(-3, 4, size=(56, 56, 3), dtype=np.int16)
        img = np.clip(base_pattern.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        train_normals.append(img)

    model = DINOv2PatchCore(
        DINOv2PatchCoreConfig(
            backbone_mode="offline_tiny_vit",
            image_size=56,
            coreset_ratio=1.0,
            n_neighbors=1,
            top_k_ratio=0.05,
            seed=42,
        )
    ).fit(train_normals)

    normal_probe = np.clip(
        base_pattern.astype(np.int16) + rng.integers(-2, 3, size=(56, 56, 3), dtype=np.int16),
        0,
        255,
    ).astype(np.uint8)
    defect_probe = normal_probe.copy()
    defect_probe[14:28, 14:28] = [255, 10, 10]

    normal_out = model.predict(normal_probe)
    defect_out = model.predict(defect_probe)

    assert defect_out.image_score > normal_out.image_score
    assert float(defect_out.anomaly_map[14:28, 14:28].mean()) > float(
        normal_out.anomaly_map[14:28, 14:28].mean()
    )
