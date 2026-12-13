"""Tests for deterministic industrial OOD corruptions and visual grid rendering."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from defectops.data.fixtures import array_sha256, generate_sample_arrays
from defectops.data.ood import (
    CORRUPTIONS,
    SEVERITIES,
    CorruptionName,
    OODResult,
    OODTransformMetadata,
    SeverityTier,
    apply_ood_corruption,
    generate_ood_suite,
    render_ood_grid,
)


@pytest.fixture
def sample_pcb() -> tuple[np.ndarray, np.ndarray]:
    """Return a deterministic defective PCB fixture image and binary mask."""
    rgb, mask, _ = generate_sample_arrays(
        category="pcb_micro",
        split="test",
        index=2,
        label=1,
        seed=42,
        image_size=128,
    )
    return rgb, mask


@pytest.fixture
def textured_rgb_and_mask() -> tuple[np.ndarray, np.ndarray]:
    """Return a rich high-frequency RGB pattern with a localized defect mask."""
    rng = np.random.Generator(np.random.PCG64(12345))
    yy, xx = np.meshgrid(np.arange(128), np.arange(128), indexing="ij")
    checker = ((xx // 2 + yy // 2) % 2) * 120 + 60
    noise = rng.integers(-25, 26, size=(128, 128, 3), dtype=np.int32)
    rgb = np.clip(checker[:, :, None] + noise, 20, 235).astype(np.uint8)

    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[32:48, 72:88] = 255
    rgb[mask == 255] = np.array([250, 250, 250], dtype=np.uint8)
    return rgb, mask


def test_constants_and_metadata_schema() -> None:
    assert CORRUPTIONS == (
        "gaussian_blur",
        "low_light",
        "rotation",
        "jpeg_compression",
        "downscale_small_defect",
        "compound",
    )
    assert SEVERITIES == ("S1", "S2")


@pytest.mark.parametrize("corruption", CORRUPTIONS)
@pytest.mark.parametrize("severity", SEVERITIES)
def test_determinism_immutability_and_no_global_rng_mutation(
    sample_pcb: tuple[np.ndarray, np.ndarray],
    corruption: CorruptionName,
    severity: SeverityTier,
) -> None:
    rgb, mask = sample_pcb
    rgb_before = rgb.copy()
    mask_before = mask.copy()

    random.seed(999)
    np.random.seed(999)
    py_state_before = random.getstate()
    np_state_before = np.random.get_state()

    res_a = apply_ood_corruption(
        rgb, mask, corruption, severity, seed=42, sample_id="pcb_micro_test_02"
    )
    py_state_after = random.getstate()
    np_state_after = np.random.get_state()

    res_b = apply_ood_corruption(
        rgb, mask, corruption, severity, seed=42, sample_id="pcb_micro_test_02"
    )

    assert isinstance(res_a, OODResult)
    assert isinstance(res_a.metadata, OODTransformMetadata)
    assert res_a.image.shape == rgb.shape
    assert res_a.image.dtype == np.uint8
    assert res_a.mask.shape == mask.shape
    assert res_a.mask.dtype == np.uint8
    assert set(np.unique(res_a.mask).tolist()).issubset({0, 255})

    # Identical outputs across repeated calls
    assert res_a.metadata.output_image_sha256 == res_b.metadata.output_image_sha256
    assert res_a.metadata.output_mask_sha256 == res_b.metadata.output_mask_sha256
    assert res_a.metadata.output_image_sha256 == array_sha256(res_a.image)
    assert res_a.metadata.output_mask_sha256 == array_sha256(res_a.mask)
    assert np.array_equal(res_a.image, res_b.image)
    assert np.array_equal(res_a.mask, res_b.mask)

    # Metadata consistency
    assert res_a.metadata.corruption == corruption
    assert res_a.metadata.severity == severity
    assert res_a.metadata.seed == 42
    assert res_a.metadata.sample_id == "pcb_micro_test_02"
    assert res_a.metadata.input_defect_pixels == int(np.count_nonzero(mask))
    assert res_a.metadata.output_defect_pixels == int(np.count_nonzero(res_a.mask))

    # Caller inputs were never mutated and output buffers are distinct copies
    assert np.array_equal(rgb, rgb_before)
    assert np.array_equal(mask, mask_before)
    assert res_a.image is not rgb
    assert res_a.mask is not mask

    # Global RNG state untouched
    assert py_state_after == py_state_before
    assert isinstance(np_state_before, tuple)
    assert isinstance(np_state_after, tuple)
    assert np_state_after[0] == np_state_before[0]
    assert np.array_equal(np_state_after[1], np_state_before[1])
    assert np_state_after[2:] == np_state_before[2:]


def test_mask_none_defaults_to_all_zero_mask(sample_pcb: tuple[np.ndarray, np.ndarray]) -> None:
    rgb, _ = sample_pcb
    res = apply_ood_corruption(rgb, None, "rotation", "S1", seed=7, sample_id="normal_01")
    assert res.mask.shape == rgb.shape[:2]
    assert res.mask.dtype == np.uint8
    assert int(np.count_nonzero(res.mask)) == 0
    assert res.metadata.input_defect_pixels == 0
    assert res.metadata.output_defect_pixels == 0


def test_low_light_severity_monotonicity(
    textured_rgb_and_mask: tuple[np.ndarray, np.ndarray],
) -> None:
    rgb, mask = textured_rgb_and_mask
    res_s1 = apply_ood_corruption(rgb, mask, "low_light", "S1", seed=42, sample_id="s1")
    res_s2 = apply_ood_corruption(rgb, mask, "low_light", "S2", seed=42, sample_id="s1")

    clean_mean = float(rgb.mean())
    s1_mean = float(res_s1.image.mean())
    s2_mean = float(res_s2.image.mean())

    assert s2_mean < s1_mean < clean_mean
    assert np.array_equal(res_s1.mask, mask)
    assert np.array_equal(res_s2.mask, mask)


def test_gaussian_blur_severity_reduces_variance(
    textured_rgb_and_mask: tuple[np.ndarray, np.ndarray],
) -> None:
    rgb, mask = textured_rgb_and_mask
    res_s1 = apply_ood_corruption(rgb, mask, "gaussian_blur", "S1", seed=42, sample_id="s1")
    res_s2 = apply_ood_corruption(rgb, mask, "gaussian_blur", "S2", seed=42, sample_id="s1")

    clean_var = float(rgb.astype(np.float64).var())
    s1_var = float(res_s1.image.astype(np.float64).var())
    s2_var = float(res_s2.image.astype(np.float64).var())

    assert s2_var < s1_var < clean_var
    assert np.array_equal(res_s1.mask, mask)
    assert np.array_equal(res_s2.mask, mask)


def test_jpeg_compression_severity_mse_monotonicity(
    textured_rgb_and_mask: tuple[np.ndarray, np.ndarray],
) -> None:
    rgb, mask = textured_rgb_and_mask
    res_s1 = apply_ood_corruption(rgb, mask, "jpeg_compression", "S1", seed=42, sample_id="s1")
    res_s2 = apply_ood_corruption(rgb, mask, "jpeg_compression", "S2", seed=42, sample_id="s1")

    mse_s1 = float(np.mean((rgb.astype(np.float64) - res_s1.image.astype(np.float64)) ** 2))
    mse_s2 = float(np.mean((rgb.astype(np.float64) - res_s2.image.astype(np.float64)) ** 2))

    assert mse_s1 > 0.0
    assert mse_s2 >= mse_s1
    assert np.array_equal(res_s1.mask, mask)
    assert np.array_equal(res_s2.mask, mask)


def test_downscale_small_defect_preserves_shape_and_reduces_high_freq(
    textured_rgb_and_mask: tuple[np.ndarray, np.ndarray],
) -> None:
    rgb, mask = textured_rgb_and_mask
    res_s1 = apply_ood_corruption(
        rgb, mask, "downscale_small_defect", "S1", seed=42, sample_id="s1"
    )
    res_s2 = apply_ood_corruption(
        rgb, mask, "downscale_small_defect", "S2", seed=42, sample_id="s1"
    )

    assert res_s1.image.shape == rgb.shape
    assert res_s2.image.shape == rgb.shape

    def high_freq_energy(img: np.ndarray) -> float:
        gray = img.astype(np.float64).mean(axis=2)
        dx = np.diff(gray, axis=1)
        dy = np.diff(gray, axis=0)
        return float(np.mean(dx * dx) + np.mean(dy * dy))

    assert high_freq_energy(res_s2.image) < high_freq_energy(res_s1.image) < high_freq_energy(rgb)
    assert np.array_equal(res_s1.mask, mask)
    assert np.array_equal(res_s2.mask, mask)


def test_rotation_aligns_rgb_and_mask_centroids() -> None:
    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    # Place an off-center defect square so rotation moves its centroid clearly
    rgb[20:36, 88:104, :] = 255
    mask[20:36, 88:104] = 255

    orig_y, orig_x = np.argwhere(mask == 255).mean(axis=0)

    res = apply_ood_corruption(rgb, mask, "rotation", "S2", seed=42, sample_id="align_check")
    angle = float(res.metadata.params["angle_deg"])
    assert 9.0 <= abs(angle) <= 15.0
    assert set(np.unique(res.mask).tolist()).issubset({0, 255})
    assert res.metadata.output_defect_pixels > 0

    mask_centroid = np.argwhere(res.mask == 255).mean(axis=0)
    rgb_centroid = np.argwhere(res.image[:, :, 0] > 128).mean(axis=0)

    mask_shift = mask_centroid - np.array([orig_y, orig_x])
    rgb_shift = rgb_centroid - np.array([orig_y, orig_x])

    # Both centroids shifted significantly and stayed tightly aligned
    assert float(np.linalg.norm(mask_shift)) > 3.0
    assert float(np.linalg.norm(rgb_shift)) > 3.0
    assert float(np.linalg.norm(mask_centroid - rgb_centroid)) < 1.0

    # Displacement direction matches (cosine similarity > 0.99)
    cos_sim = float(
        np.dot(mask_shift, rgb_shift)
        / (np.linalg.norm(mask_shift) * np.linalg.norm(rgb_shift))
    )
    assert cos_sim > 0.99


def test_rotation_mask_survival_corner_fallback() -> None:
    """An extreme corner defect clipped by both +angle and -angle falls back to 0.0 deg."""
    rgb = np.full((128, 128, 3), 40, dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    rgb[0:2, 0:2, :] = 255
    mask[0:2, 0:2] = 255

    res = apply_ood_corruption(rgb, mask, "rotation", "S2", seed=42, sample_id="corner_defect")
    assert res.metadata.input_defect_pixels == 4
    assert res.metadata.output_defect_pixels == 4
    assert float(res.metadata.params["angle_deg"]) == 0.0
    assert np.array_equal(res.mask, mask)


def test_rotation_mask_survival_negated_angle_retry() -> None:
    """An edge defect clipped by one rotation direction survives via negated angle retry."""
    rgb = np.full((128, 128, 3), 30, dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    # Near top edge, right of center: positive (CCW) pushes out of top border, negative pulls in
    rgb[0:2, 95:97, :] = 255
    mask[0:2, 95:97] = 255

    # Find a seed that initially draws a positive S2 angle
    retried_found = False
    for seed in range(50):
        res = apply_ood_corruption(rgb, mask, "rotation", "S2", seed=seed, sample_id="edge_retry")
        assert res.metadata.output_defect_pixels > 0
        req = float(res.metadata.params["requested_angle_deg"])
        actual = float(res.metadata.params["angle_deg"])
        if req > 0.0:
            assert actual == -req
            retried_found = True
            break
    assert retried_found


def test_compound_s1_and_s2_produce_valid_aligned_outputs(
    sample_pcb: tuple[np.ndarray, np.ndarray],
) -> None:
    rgb, mask = sample_pcb
    res_s1 = apply_ood_corruption(rgb, mask, "compound", "S1", seed=42, sample_id="comp_test")
    res_s2 = apply_ood_corruption(rgb, mask, "compound", "S2", seed=42, sample_id="comp_test")

    # S1 does not rotate -> mask unchanged
    assert np.array_equal(res_s1.mask, mask)
    assert res_s1.image.mean() < rgb.mean()

    # S2 rotates + low_light + blur + jpeg -> mask valid binary & defect survives
    assert set(np.unique(res_s2.mask).tolist()).issubset({0, 255})
    assert res_s2.metadata.output_defect_pixels > 0
    assert "angle_deg" in res_s2.metadata.params
    assert res_s2.image.mean() < res_s1.image.mean()


def test_generate_ood_suite_returns_all_pairs(sample_pcb: tuple[np.ndarray, np.ndarray]) -> None:
    rgb, mask = sample_pcb
    suite = generate_ood_suite(rgb, mask, seed=42, sample_id="pcb_micro_test_02")

    assert len(suite) == len(SEVERITIES) * len(CORRUPTIONS)
    for sev in SEVERITIES:
        for corr in CORRUPTIONS:
            key = (sev, corr)
            assert key in suite
            result = suite[key]
            assert isinstance(result, OODResult)
            assert result.metadata.severity == sev
            assert result.metadata.corruption == corr


def test_render_ood_grid_writes_valid_rgb_png(tmp_path: Path) -> None:
    out_path = tmp_path / "visuals" / "ood_grid.png"
    written = render_ood_grid(out_path, seed=42, image_size=64)

    assert written == out_path
    assert out_path.is_file()
    assert out_path.stat().st_size > 0

    with Image.open(out_path) as img:
        assert img.format == "PNG"
        assert img.mode == "RGB"
        width, height = img.size
        # 7 image columns (clean + 6 corruptions) * 64px + labels/padding
        assert width >= 7 * 64
        # 3 categories * 2 severities * 64px + header/padding
        assert height >= 6 * 64


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"corruption": "salt_and_pepper"}, "corruption"),
        ({"severity": "S3"}, "severity"),
        ({"seed": True}, "seed"),
        ({"sample_id": ""}, "sample_id"),
    ],
)
def test_invalid_arguments_raise_value_error(
    sample_pcb: tuple[np.ndarray, np.ndarray],
    kwargs: dict[str, Any],
    match: str,
) -> None:
    rgb, mask = sample_pcb
    params: dict[str, Any] = {
        "rgb": rgb,
        "mask": mask,
        "corruption": "gaussian_blur",
        "severity": "S1",
        "seed": 42,
        "sample_id": "sample",
    }
    params.update(kwargs)
    with pytest.raises(ValueError, match=match):
        apply_ood_corruption(**params)


def test_invalid_image_and_mask_arrays_raise_value_error() -> None:
    valid_rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    valid_mask = np.zeros((32, 32), dtype=np.uint8)

    # Wrong ndim / channels / dtype for rgb
    with pytest.raises(ValueError, match="rgb"):
        apply_ood_corruption(np.zeros((32, 32), dtype=np.uint8), valid_mask, "low_light", "S1")
    with pytest.raises(ValueError, match="rgb"):
        apply_ood_corruption(np.zeros((32, 32, 4), dtype=np.uint8), valid_mask, "low_light", "S1")
    with pytest.raises(ValueError, match="rgb"):
        apply_ood_corruption(
            np.zeros((32, 32, 3), dtype=np.float32), valid_mask, "low_light", "S1"
        )

    # Wrong shape / dtype / non-binary values for mask
    with pytest.raises(ValueError, match="mask"):
        apply_ood_corruption(valid_rgb, np.zeros((32, 32, 1), dtype=np.uint8), "low_light", "S1")
    with pytest.raises(ValueError, match="mask"):
        apply_ood_corruption(valid_rgb, np.zeros((16, 16), dtype=np.uint8), "low_light", "S1")
    with pytest.raises(ValueError, match="mask"):
        apply_ood_corruption(valid_rgb, np.zeros((32, 32), dtype=np.int32), "low_light", "S1")

    non_binary = np.zeros((32, 32), dtype=np.uint8)
    non_binary[5, 5] = 128
    with pytest.raises(ValueError, match="mask"):
        apply_ood_corruption(valid_rgb, non_binary, "low_light", "S1")

    # Non-ndarray inputs
    bad_rgb: Any = [[[0, 0, 0]]]
    bad_mask: Any = [[0]]
    with pytest.raises(ValueError, match="rgb"):
        apply_ood_corruption(bad_rgb, valid_mask, "low_light", "S1")
    with pytest.raises(ValueError, match="mask"):
        apply_ood_corruption(valid_rgb, bad_mask, "low_light", "S1")


def test_render_ood_grid_rejects_empty_categories(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="categories"):
        render_ood_grid(tmp_path / "empty.png", categories=())


def test_compound_s2_preserves_corner_defect_mask() -> None:
    rgb = np.full((128, 128, 3), 100, dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    rgb[0:2, 0:2, :] = 255
    mask[0:2, 0:2] = 255

    res = apply_ood_corruption(rgb, mask, "compound", "S2", seed=42, sample_id="comp_corner")
    assert res.metadata.output_defect_pixels == 4
    assert float(res.metadata.params["angle_deg"]) == 0.0
    assert np.array_equal(res.mask, mask)
