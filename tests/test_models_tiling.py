"""Tests for SAHI-style overlapping tiling and raised-cosine feather stitching."""

from __future__ import annotations

import math
import subprocess
import sys
from collections.abc import Sequence

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from defectops.models.base import DefectPredictor, PredictionOutput
from defectops.models.tiling import (
    TileBox,
    TiledDefectPredictor,
    TilingConfig,
    compute_tile_grid,
    make_feather_weight,
    slice_image_tiles,
    stitch_tile_maps,
)


class _ConstantOnesPredictor:
    """Deterministic predictor returning constant 1.0 anomaly maps."""

    @property
    def model_name(self) -> str:
        return "mock_ones"

    @property
    def variant(self) -> str:
        return "fp32"

    def predict(self, rgb: np.ndarray) -> PredictionOutput:
        h, w = rgb.shape[:2]
        return PredictionOutput(
            image_score=1.0,
            anomaly_map=np.ones((h, w), dtype=np.float32),
            model_name=self.model_name,
            variant=self.variant,
            latency_ms=0.1,
        )

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[PredictionOutput]:
        return [self.predict(img) for img in images]


class _PixelIntensityPredictor:
    """Deterministic predictor mapping normalized red-channel intensity to anomaly map."""

    def __init__(self, *, score_scale: float = 1.0) -> None:
        self._score_scale = score_scale
        self.predict_calls = 0
        self.batch_calls = 0

    @property
    def model_name(self) -> str:
        return "mock_intensity"

    @property
    def variant(self) -> str:
        return "onnx_fp32"

    def _infer(self, rgb: np.ndarray) -> PredictionOutput:
        amap = (rgb[:, :, 0].astype(np.float32) / 255.0) * np.float32(self._score_scale)
        return PredictionOutput(
            image_score=float(amap.max()),
            anomaly_map=np.ascontiguousarray(amap, dtype=np.float32),
            model_name=self.model_name,
            variant=self.variant,
            latency_ms=0.1,
        )

    def predict(self, rgb: np.ndarray) -> PredictionOutput:
        self.predict_calls += 1
        return self._infer(rgb)

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[PredictionOutput]:
        self.batch_calls += 1
        return [self._infer(img) for img in images]


class _Downscale64x64Detector:
    """Mock detector that downscales input to 64x64 before thresholding bright spots.

    Simulates global backbone resolution loss where a 3x3 microscopic defect in a 256x256
    frame blurs below detection threshold, while a 128x128 tile preserves it.
    """

    def __init__(self, *, threshold: float = 0.58) -> None:
        self._threshold = threshold

    @property
    def model_name(self) -> str:
        return "mock_downscale_64"

    @property
    def variant(self) -> str:
        return "fp32"

    def predict(self, rgb: np.ndarray) -> PredictionOutput:
        h, w = rgb.shape[:2]
        gray = rgb.mean(axis=2) / 255.0
        pil_gray = Image.fromarray((gray * 255.0).astype(np.uint8), mode="L")
        down_64 = (
            np.asarray(pil_gray.resize((64, 64), resample=Image.Resampling.BOX), dtype=np.float32)
            / 255.0
        )
        excess = np.maximum(0.0, down_64 - self._threshold)
        denom = max(1e-6, 1.0 - self._threshold)
        score_64 = np.clip(excess / denom, 0.0, 1.0).astype(np.float32)

        pil_score = Image.fromarray(score_64, mode="F")
        up_hw = np.asarray(
            pil_score.resize((w, h), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        up_hw = np.ascontiguousarray(np.maximum(up_hw, 0.0), dtype=np.float32)
        return PredictionOutput(
            image_score=float(score_64.max()),
            anomaly_map=up_hw,
            model_name=self.model_name,
            variant=self.variant,
            latency_ms=0.2,
        )

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[PredictionOutput]:
        return [self.predict(img) for img in images]


def test_tiling_module_import_is_torch_free() -> None:
    """Importing defectops.models.tiling must never pull torch or torchvision."""
    code = (
        "import sys; "
        "import defectops.models.tiling as t; "
        "assert 'torch' not in sys.modules, 'torch was imported'; "
        "assert 'torchvision' not in sys.modules, 'torchvision was imported'; "
        "cfg = t.TilingConfig(); "
        "assert cfg.tile_size == 224; "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_tile_box_and_tiling_config_validation() -> None:
    """TileBox and TilingConfig enforce frozen schemas, bounds, and bool rejection."""
    box = TileBox(y0=0, x0=10, y1=64, x1=74)
    assert (box.y0, box.x0, box.y1, box.x1) == (0, 10, 64, 74)

    with pytest.raises(ValidationError):
        box.y0 = 5
    with pytest.raises(ValidationError):
        TileBox(y0=0, x0=0, y1=10, x1=10, extra_field=1)  # type: ignore[call-arg]
    bad_coords_list: list[tuple[int, int, int, int]] = [
        (-1, 0, 10, 10),
        (0, -1, 10, 10),
        (10, 0, 10, 10),
        (0, 10, 10, 10),
        (12, 0, 10, 10),
        (0, 12, 10, 10),
        (True, 0, 10, 10),
    ]
    for y0, x0, y1, x1 in bad_coords_list:
        with pytest.raises(ValidationError):
            TileBox(y0=y0, x0=x0, y1=y1, x1=x1)
    with pytest.raises(ValidationError):
        TileBox(y0=0, x0=0, y1=np.bool_(True), x1=10)  # type: ignore[arg-type]

    cfg = TilingConfig()
    assert cfg.tile_size == 224
    assert cfg.overlap_ratio == 0.25
    assert cfg.include_global is True
    assert cfg.fusion_mode == "max"
    assert cfg.global_weight == 0.35
    assert cfg.model_name == "dinov2_tiled_sahi"

    with pytest.raises(ValidationError):
        cfg.tile_size = 128
    with pytest.raises(ValidationError):
        TilingConfig(unknown_key=1)  # type: ignore[call-arg]

    for bad_kwargs in (
        {"tile_size": 15},
        {"tile_size": True},
        {"tile_size": np.bool_(True)},
        {"overlap_ratio": -0.01},
        {"overlap_ratio": 0.75},
        {"overlap_ratio": math.nan},
        {"overlap_ratio": math.inf},
        {"overlap_ratio": False},
        {"global_weight": -0.1},
        {"global_weight": 1.1},
        {"global_weight": math.nan},
        {"global_weight": True},
        {"fusion_mode": "average"},
        {"model_name": "   "},
    ):
        with pytest.raises(ValidationError):
            TilingConfig(**bad_kwargs)


@pytest.mark.parametrize(
    ("height", "width", "tile_size", "overlap_ratio"),
    [
        (300, 417, 128, 0.25),
        (256, 256, 128, 0.25),
        (256, 256, 128, 0.0),
        (100, 100, 224, 0.25),
        (129, 224, 128, 0.25),
        (200, 311, 96, 0.5),
    ],
)
def test_arbitrary_non_divisible_dimensions_coverage_and_ones_stitching(
    height: int,
    width: int,
    tile_size: int,
    overlap_ratio: float,
) -> None:
    """Every pixel is covered, output shape is (H, W) float32, and ones stitch to 1.0."""
    boxes = compute_tile_grid(height, width, tile_size=tile_size, overlap_ratio=overlap_ratio)
    assert len(boxes) >= 1
    assert len(set(boxes)) == len(boxes)

    covered = np.zeros((height, width), dtype=np.int32)
    for box in boxes:
        assert 0 <= box.y0 < box.y1 <= height
        assert 0 <= box.x0 < box.x1 <= width
        if height > tile_size:
            assert box.y1 - box.y0 == tile_size
        else:
            assert (box.y0, box.y1) == (0, height)
        if width > tile_size:
            assert box.x1 - box.x0 == tile_size
        else:
            assert (box.x0, box.x1) == (0, width)
        covered[box.y0 : box.y1, box.x0 : box.x1] += 1

    assert np.all(covered >= 1)

    # Direct stitch_tile_maps with constant 1.0 tiles
    ones_tiles = [
        (box, np.ones((box.y1 - box.y0, box.x1 - box.x0), dtype=np.float32)) for box in boxes
    ]
    stitched = stitch_tile_maps(ones_tiles, height, width, overlap_ratio=overlap_ratio)
    assert stitched.shape == (height, width)
    assert stitched.dtype == np.float32
    assert np.allclose(stitched, 1.0, atol=1e-6)

    # Full TiledDefectPredictor with constant ones predictor
    predictor = TiledDefectPredictor(
        _ConstantOnesPredictor(),
        TilingConfig(tile_size=tile_size, overlap_ratio=overlap_ratio, include_global=True),
    )
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    out = predictor.predict(rgb)
    assert out.anomaly_map.shape == (height, width)
    assert out.anomaly_map.dtype == np.float32
    assert np.allclose(out.anomaly_map, 1.0, atol=1e-6)
    assert math.isclose(out.image_score, 1.0, abs_tol=1e-6)


def test_compute_tile_grid_row_major_and_clamping() -> None:
    """compute_tile_grid yields deterministic row-major order and flush clamping."""
    boxes = compute_tile_grid(200, 260, tile_size=128, overlap_ratio=0.25)
    # stride = round(128 * 0.75) = 96
    # y spans: (0, 128), (72, 200)
    # x spans: (0, 128), (96, 224), (132, 260)
    expected = (
        TileBox(y0=0, x0=0, y1=128, x1=128),
        TileBox(y0=0, x0=96, y1=128, x1=224),
        TileBox(y0=0, x0=132, y1=128, x1=260),
        TileBox(y0=72, x0=0, y1=200, x1=128),
        TileBox(y0=72, x0=96, y1=200, x1=224),
        TileBox(y0=72, x0=132, y1=200, x1=260),
    )
    assert boxes == expected


def test_slice_image_tiles_copies_and_validates() -> None:
    """slice_image_tiles validates RGB uint8 inputs and returns independent copies."""
    rgb = np.arange(150 * 200 * 3, dtype=np.uint8).reshape(150, 200, 3)
    rgb_snapshot = rgb.copy()
    tiles = slice_image_tiles(rgb, tile_size=128, overlap_ratio=0.25)
    assert len(tiles) == 4
    for box, patch in tiles:
        assert patch.dtype == np.uint8
        assert patch.shape == (box.y1 - box.y0, box.x1 - box.x0, 3)
        assert np.array_equal(patch, rgb[box.y0 : box.y1, box.x0 : box.x1])
        patch[:] = 0
    assert np.array_equal(rgb, rgb_snapshot)

    for bad_img in (
        np.zeros((64, 64), dtype=np.uint8),
        np.zeros((64, 64, 4), dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.float32),
        [[[0, 0, 0]]],
    ):
        with pytest.raises(ValueError):
            slice_image_tiles(bad_img, tile_size=32)  # type: ignore[arg-type]


def test_make_feather_weight_preserves_outer_borders_and_ramps_interior() -> None:
    """Outer borders keep weight 1.0 while interior edges ramp smoothly in [1e-3, 1.0]."""
    w = make_feather_weight(
        64,
        64,
        touch_top=True,
        touch_bottom=False,
        touch_left=True,
        touch_right=False,
        margin_y=16,
        margin_x=16,
    )
    assert w.shape == (64, 64)
    assert w.dtype == np.float32
    assert float(w.min()) >= 1e-3
    assert float(w.max()) <= 1.0

    # Outer borders untouched
    assert np.allclose(w[0, :48], 1.0)
    assert np.allclose(w[:48, 0], 1.0)
    assert np.allclose(w[:48, :48], 1.0)

    # Interior right & bottom edges smoothly decay toward 1e-3
    assert w[0, -1] < w[0, -8] < w[0, 47]
    assert w[-1, 0] < w[-8, 0] < w[47, 0]

    # Single tile touching all 4 outer borders is uniformly 1.0
    w_full = make_feather_weight(
        40,
        50,
        touch_top=True,
        touch_bottom=True,
        touch_left=True,
        touch_right=True,
        margin_y=10,
        margin_x=10,
    )
    assert np.allclose(w_full, 1.0)

    # Overlapping interior margins (2 * margin > tile_h) still stay in [1e-3, 1.0]
    w_overlap = make_feather_weight(
        32,
        32,
        touch_top=False,
        touch_bottom=False,
        touch_left=False,
        touch_right=False,
        margin_y=20,
        margin_x=20,
    )
    assert float(w_overlap.min()) >= 1e-3
    assert float(w_overlap.max()) <= 1.0


def test_tile_seam_alignment_preserves_peak_and_pixel_ground_truth() -> None:
    """Synthetic defect placed directly on tile seam preserves peak without attenuation."""
    height, width = 128, 224
    # tile_size=128, overlap=0.25 -> tile0 x=[0,128), tile1 x=[96,224)
    # Place defects across x=95..98 (left overlap seam), x=110..114, and x=126..130 (right edge)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[40:50, 95:99, :] = 255
    rgb[60:70, 110:115, :] = 200
    rgb[80:90, 126:131, :] = 255
    gt_map = (rgb[:, :, 0].astype(np.float32)) / 255.0

    predictor = TiledDefectPredictor(
        _PixelIntensityPredictor(),
        TilingConfig(tile_size=128, overlap_ratio=0.25, include_global=False),
    )
    out = predictor.predict(rgb)
    assert out.anomaly_map.shape == (height, width)
    assert out.anomaly_map.dtype == np.float32
    assert np.allclose(out.anomaly_map, gt_map, atol=1e-6)
    assert math.isclose(float(out.anomaly_map[45, 96]), 1.0, abs_tol=1e-6)
    assert math.isclose(float(out.anomaly_map[85, 128]), 1.0, abs_tol=1e-6)
    assert math.isclose(out.image_score, 1.0, abs_tol=1e-6)


def test_microscopic_small_defect_recall_gain_over_naive_global() -> None:
    """SAHI tiling finds a 3x3 defect in 256x256 that naive 64x64 downscaling misses."""
    rgb = np.full((256, 256, 3), 20, dtype=np.uint8)
    # 3x3 microscopic defect at y=[140, 143), x=[170, 173)
    rgb[140:143, 170:173, :] = 255

    base = _Downscale64x64Detector(threshold=0.58)
    naive_out = base.predict(rgb)

    tiled_predictor = TiledDefectPredictor(
        base,
        TilingConfig(tile_size=128, overlap_ratio=0.25, include_global=True, fusion_mode="max"),
    )
    tiled_out = tiled_predictor.predict(rgb)

    # Naive full-frame downscaling blurs 3x3 across 4x4 grid cells -> misses defect
    assert naive_out.image_score < 0.05
    assert float(naive_out.anomaly_map[140:143, 170:173].max()) < 0.05

    # Tiled SAHI predictor cleanly detects the 3x3 defect with localized peak
    assert tiled_out.image_score > 0.75
    assert tiled_out.image_score > naive_out.image_score + 0.7
    defect_region_peak = float(tiled_out.anomaly_map[140:143, 170:173].max())
    assert defect_region_peak > 0.5
    peak_y, peak_x = np.unravel_index(np.argmax(tiled_out.anomaly_map), tiled_out.anomaly_map.shape)
    assert 139 <= peak_y <= 143
    assert 169 <= peak_x <= 173


def test_tiled_predictor_fusion_modes_metadata_and_batch() -> None:
    """TiledDefectPredictor covers max/weighted fusion, include_global, and predict_batch."""
    base = _PixelIntensityPredictor()
    rgb = np.zeros((160, 160, 3), dtype=np.uint8)
    # Tile 0 covers [0, 128)x[0, 128), so [20, 40)x[20, 40) is only in Tile 0
    rgb[20:40, 20:40, 0] = 255

    # Mock a base predictor that returns lower score on full-frame vs tiles
    class _GlobalWeakPredictor(_PixelIntensityPredictor):
        def predict(self, img: np.ndarray) -> PredictionOutput:
            self.predict_calls += 1
            h, w = img.shape[:2]
            return PredictionOutput(
                image_score=0.2,
                anomaly_map=np.full((h, w), 0.2, dtype=np.float32),
                model_name=self.model_name,
                variant=self.variant,
                latency_ms=0.1,
            )

    weak_global = _GlobalWeakPredictor()
    assert isinstance(
        TiledDefectPredictor(weak_global, TilingConfig(tile_size=128)),
        DefectPredictor,
    )

    # Weighted fusion with include_global=True
    weighted_pred = TiledDefectPredictor(
        weak_global,
        TilingConfig(
            tile_size=128,
            overlap_ratio=0.25,
            include_global=True,
            fusion_mode="weighted",
            global_weight=0.35,
            model_name="custom_sahi",
        ),
    )
    assert weighted_pred.model_name == "custom_sahi"
    assert weighted_pred.variant == "onnx_fp32"
    w_out = weighted_pred.predict(rgb)
    # max(tile_scores)=1.0, global_score=0.2 -> 0.65 * 1.0 + 0.35 * 0.2 = 0.72
    assert math.isclose(w_out.image_score, 0.72, abs_tol=1e-6)
    assert math.isclose(float(w_out.anomaly_map[25, 25]), 0.65 * 1.0 + 0.35 * 0.2, abs_tol=1e-5)
    assert math.isclose(float(w_out.anomaly_map[150, 150]), 0.35 * 0.2, abs_tol=1e-5)
    assert w_out.latency_ms >= 0.0
    assert w_out.metadata == {
        "num_tiles": 4,
        "tile_size": 128,
        "overlap_ratio": 0.25,
        "include_global": 1,
    }
    assert weak_global.predict_calls == 1

    # include_global=False skips global predict call
    no_global_pred = TiledDefectPredictor(
        base,
        TilingConfig(tile_size=128, overlap_ratio=0.25, include_global=False),
    )
    ng_out = no_global_pred.predict(rgb)
    assert base.predict_calls == 0
    assert ng_out.metadata["include_global"] == 0
    assert math.isclose(ng_out.image_score, 1.0, abs_tol=1e-6)

    # predict_batch
    assert no_global_pred.predict_batch([]) == []
    batch_out = no_global_pred.predict_batch([rgb, np.zeros((128, 128, 3), dtype=np.uint8)])
    assert len(batch_out) == 2
    assert math.isclose(batch_out[0].image_score, 1.0, abs_tol=1e-6)
    assert math.isclose(batch_out[1].image_score, 0.0, abs_tol=1e-6)


def test_stitch_tile_maps_validation_errors() -> None:
    """stitch_tile_maps and helpers reject invalid inputs, shapes, and uncovered pixels."""
    box = TileBox(y0=0, x0=0, y1=32, x1=32)
    ones = np.ones((32, 32), dtype=np.float32)

    with pytest.raises(ValueError):
        stitch_tile_maps([], 32, 32)
    with pytest.raises(ValueError):
        stitch_tile_maps([((0, 0, 32, 32), ones)], 32, 32)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        stitch_tile_maps([(box, np.ones((32,), dtype=np.float32))], 32, 32)
    with pytest.raises(ValueError):
        stitch_tile_maps([(box, np.ones((16, 32), dtype=np.float32))], 32, 32)
    with pytest.raises(ValueError):
        stitch_tile_maps([(box, ones)], 16, 32)
    with pytest.raises(ValueError):
        stitch_tile_maps([(box, np.full((32, 32), np.nan, dtype=np.float32))], 32, 32)
    # Uncovered pixel region [32:64, 32:64]
    with pytest.raises(ValueError):
        stitch_tile_maps([(box, ones)], 64, 64)

    # Parameter validation on grid/feather helpers
    with pytest.raises(ValueError):
        compute_tile_grid(0, 64, tile_size=32)
    with pytest.raises(ValueError):
        compute_tile_grid(64, 64, tile_size=8)
    with pytest.raises(ValueError):
        compute_tile_grid(64, 64, tile_size=32, overlap_ratio="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_tile_grid(64, 64, tile_size=32, overlap_ratio=0.8)
    with pytest.raises(ValueError):
        make_feather_weight(
            32,
            32,
            touch_top=True,
            touch_bottom=True,
            touch_left=True,
            touch_right=True,
            margin_y=-1,
            margin_x=0,
        )

    # TiledDefectPredictor constructor and runtime contract checks
    with pytest.raises(ValueError):
        TiledDefectPredictor(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TiledDefectPredictor(_ConstantOnesPredictor(), config="bad")  # type: ignore[arg-type]

    class _BadBatchCountPredictor(_ConstantOnesPredictor):
        def predict_batch(self, images: Sequence[np.ndarray]) -> list[PredictionOutput]:
            return []

    with pytest.raises(RuntimeError):
        TiledDefectPredictor(
            _BadBatchCountPredictor(),
            TilingConfig(tile_size=32, include_global=False),
        ).predict(np.zeros((64, 64, 3), dtype=np.uint8))

    class _BadGlobalShapePredictor(_ConstantOnesPredictor):
        def predict(self, rgb: np.ndarray) -> PredictionOutput:
            return PredictionOutput(
                image_score=0.5,
                anomaly_map=np.ones((8, 8), dtype=np.float32),
                model_name=self.model_name,
                variant=self.variant,
                latency_ms=0.1,
            )

        def predict_batch(self, images: Sequence[np.ndarray]) -> list[PredictionOutput]:
            return [super(_BadGlobalShapePredictor, self).predict(img) for img in images]

    with pytest.raises(ValueError):
        TiledDefectPredictor(
            _BadGlobalShapePredictor(),
            TilingConfig(tile_size=64, include_global=True),
        ).predict(np.zeros((32, 32, 3), dtype=np.uint8))
