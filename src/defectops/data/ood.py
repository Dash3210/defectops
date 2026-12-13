"""Deterministic industrial OOD corruptions and visual contact-sheet rendering."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pydantic import BaseModel, ConfigDict, Field

from defectops.data.fixtures import array_sha256, generate_sample_arrays

CorruptionName = Literal[
    "gaussian_blur",
    "low_light",
    "rotation",
    "jpeg_compression",
    "downscale_small_defect",
    "compound",
]
SeverityTier = Literal["S1", "S2"]

CORRUPTIONS: tuple[CorruptionName, ...] = (
    "gaussian_blur",
    "low_light",
    "rotation",
    "jpeg_compression",
    "downscale_small_defect",
    "compound",
)
SEVERITIES: tuple[SeverityTier, ...] = ("S1", "S2")

_BLUR_RADIUS: Mapping[SeverityTier, float] = MappingProxyType({"S1": 1.0, "S2": 2.2})
_LOW_LIGHT_PARAMS: Mapping[SeverityTier, tuple[float, float]] = MappingProxyType(
    {"S1": (1.5, 0.78), "S2": (2.2, 0.55)}
)
_ROTATION_RANGE: Mapping[SeverityTier, tuple[float, float]] = MappingProxyType(
    {"S1": (3.0, 7.0), "S2": (9.0, 15.0)}
)
_JPEG_QUALITY: Mapping[SeverityTier, int] = MappingProxyType({"S1": 55, "S2": 25})
_JPEG_SUBSAMPLING: int = 2
_DOWNSCALE_FACTOR: Mapping[SeverityTier, float] = MappingProxyType({"S1": 0.5, "S2": 0.25})
_MIN_DOWNSCALE_SIDE: int = 8

_GRID_COLUMNS: tuple[str, ...] = ("clean", *CORRUPTIONS)
_GRID_HEADER_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "clean": "clean",
        "gaussian_blur": "gaussian_\nblur",
        "low_light": "low_light",
        "rotation": "rotation",
        "jpeg_compression": "jpeg_\ncompression",
        "downscale_small_defect": "downscale_\nsmall_defect",
        "compound": "compound",
    }
)


class OODTransformMetadata(BaseModel):
    """Immutable provenance and integrity metadata for a single OOD transform."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    corruption: CorruptionName
    severity: SeverityTier
    seed: int
    sample_id: str = Field(min_length=1)
    params: dict[str, float | int | str]
    input_defect_pixels: int = Field(ge=0)
    output_defect_pixels: int = Field(ge=0)
    output_image_sha256: str = Field(min_length=64, max_length=64)
    output_mask_sha256: str = Field(min_length=64, max_length=64)


@dataclass(frozen=True)
class OODResult:
    """Immutable container for a transformed RGB image, aligned mask, and metadata."""

    image: np.ndarray
    mask: np.ndarray
    metadata: OODTransformMetadata


def _validate_inputs(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    corruption: str,
    severity: str,
    seed: int,
    sample_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate inputs and return `(rgb, mask)` without mutating caller buffers."""
    if corruption not in CORRUPTIONS:
        raise ValueError(f"Unsupported corruption {corruption!r}; expected one of {CORRUPTIONS}")
    if severity not in SEVERITIES:
        raise ValueError(f"Unsupported severity {severity!r}; expected one of {SEVERITIES}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError(f"sample_id must be a non-empty string, got {sample_id!r}")

    if not isinstance(rgb, np.ndarray):
        raise ValueError(f"rgb must be a numpy.ndarray, got {type(rgb).__name__}")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError(f"rgb must have shape (H, W, 3) with H, W > 0, got {rgb.shape}")
    if rgb.dtype != np.uint8:
        raise ValueError(f"rgb must have dtype uint8, got {rgb.dtype}")

    height, width = rgb.shape[:2]
    if mask is None:
        return rgb, np.zeros((height, width), dtype=np.uint8)

    if not isinstance(mask, np.ndarray):
        raise ValueError(f"mask must be a numpy.ndarray or None, got {type(mask).__name__}")
    if mask.ndim != 2 or mask.shape != (height, width):
        raise ValueError(f"mask must have shape {(height, width)}, got {mask.shape}")
    if mask.dtype != np.uint8:
        raise ValueError(f"mask must have dtype uint8, got {mask.dtype}")
    if not bool(np.all((mask == 0) | (mask == 255))):
        raise ValueError("mask values must be strictly binary in {0, 255}")

    return rgb, mask


def _derive_rng(
    seed: int,
    sample_id: str,
    corruption: CorruptionName,
    severity: SeverityTier,
) -> np.random.Generator:
    """Derive an isolated deterministic PCG64 RNG via SHA-256 without touching global state."""
    payload = f"{seed}:{sample_id}:{corruption}:{severity}".encode()
    derived_seed = int.from_bytes(hashlib.sha256(payload).digest()[:16], byteorder="big")
    return np.random.Generator(np.random.PCG64(derived_seed))


def _apply_gaussian_blur(
    rgb: np.ndarray,
    severity: SeverityTier,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    """Apply Pillow Gaussian blur to an RGB array."""
    radius = _BLUR_RADIUS[severity]
    blurred = Image.fromarray(rgb, mode="RGB").filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(blurred, dtype=np.uint8).copy(), {"radius": radius}


def _apply_low_light(
    rgb: np.ndarray,
    severity: SeverityTier,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    """Apply deterministic gamma + gain tone curve via a 256-entry uint8 LUT."""
    gamma, gain = _LOW_LIGHT_PARAMS[severity]
    levels = np.arange(256, dtype=np.float64)
    lut = np.clip(np.rint(((levels / 255.0) ** gamma) * gain * 255.0), 0, 255).astype(np.uint8)
    out_rgb = lut[rgb]
    return out_rgb, {"gamma": gamma, "gain": gain}


def _rotate_pair(
    rgb: np.ndarray,
    mask: np.ndarray,
    angle_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate RGB (bilinear) and binary mask (nearest) together to preserve alignment."""
    rot_img = Image.fromarray(rgb, mode="RGB").rotate(
        angle_deg,
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=(0, 0, 0),
    )
    rot_mask = Image.fromarray(mask, mode="L").rotate(
        angle_deg,
        resample=Image.Resampling.NEAREST,
        expand=False,
        fillcolor=0,
    )
    return (
        np.asarray(rot_img, dtype=np.uint8).copy(),
        np.asarray(rot_mask, dtype=np.uint8).copy(),
    )


def _apply_rotation(
    rgb: np.ndarray,
    mask: np.ndarray,
    severity: SeverityTier,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | str]]:
    """Apply deterministic rotation with mask-survival guard for defective samples."""
    low_deg, high_deg = _ROTATION_RANGE[severity]
    sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
    magnitude = round(float(rng.uniform(low_deg, high_deg)), 1)
    requested_angle = round(sign * magnitude, 1)

    input_defect_pixels = int(np.count_nonzero(mask))
    actual_angle = requested_angle
    out_rgb, out_mask = _rotate_pair(rgb, mask, actual_angle)

    if input_defect_pixels > 0 and int(np.count_nonzero(out_mask)) == 0:
        actual_angle = round(-requested_angle, 1)
        out_rgb, out_mask = _rotate_pair(rgb, mask, actual_angle)

    if input_defect_pixels > 0 and int(np.count_nonzero(out_mask)) == 0:
        actual_angle = 0.0
        out_rgb = rgb.copy()
        out_mask = mask.copy()

    return (
        out_rgb,
        out_mask,
        {
            "angle_deg": float(actual_angle),
            "requested_angle_deg": float(requested_angle),
        },
    )


def _apply_jpeg_compression(
    rgb: np.ndarray,
    severity: SeverityTier,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    """Apply in-memory JPEG encode/decode round-trip compression."""
    quality = _JPEG_QUALITY[severity]
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(
        buf,
        format="JPEG",
        quality=quality,
        subsampling=_JPEG_SUBSAMPLING,
    )
    buf.seek(0)
    with Image.open(buf) as decoded:
        out_rgb = np.asarray(decoded.convert("RGB"), dtype=np.uint8).copy()
    return out_rgb, {"quality": quality, "subsampling": _JPEG_SUBSAMPLING}


def _apply_downscale_small_defect(
    rgb: np.ndarray,
    severity: SeverityTier,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    """Downscale and restore RGB image using bilinear resampling to stress small defects."""
    scale = _DOWNSCALE_FACTOR[severity]
    height, width = rgb.shape[:2]
    min_w = min(_MIN_DOWNSCALE_SIDE, width)
    min_h = min(_MIN_DOWNSCALE_SIDE, height)
    down_w = max(min_w, int(round(width * scale)))
    down_h = max(min_h, int(round(height * scale)))

    pil_img = Image.fromarray(rgb, mode="RGB")
    downsampled = pil_img.resize((down_w, down_h), resample=Image.Resampling.BILINEAR)
    restored = downsampled.resize((width, height), resample=Image.Resampling.BILINEAR)
    out_rgb = np.asarray(restored, dtype=np.uint8).copy()
    return out_rgb, {"scale": scale, "down_width": down_w, "down_height": down_h}


def _apply_compound(
    rgb: np.ndarray,
    mask: np.ndarray,
    severity: SeverityTier,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | str]]:
    """Apply chained factory stress (S1: light+blur+jpeg; S2: rot+light+blur+jpeg)."""
    params: dict[str, float | int | str] = {}
    cur_rgb = rgb
    cur_mask = mask.copy()

    if severity == "S2":
        cur_rgb, cur_mask, rot_params = _apply_rotation(cur_rgb, cur_mask, severity, rng)
        params.update(rot_params)
        params["steps"] = "rotation->low_light->gaussian_blur->jpeg_compression"
    else:
        params["steps"] = "low_light->gaussian_blur->jpeg_compression"

    cur_rgb, light_params = _apply_low_light(cur_rgb, severity)
    params.update(light_params)

    cur_rgb, blur_params = _apply_gaussian_blur(cur_rgb, severity)
    params.update(blur_params)

    cur_rgb, jpeg_params = _apply_jpeg_compression(cur_rgb, severity)
    params.update(jpeg_params)

    return cur_rgb, cur_mask, params


def apply_ood_corruption(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    corruption: CorruptionName,
    severity: SeverityTier,
    *,
    seed: int = 42,
    sample_id: str = "sample",
) -> OODResult:
    """Apply a single deterministic OOD factory corruption to `(rgb, mask)`.

    Args:
        rgb: Input RGB uint8 array of shape `(H, W, 3)`.
        mask: Optional binary uint8 mask of shape `(H, W)` with values in `{0, 255}`.
            If `None`, an all-zero mask of shape `(H, W)` is used.
        corruption: Name of the OOD corruption to apply.
        severity: Severity tier (`"S1"` mild or `"S2"` harsh).
        seed: Base integer seed used to derive a per-call deterministic RNG.
        sample_id: Stable sample identifier mixed into the SHA-256 seed derivation.

    Returns:
        Frozen `OODResult` containing newly allocated `image`, `mask`, and `metadata`.

    Raises:
        ValueError: If arguments, array shapes/dtypes, or binary mask invariants fail.
    """
    rgb_in, mask_in = _validate_inputs(rgb, mask, corruption, severity, seed, sample_id)
    rng = _derive_rng(seed, sample_id, corruption, severity)
    input_defect_pixels = int(np.count_nonzero(mask_in))

    if corruption == "gaussian_blur":
        out_rgb, params = _apply_gaussian_blur(rgb_in, severity)
        out_mask = mask_in.copy()
    elif corruption == "low_light":
        out_rgb, params = _apply_low_light(rgb_in, severity)
        out_mask = mask_in.copy()
    elif corruption == "rotation":
        out_rgb, out_mask, params = _apply_rotation(rgb_in, mask_in, severity, rng)
    elif corruption == "jpeg_compression":
        out_rgb, params = _apply_jpeg_compression(rgb_in, severity)
        out_mask = mask_in.copy()
    elif corruption == "downscale_small_defect":
        out_rgb, params = _apply_downscale_small_defect(rgb_in, severity)
        out_mask = mask_in.copy()
    else:
        out_rgb, out_mask, params = _apply_compound(rgb_in, mask_in, severity, rng)

    metadata = OODTransformMetadata(
        corruption=corruption,
        severity=severity,
        seed=seed,
        sample_id=sample_id,
        params=params,
        input_defect_pixels=input_defect_pixels,
        output_defect_pixels=int(np.count_nonzero(out_mask)),
        output_image_sha256=array_sha256(out_rgb),
        output_mask_sha256=array_sha256(out_mask),
    )
    return OODResult(image=out_rgb, mask=out_mask, metadata=metadata)


def generate_ood_suite(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    *,
    seed: int = 42,
    sample_id: str = "sample",
    severities: Sequence[SeverityTier] = SEVERITIES,
    corruptions: Sequence[CorruptionName] = CORRUPTIONS,
) -> dict[tuple[SeverityTier, CorruptionName], OODResult]:
    """Generate the Cartesian product of OOD results across severities and corruptions.

    Args:
        rgb: Input RGB uint8 array of shape `(H, W, 3)`.
        mask: Optional binary uint8 mask of shape `(H, W)` with values in `{0, 255}`.
        seed: Base integer seed for deterministic per-transform RNG derivation.
        sample_id: Stable sample identifier mixed into the SHA-256 seed derivation.
        severities: Sequence of severity tiers to evaluate.
        corruptions: Sequence of corruption names to evaluate.

    Returns:
        Dictionary keyed by `(severity, corruption)` mapping to `OODResult`.
    """
    results: dict[tuple[SeverityTier, CorruptionName], OODResult] = {}
    for severity in severities:
        for corruption in corruptions:
            results[(severity, corruption)] = apply_ood_corruption(
                rgb,
                mask,
                corruption,
                severity,
                seed=seed,
                sample_id=sample_id,
            )
    return results


def _overlay_mask_contour(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return a copy of `rgb` with a 1-pixel bright contour around `mask > 0`."""
    vis = rgb.copy()
    fg = mask > 0
    if not bool(np.any(fg)):
        return vis

    padded = np.pad(fg, pad_width=1, mode="constant", constant_values=False)
    dilated = (
        padded[:-2, 1:-1]
        | padded[2:, 1:-1]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
    )
    contour = dilated & (~fg)
    if not bool(np.any(contour)):
        contour = fg
    vis[contour] = np.array([255, 64, 80], dtype=np.uint8)
    return vis


def render_ood_grid(
    output_path: Path,
    *,
    seed: int = 42,
    image_size: int = 128,
    categories: Sequence[str] = ("pcb_micro", "metal_nut", "tile_surface"),
) -> Path:
    """Render a labeled contact-sheet PNG across categories, severities, and corruptions.

    Rows correspond to `(category, severity)` pairs and columns correspond to
    `clean` followed by all 6 factory corruptions. Defect masks are highlighted with
    a 1-pixel bright contour to aid visual alignment spot-checks.

    Args:
        output_path: Destination path for the rendered RGB PNG contact sheet.
        seed: Deterministic seed used for both fixture synthesis and OOD transforms.
        image_size: Square tile size in pixels for each sample cell.
        categories: Fixture categories to include as rows in the grid.

    Returns:
        Resolved `Path` written to disk.

    Raises:
        ValueError: If `categories` is empty or fixture generation arguments are invalid.
    """
    if not categories:
        raise ValueError("categories must contain at least one category name")

    row_specs: list[tuple[str, SeverityTier, np.ndarray, np.ndarray]] = []
    for category in categories:
        rgb, mask, _ = generate_sample_arrays(
            category=category,
            split="test",
            index=2,
            label=1,
            seed=seed,
            image_size=image_size,
        )
        for severity in SEVERITIES:
            row_specs.append((category, severity, rgb, mask))

    header_h = 34
    label_w = 112
    pad = 4
    n_cols = len(_GRID_COLUMNS)
    n_rows = len(row_specs)

    canvas_w = label_w + pad + n_cols * (image_size + pad)
    canvas_h = header_h + pad + n_rows * (image_size + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(24, 26, 32))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # Crisp column header bar
    draw.rectangle([(0, 0), (canvas_w - 1, header_h - 1)], fill=(38, 42, 52))
    draw.text((8, 10), "category / sev", fill=(220, 224, 232), font=font)
    for col_idx, col_name in enumerate(_GRID_COLUMNS):
        x0 = label_w + pad + col_idx * (image_size + pad)
        label = _GRID_HEADER_LABELS.get(col_name, col_name)
        draw.text((x0 + 4, 4), label, fill=(235, 240, 248), font=font)

    for row_idx, (category, severity, clean_rgb, clean_mask) in enumerate(row_specs):
        y0 = header_h + pad + row_idx * (image_size + pad)
        row_label = f"{category}\n{severity}"
        draw.text((8, y0 + max(4, image_size // 3)), row_label, fill=(220, 224, 232), font=font)

        sample_id = f"{category}_test_02"
        clean_tile = _overlay_mask_contour(clean_rgb, clean_mask)
        canvas.paste(Image.fromarray(clean_tile, mode="RGB"), (label_w + pad, y0))

        for col_idx, corruption in enumerate(CORRUPTIONS, start=1):
            res = apply_ood_corruption(
                clean_rgb,
                clean_mask,
                corruption,
                severity,
                seed=seed,
                sample_id=sample_id,
            )
            tile = _overlay_mask_contour(res.image, res.mask)
            x0 = label_w + pad + col_idx * (image_size + pad)
            canvas.paste(Image.fromarray(tile, mode="RGB"), (x0, y0))

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path
