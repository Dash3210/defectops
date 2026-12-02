"""Deterministic procedural defect fixtures and canonical SHA-256 manifest verification."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION: str = "1.0"
MIN_IMAGE_SIZE: int = 32
CATEGORIES: tuple[str, ...] = ("pcb_micro", "metal_nut", "tile_surface")
SPLITS: tuple[str, ...] = ("train", "cal", "val", "test")

_DEFECT_TYPES: Mapping[str, str] = MappingProxyType(
    {
        "pcb_micro": "solder_bridge",
        "metal_nut": "hairline_crack",
        "tile_surface": "surface_scratch",
    }
)
_VALID_DEFECT_TYPES: frozenset[str] = frozenset({"normal", *_DEFECT_TYPES.values()})

_SPLIT_SCHEDULE: Mapping[str, tuple[tuple[int, int], ...]] = MappingProxyType(
    {
        "train": ((0, 0), (1, 0), (2, 0), (3, 0)),
        "cal": ((0, 0), (1, 0), (2, 1), (3, 1)),
        "val": ((0, 0), (1, 0), (2, 1), (3, 1)),
        "test": ((0, 0), (1, 0), (2, 1), (3, 1)),
    }
)

_EXPECTED_SAMPLE_SPECS: frozenset[tuple[str, str, int, int]] = frozenset(
    (category, split, index, label)
    for category in CATEGORIES
    for split in SPLITS
    for index, label in _SPLIT_SCHEDULE[split]
)

_LIGHT_DIRS: tuple[tuple[int, int], ...] = (
    (-2, -1),
    (-1, -2),
    (1, -2),
    (2, -1),
    (2, 1),
    (1, 2),
    (-1, 2),
    (-2, 1),
)

_CRACK_DIRS_16: tuple[tuple[int, int], ...] = (
    (16, 0),
    (15, 6),
    (11, 11),
    (6, 15),
    (0, 16),
    (-6, 15),
    (-11, 11),
    (-15, 6),
    (-16, 0),
    (-15, -6),
    (-11, -11),
    (-6, -15),
    (0, -16),
    (6, -15),
    (11, -11),
    (15, -6),
)


class FixtureSample(BaseModel):
    """Immutable metadata and canonical array hashes for a single fixture sample."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str = Field(min_length=1)
    category: str
    split: str
    label: int
    defect_type: str
    image_relpath: str = Field(min_length=1)
    mask_relpath: str = Field(min_length=1)
    width: int = Field(ge=MIN_IMAGE_SIZE)
    height: int = Field(ge=MIN_IMAGE_SIZE)
    defect_pixel_count: int = Field(ge=0)
    image_array_sha256: str = Field(min_length=64, max_length=64)
    mask_array_sha256: str = Field(min_length=64, max_length=64)

    @field_validator("category")
    @classmethod
    def _validate_category(cls, value: str) -> str:
        if value not in CATEGORIES:
            raise ValueError(f"Unsupported category {value!r}; expected one of {CATEGORIES}")
        return value

    @field_validator("split")
    @classmethod
    def _validate_split(cls, value: str) -> str:
        if value not in SPLITS:
            raise ValueError(f"Unsupported split {value!r}; expected one of {SPLITS}")
        return value

    @field_validator("label")
    @classmethod
    def _validate_label(cls, value: int) -> int:
        if value not in (0, 1):
            raise ValueError(f"label must be 0 or 1, got {value!r}")
        return value

    @field_validator("defect_type")
    @classmethod
    def _validate_defect_type(cls, value: str) -> str:
        if value not in _VALID_DEFECT_TYPES:
            raise ValueError(f"Unsupported defect_type {value!r}")
        return value


class FixtureManifest(BaseModel):
    """Immutable manifest pinning deterministic synthetic fixture regeneration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = SCHEMA_VERSION
    seed: int = Field(ge=0)
    image_size: int = Field(ge=MIN_IMAGE_SIZE)
    samples: tuple[FixtureSample, ...]


def array_sha256(arr: np.ndarray) -> str:
    """Compute canonical SHA-256 hex digest over array shape, dtype, and contiguous bytes."""
    contiguous = np.ascontiguousarray(arr)
    digest = hashlib.sha256()
    digest.update(f"{contiguous.shape}:{contiguous.dtype}:".encode())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _validate_sample_args(
    category: str,
    split: str,
    index: int,
    label: int,
    seed: int,
    image_size: int,
) -> None:
    """Validate arguments for deterministic sample synthesis."""
    if category not in CATEGORIES:
        raise ValueError(f"Invalid category {category!r}; expected one of {CATEGORIES}")
    if split not in SPLITS:
        raise ValueError(f"Invalid split {split!r}; expected one of {SPLITS}")
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError(f"index must be a non-negative integer, got {index!r}")
    if isinstance(label, bool) or label not in (0, 1):
        raise ValueError(f"label must be 0 or 1, got {label!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if (
        isinstance(image_size, bool)
        or not isinstance(image_size, int)
        or image_size < MIN_IMAGE_SIZE
    ):
        raise ValueError(
            f"image_size must be an integer >= {MIN_IMAGE_SIZE}, got {image_size!r}"
        )


def _derive_sample_seed(
    seed: int,
    category: str,
    split: str,
    index: int,
    label: int,
) -> int:
    """Derive a cross-platform deterministic 128-bit integer seed via SHA-256."""
    payload = f"{seed}:{category}:{split}:{index}:{label}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], byteorder="big")


def _draw_bresenham_line(
    mask: np.ndarray,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
    *,
    radius: int = 0,
    clip_mask: np.ndarray | None = None,
) -> None:
    """Draw a pure-integer Bresenham line onto `mask` using a Manhattan brush of `radius`."""
    height, width = mask.shape
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    cx, cy = x0, y0

    while True:
        for oy in range(-radius, radius + 1):
            rem = radius - abs(oy)
            for ox in range(-rem, rem + 1):
                ny = cy + oy
                nx = cx + ox
                if (
                    0 <= ny < height
                    and 0 <= nx < width
                    and (clip_mask is None or bool(clip_mask[ny, nx]))
                ):
                    mask[ny, nx] = 255
        if cx == x1 and cy == y1:
            break
        err2 = 2 * err
        if err2 >= dy:
            err += dy
            cx += sx
        if err2 <= dx:
            err += dx
            cy += sy


def _generate_pcb_micro(
    rng: np.random.Generator,
    label: int,
    image_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a dark-green PCB substrate with traces, pads, and optional micro solder bridge."""
    coords = np.arange(image_size, dtype=np.int32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    period = max(4, image_size // 32)
    half_p = period // 2
    quarter_p = half_p // 2
    weave = (
        np.abs((xx % period) - half_p)
        - quarter_p
        + np.abs((yy % period) - half_p)
        - quarter_p
    )

    base = np.empty((image_size, image_size, 3), dtype=np.int32)
    base[:, :, 0] = 18 + weave
    base[:, :, 1] = 68 + 2 * weave
    base[:, :, 2] = 36 + weave
    base += rng.integers(-4, 5, size=base.shape, dtype=np.int32)

    trace_w = max(1, image_size // 64)
    pad_r = max(2, image_size // 42)
    step = max(8, image_size // 6)
    offset_y = int(rng.integers(step // 3, max(step // 3 + 1, step)))
    offset_x = int(rng.integers(step // 3, max(step // 3 + 1, step)))

    ys = list(range(offset_y, image_size - pad_r, step))
    xs = list(range(offset_x, image_size - pad_r, step))
    for y_pos in ys:
        y0, y1 = max(0, y_pos - trace_w), min(image_size, y_pos + trace_w + 1)
        base[y0:y1, :, :] = np.array([44, 118, 62], dtype=np.int32)
    for x_pos in xs:
        x0, x1 = max(0, x_pos - trace_w), min(image_size, x_pos + trace_w + 1)
        base[:, x0:x1, :] = np.array([40, 112, 58], dtype=np.int32)
    for y_pos in ys:
        for x_pos in xs:
            y0, y1 = max(0, y_pos - pad_r), min(image_size, y_pos + pad_r + 1)
            x0, x1 = max(0, x_pos - pad_r), min(image_size, x_pos + pad_r + 1)
            base[y0:y1, x0:x1, :] = np.array([188, 162, 78], dtype=np.int32)

    mask = np.zeros((image_size, image_size), dtype=np.uint8)
    if label == 1:
        bh_base = int(rng.integers(3, 6))
        bw_base = int(rng.integers(3, 6))
        bh = max(2, (bh_base * image_size + 128) // 256)
        bw = max(2, (bw_base * image_size + 128) // 256)
        margin = max(4, image_size // 8)
        top = int(rng.integers(margin, max(margin + 1, image_size - margin - bh)))
        left = int(rng.integers(margin, max(margin + 1, image_size - margin - bw)))
        mask[top : top + bh, left : left + bw] = 255
        solder = np.array([236, 241, 246], dtype=np.int32)
        base[top : top + bh, left : left + bw, :] = solder + rng.integers(
            -6, 7, size=(bh, bw, 3), dtype=np.int32
        )

    rgb = np.clip(base, 0, 255).astype(np.uint8)
    return rgb, mask


def _generate_metal_nut(
    rng: np.random.Generator,
    label: int,
    image_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a brushed hexagonal metal nut on dark background with optional crack."""
    center = image_size // 2
    coords = np.arange(image_size, dtype=np.int64) - center
    dy, dx = np.meshgrid(coords, coords, indexing="ij")
    r_sq = dx * dx + dy * dy

    r_hex = max(10, (image_size * 39) // 100)
    r_in = max(4, (image_size * 15) // 100)
    orient = int(rng.integers(0, 2))
    abs_dx = np.abs(dx)
    abs_dy = np.abs(dy)
    if orient == 0:
        in_hex = (abs_dy <= r_hex) & (abs_dy + 2 * abs_dx <= 2 * r_hex)
    else:
        in_hex = (abs_dx <= r_hex) & (abs_dx + 2 * abs_dy <= 2 * r_hex)
    nut_mask = in_hex & (r_sq >= r_in * r_in)

    lx, ly = _LIGHT_DIRS[int(rng.integers(0, len(_LIGHT_DIRS)))]
    band_scale = max(1, (r_hex * r_hex) // 64)
    ring_phase = int(rng.integers(0, 8))
    ring_idx = ((r_sq // band_scale) + ring_phase) % 8
    ring_wave = np.abs(ring_idx - 4) * 3 - 6
    lighting = (dx * lx + dy * ly) * 10 // r_hex
    grain = rng.integers(-5, 6, size=(image_size, image_size), dtype=np.int64)
    brushed = (152 + lighting + ring_wave + grain).astype(np.int32)

    base = rng.integers(-3, 4, size=(image_size, image_size, 3), dtype=np.int32)
    base[:, :, 0] += 20
    base[:, :, 1] += 22
    base[:, :, 2] += 26
    base[:, :, 0] = np.where(nut_mask, brushed - 4, base[:, :, 0])
    base[:, :, 1] = np.where(nut_mask, brushed, base[:, :, 1])
    base[:, :, 2] = np.where(nut_mask, brushed + 6, base[:, :, 2])

    mask = np.zeros((image_size, image_size), dtype=np.uint8)
    if label == 1:
        vx, vy = _CRACK_DIRS_16[int(rng.integers(0, len(_CRACK_DIRS_16)))]
        r0 = r_in + max(1, (r_hex - r_in) // 10)
        r1 = max(r0 + 1, (r_hex * 78) // 100)
        rm = (r0 + r1) // 2
        x0 = center + (vx * r0) // 16
        y0 = center + (vy * r0) // 16
        x1 = center + (vx * r1) // 16
        y1 = center + (vy * r1) // 16
        kink_max = max(1, r_hex // 16)
        kink = int(rng.integers(-kink_max, kink_max + 1))
        xm = center + (vx * rm - vy * kink) // 16
        ym = center + (vy * rm + vx * kink) // 16

        crack_radius = 1 if image_size >= 128 else 0
        _draw_bresenham_line(mask, y0, x0, ym, xm, radius=crack_radius, clip_mask=nut_mask)
        _draw_bresenham_line(mask, ym, xm, y1, x1, radius=crack_radius, clip_mask=nut_mask)

        crack_bool = mask > 0
        base[crack_bool, 0] = 26
        base[crack_bool, 1] = 28
        base[crack_bool, 2] = 32

    rgb = np.clip(base, 0, 255).astype(np.uint8)
    return rgb, mask


def _generate_tile_surface(
    rng: np.random.Generator,
    label: int,
    image_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a speckled ceramic tile with an optional localized diagonal scratch."""
    center = image_size // 2
    coords = np.arange(image_size, dtype=np.int32) - center
    dy, dx = np.meshgrid(coords, coords, indexing="ij")
    gx, gy = _LIGHT_DIRS[int(rng.integers(0, len(_LIGHT_DIRS)))]
    gradient = (dx * gx + dy * gy) * 6 // max(1, center)

    base = rng.integers(-6, 7, size=(image_size, image_size, 3), dtype=np.int32)
    base[:, :, 0] += 194 + gradient
    base[:, :, 1] += 186 + gradient
    base[:, :, 2] += 172 + gradient

    speckle_roll = rng.integers(0, 1000, size=(image_size, image_size), dtype=np.int32)
    base[speckle_roll < 30] -= 28
    base[speckle_roll >= 975] += 18

    mask = np.zeros((image_size, image_size), dtype=np.uint8)
    if label == 1:
        low = image_size // 4
        high = max(low + 1, (image_size * 55) // 100)
        y0 = int(rng.integers(low, high))
        x0 = int(rng.integers(low, high))
        span_min = max(4, (image_size * 14) // 100)
        span_max = max(span_min + 1, (image_size * 26) // 100)
        dy_len = int(rng.integers(span_min, span_max))
        dx_len = int(rng.integers(span_min, span_max))
        dx_sign = 1 if int(rng.integers(0, 2)) == 0 else -1
        y1 = min(image_size - 2, max(1, y0 + dy_len))
        x1 = min(image_size - 2, max(1, x0 + dx_sign * dx_len))

        scratch_radius = 1 if image_size >= 128 else 0
        _draw_bresenham_line(mask, y0, x0, y1, x1, radius=scratch_radius)
        scratch_bool = mask > 0
        base[scratch_bool, 0] = 80
        base[scratch_bool, 1] = 72
        base[scratch_bool, 2] = 66

    rgb = np.clip(base, 0, 255).astype(np.uint8)
    return rgb, mask


def generate_sample_arrays(
    category: str,
    split: str,
    index: int,
    label: int,
    seed: int = 42,
    image_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Generate deterministic `(rgb_uint8_hwc, mask_uint8_hw, defect_type)` arrays."""
    _validate_sample_args(category, split, index, label, seed, image_size)
    sample_seed = _derive_sample_seed(seed, category, split, index, label)
    rng = np.random.Generator(np.random.PCG64(sample_seed))

    if category == "pcb_micro":
        rgb, mask = _generate_pcb_micro(rng, label, image_size)
    elif category == "metal_nut":
        rgb, mask = _generate_metal_nut(rng, label, image_size)
    else:
        rgb, mask = _generate_tile_surface(rng, label, image_size)

    defect_type = "normal" if label == 0 else _DEFECT_TYPES[category]
    return rgb, mask, defect_type


def generate_fixtures(
    output_dir: Path,
    seed: int = 42,
    image_size: int = 256,
    *,
    write_images: bool = True,
) -> FixtureManifest:
    """Generate the 48-sample deterministic fixture suite and write `manifest.json`."""
    _validate_sample_args(CATEGORIES[0], SPLITS[0], 0, 0, seed, image_size)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if write_images:
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    samples: list[FixtureSample] = []
    for category in CATEGORIES:
        for split in SPLITS:
            for index, label in _SPLIT_SCHEDULE[split]:
                sample_id = f"{category}_{split}_{index:02d}"
                image_relpath = f"images/{sample_id}.png"
                mask_relpath = f"masks/{sample_id}.png"

                rgb, mask, defect_type = generate_sample_arrays(
                    category=category,
                    split=split,
                    index=index,
                    label=label,
                    seed=seed,
                    image_size=image_size,
                )
                if write_images:
                    Image.fromarray(rgb, mode="RGB").save(out_dir / image_relpath, format="PNG")
                    Image.fromarray(mask, mode="L").save(out_dir / mask_relpath, format="PNG")

                samples.append(
                    FixtureSample(
                        sample_id=sample_id,
                        category=category,
                        split=split,
                        label=label,
                        defect_type=defect_type,
                        image_relpath=image_relpath,
                        mask_relpath=mask_relpath,
                        width=image_size,
                        height=image_size,
                        defect_pixel_count=int(np.count_nonzero(mask)),
                        image_array_sha256=array_sha256(rgb),
                        mask_array_sha256=array_sha256(mask),
                    )
                )

    manifest = FixtureManifest(
        schema_version=SCHEMA_VERSION,
        seed=seed,
        image_size=image_size,
        samples=tuple(samples),
    )
    manifest_file = out_dir / "manifest.json"
    with manifest_file.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(manifest.model_dump_json(indent=2))
        handle.write("\n")
    return manifest


def _parse_sample_index(sample: FixtureSample) -> int:
    """Extract the non-negative sample index from `<category>_<split>_<index>`."""
    prefix = f"{sample.category}_{sample.split}_"
    if not sample.sample_id.startswith(prefix):
        raise ValueError(
            f"Malformed sample_id {sample.sample_id!r}; expected prefix {prefix!r}"
        )
    suffix = sample.sample_id[len(prefix) :]
    if not suffix.isdigit():
        raise ValueError(
            f"Malformed sample_id {sample.sample_id!r}; expected numeric index suffix"
        )
    return int(suffix)


def _resolve_safe_path(base_dir: Path, relpath: str) -> Path:
    """Resolve a manifest-relative path while preventing directory traversal."""
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / relpath).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError(f"Path {relpath!r} escapes fixture root {resolved_base}") from exc
    return candidate


def _verify_disk_pngs(
    sample: FixtureSample,
    base_dir: Path,
    *,
    require_images: bool,
) -> None:
    """Verify on-disk image and mask PNGs when present or explicitly required."""
    img_path = _resolve_safe_path(base_dir, sample.image_relpath)
    mask_path = _resolve_safe_path(base_dir, sample.mask_relpath)
    img_exists = img_path.is_file()
    mask_exists = mask_path.is_file()

    if not img_exists and not mask_exists:
        if require_images:
            raise ValueError(
                f"Missing required fixture PNGs for {sample.sample_id}: "
                f"{sample.image_relpath}, {sample.mask_relpath}"
            )
        return
    if not img_exists or not mask_exists:
        raise ValueError(
            f"Incomplete fixture PNG pair for {sample.sample_id}: "
            f"image_exists={img_exists}, mask_exists={mask_exists}"
        )

    with Image.open(img_path) as img_file:
        if img_file.size != (sample.width, sample.height):
            raise ValueError(
                f"disk image dimensions mismatch for {sample.sample_id}: "
                f"expected {(sample.width, sample.height)}, got {img_file.size}"
            )
        disk_rgb = np.asarray(img_file.convert("RGB"), dtype=np.uint8)
    if array_sha256(disk_rgb) != sample.image_array_sha256:
        raise ValueError(
            f"disk image array_sha256 mismatch for {sample.sample_id}"
        )

    with Image.open(mask_path) as mask_file:
        if mask_file.size != (sample.width, sample.height):
            raise ValueError(
                f"disk mask dimensions mismatch for {sample.sample_id}: "
                f"expected {(sample.width, sample.height)}, got {mask_file.size}"
            )
        disk_mask = np.asarray(mask_file.convert("L"), dtype=np.uint8)
    if not set(np.unique(disk_mask).tolist()).issubset({0, 255}):
        raise ValueError(
            f"disk mask for {sample.sample_id} is not strictly binary {{0, 255}}"
        )
    if array_sha256(disk_mask) != sample.mask_array_sha256:
        raise ValueError(
            f"disk mask array_sha256 mismatch for {sample.sample_id}"
        )


def verify_fixture_manifest(
    manifest_path: Path,
    root_dir: Path | None = None,
    *,
    require_images: bool = False,
) -> FixtureManifest:
    """Validate manifest schema, completeness, deterministic hashes, and optional disk PNGs."""
    m_path = Path(manifest_path)
    manifest = FixtureManifest.model_validate_json(m_path.read_text(encoding="utf-8"))

    if manifest.schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported manifest schema_version {manifest.schema_version!r}; "
            f"expected {SCHEMA_VERSION!r}"
        )

    base_dir = Path(root_dir) if root_dir is not None else m_path.parent
    seen_ids: set[str] = set()
    seen_image_hashes: set[str] = set()
    seen_specs: set[tuple[str, str, int, int]] = set()

    for sample in manifest.samples:
        if sample.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id in manifest: {sample.sample_id!r}")
        seen_ids.add(sample.sample_id)

        if sample.image_array_sha256 in seen_image_hashes:
            raise ValueError(
                f"Duplicate image_array_sha256 in manifest for {sample.sample_id!r}"
            )
        seen_image_hashes.add(sample.image_array_sha256)

        if sample.width != manifest.image_size or sample.height != manifest.image_size:
            raise ValueError(
                f"Sample {sample.sample_id} dimensions {(sample.width, sample.height)} "
                f"do not match manifest image_size={manifest.image_size}"
            )

        index = _parse_sample_index(sample)
        seen_specs.add((sample.category, sample.split, index, sample.label))

        rgb, mask, defect_type = generate_sample_arrays(
            category=sample.category,
            split=sample.split,
            index=index,
            label=sample.label,
            seed=manifest.seed,
            image_size=manifest.image_size,
        )

        if defect_type != sample.defect_type:
            raise ValueError(
                f"defect_type mismatch for {sample.sample_id}: "
                f"expected {sample.defect_type!r}, regenerated {defect_type!r}"
            )
        regen_defect_pixels = int(np.count_nonzero(mask))
        if regen_defect_pixels != sample.defect_pixel_count:
            raise ValueError(
                f"defect_pixel_count mismatch for {sample.sample_id}: "
                f"manifest={sample.defect_pixel_count}, regenerated={regen_defect_pixels}"
            )
        if array_sha256(rgb) != sample.image_array_sha256:
            raise ValueError(
                f"image_array_sha256 mismatch for {sample.sample_id}"
            )
        if array_sha256(mask) != sample.mask_array_sha256:
            raise ValueError(
                f"mask_array_sha256 mismatch for {sample.sample_id}"
            )

        _verify_disk_pngs(sample, base_dir, require_images=require_images)

    missing_specs = _EXPECTED_SAMPLE_SPECS - seen_specs
    extra_specs = seen_specs - _EXPECTED_SAMPLE_SPECS
    if missing_specs or extra_specs:
        raise ValueError(
            f"Manifest sample set mismatch: expected {len(_EXPECTED_SAMPLE_SPECS)} entries, "
            f"got {len(manifest.samples)} "
            f"(missing={len(missing_specs)}, extra={len(extra_specs)})"
        )

    return manifest
