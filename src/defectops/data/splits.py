"""Anti-leakage dataset splitting and perceptual near-duplicate verification."""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from defectops.data.fixtures import (
    CATEGORIES,
    MIN_IMAGE_SIZE,
    SPLITS,
    array_sha256,
    generate_sample_arrays,
)

SCHEMA_VERSION: str = "1.0"
VALID_SPLITS: tuple[str, ...] = ("train", "cal", "val", "test")
SplitName = Literal["train", "cal", "val", "test"]

_EVAL_SPLITS: tuple[SplitName, ...] = ("cal", "val", "test")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX16_LOWER_RE = re.compile(r"^[0-9a-f]{16}$")
_HEX16_ANY_RE = re.compile(r"^[0-9a-fA-F]{16}$")

_FIXTURE_SPLIT_SCHEDULE: dict[SplitName, tuple[tuple[int, int], ...]] = {
    "train": ((0, 0), (1, 0), (2, 0), (3, 0)),
    "cal": ((0, 0), (1, 0), (2, 1), (3, 1)),
    "val": ((0, 0), (1, 0), (2, 1), (3, 1)),
    "test": ((0, 0), (1, 0), (2, 1), (3, 1)),
}


class DataLeakageError(ValueError):
    """Raised when a split violates sample, specimen, SHA-256, or dHash isolation."""


def _validate_non_bool_int(
    value: int,
    name: str,
    *,
    min_value: int = 0,
    max_value: int | None = None,
) -> int:
    """Validate an integer parameter, explicitly rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return value


def _validate_max_hamming(max_hamming: int | None) -> int | None:
    """Validate optional perceptual Hamming threshold in [0, 64]."""
    if max_hamming is None:
        return None
    return _validate_non_bool_int(max_hamming, "max_hamming", min_value=0, max_value=64)


def _normalize_posix_path(value: str, name: str) -> str:
    """Normalize a relative path or identifier to POSIX separators and reject blanks."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.replace("\\", "/")


class SampleRecord(BaseModel):
    """Immutable metadata and content fingerprints for a single dataset sample."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    category: str = Field(min_length=1)
    label: int
    defect_type: str = Field(min_length=1)
    specimen_id: str = Field(default="", min_length=1)
    image_path: str = Field(min_length=1)
    mask_path: str | None = None
    image_sha256: str
    dhash64: str

    @model_validator(mode="before")
    @classmethod
    def _default_specimen_id(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            payload = dict(data)
            if payload.get("specimen_id") is None and "sample_id" in payload:
                payload["specimen_id"] = payload["sample_id"]
            return payload
        return data

    @field_validator("sample_id", "dataset", "category", "defect_type", "specimen_id")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("String field must not be blank")
        return value

    @field_validator("label", mode="before")
    @classmethod
    def _validate_label(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
            raise ValueError(f"label must be integer 0 or 1, got {value!r}")
        return value

    @field_validator("image_path")
    @classmethod
    def _validate_image_path(cls, value: str) -> str:
        return _normalize_posix_path(value, "image_path")

    @field_validator("mask_path")
    @classmethod
    def _validate_mask_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _normalize_posix_path(value, "mask_path")

    @field_validator("image_sha256")
    @classmethod
    def _validate_image_sha256(cls, value: str) -> str:
        if not _HEX64_RE.fullmatch(value):
            raise ValueError(f"image_sha256 must be 64 lowercase hex chars, got {value!r}")
        return value

    @field_validator("dhash64")
    @classmethod
    def _validate_dhash64(cls, value: str) -> str:
        if not _HEX16_LOWER_RE.fullmatch(value):
            raise ValueError(f"dhash64 must be 16 lowercase hex chars, got {value!r}")
        return value


class SplitAssignment(BaseModel):
    """Immutable mapping of a SampleRecord to a dataset split."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record: SampleRecord
    split: SplitName


class SplitRatios(BaseModel):
    """Validated split allocation ratios for normal and defective specimen groups."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    train_normal_ratio: float = 0.50
    cal_ratio: float = 0.20
    val_ratio: float = 0.30
    test_ratio: float = 0.50

    @field_validator("train_normal_ratio")
    @classmethod
    def _validate_train_ratio(cls, value: float) -> float:
        if not math.isfinite(value) or not (0.0 < value < 1.0):
            raise ValueError(f"train_normal_ratio must be in (0, 1), got {value!r}")
        return float(value)

    @field_validator("cal_ratio", "val_ratio", "test_ratio")
    @classmethod
    def _validate_eval_ratio(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"Evaluation split ratio must be > 0, got {value!r}")
        return float(value)

    @model_validator(mode="after")
    def _validate_eval_sum(self) -> SplitRatios:
        total = self.cal_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"cal_ratio + val_ratio + test_ratio must equal 1.0 within 1e-6, got {total!r}"
            )
        return self


class SplitManifest(BaseModel):
    """Immutable manifest recording split assignments and per-category counts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = SCHEMA_VERSION
    seed: int
    max_hamming: int | None = 4
    assignments: tuple[SplitAssignment, ...]
    category_counts: dict[str, dict[str, dict[str, int]]]

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, value: Any) -> int:
        return _validate_non_bool_int(value, "seed", min_value=0)

    @field_validator("max_hamming", mode="before")
    @classmethod
    def _validate_manifest_hamming(cls, value: Any) -> int | None:
        return _validate_max_hamming(value)


def compute_dhash64(rgb: np.ndarray) -> str:
    """Compute a deterministic 64-bit perceptual difference hash as 16 lowercase hex chars."""
    if not isinstance(rgb, np.ndarray):
        raise ValueError(f"rgb must be a numpy.ndarray, got {type(rgb).__name__}")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
        raise ValueError(f"rgb must have shape (H, W, 3) with H, W > 0, got {rgb.shape}")
    if rgb.dtype != np.uint8:
        raise ValueError(f"rgb must have dtype uint8, got {rgb.dtype}")

    resized = (
        Image.fromarray(rgb, mode="RGB")
        .convert("L")
        .resize((9, 8), resample=Image.Resampling.BILINEAR)
    )
    gray = np.asarray(resized, dtype=np.uint8)
    bits = (gray[:, 1:] > gray[:, :-1]).reshape(-1).astype(np.uint8)
    return np.packbits(bits, bitorder="big").tobytes().hex()


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Compute bit Hamming distance between two 16-char hexadecimal dHash strings."""
    if not isinstance(hash_a, str) or not _HEX16_ANY_RE.fullmatch(hash_a):
        raise ValueError(f"hash_a must be a 16-char hex string, got {hash_a!r}")
    if not isinstance(hash_b, str) or not _HEX16_ANY_RE.fullmatch(hash_b):
        raise ValueError(f"hash_b must be a 16-char hex string, got {hash_b!r}")
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def verify_no_leakage(
    assignments: Sequence[SplitAssignment],
    *,
    max_hamming: int | None = 4,
) -> None:
    """Enforce sample, train-normal, specimen-group, SHA-256, and dHash isolation invariants."""
    threshold = _validate_max_hamming(max_hamming)

    seen_ids: dict[str, SplitName] = {}
    seen_specimens: dict[tuple[str, str], tuple[str, SplitName]] = {}
    seen_shas: dict[str, tuple[str, SplitName]] = {}

    for item in assignments:
        rec = item.record
        split = item.split

        if rec.sample_id in seen_ids:
            prev_split = seen_ids[rec.sample_id]
            raise DataLeakageError(
                f"Duplicate sample_id {rec.sample_id!r} across splits {prev_split!r} and {split!r}"
            )
        seen_ids[rec.sample_id] = split

        if split == "train" and rec.label != 0:
            raise DataLeakageError(
                f"Train-only-normal violation: sample {rec.sample_id!r} with label={rec.label} "
                f"assigned to 'train'"
            )

        specimen_key = (rec.category, rec.specimen_id)
        if specimen_key in seen_specimens:
            prev_id, prev_split = seen_specimens[specimen_key]
            if prev_split != split:
                raise DataLeakageError(
                    f"Specimen group leakage for ({rec.category!r}, {rec.specimen_id!r}): "
                    f"{prev_id!r} ({prev_split}) vs {rec.sample_id!r} ({split})"
                )
        else:
            seen_specimens[specimen_key] = (rec.sample_id, split)

        if rec.image_sha256 in seen_shas:
            prev_id, prev_split = seen_shas[rec.image_sha256]
            if prev_split != split:
                raise DataLeakageError(
                    f"Exact SHA-256 leakage ({rec.image_sha256}): "
                    f"{prev_id!r} ({prev_split}) vs {rec.sample_id!r} ({split})"
                )
        else:
            seen_shas[rec.image_sha256] = (rec.sample_id, split)

    if threshold is None:
        return

    parsed = [(int(a.record.dhash64, 16), a.record.sample_id, a.split) for a in assignments]
    for idx, (hash_a, id_a, split_a) in enumerate(parsed):
        for hash_b, id_b, split_b in parsed[idx + 1 :]:
            if split_a == split_b:
                continue
            dist = (hash_a ^ hash_b).bit_count()
            if dist <= threshold:
                raise DataLeakageError(
                    f"Cross-split perceptual dHash leakage (distance={dist} <= {threshold}): "
                    f"{id_a!r} ({split_a}) vs {id_b!r} ({split_b})"
                )


def _deterministic_group_key(seed: int, category: str, specimen_id: str) -> bytes:
    """Compute a cross-platform SHA-256 sort key for deterministic group ordering."""
    payload = f"{seed}:{category}:{specimen_id}".encode()
    return hashlib.sha256(payload).digest()


def _apportion_eval_counts(
    total: int,
    weights: tuple[float, float, float],
    *,
    min_per_bucket: int = 0,
) -> tuple[int, int, int]:
    """Apportion `total` groups across (cal, val, test) matching weights and floor."""
    if total == 0:
        return (0, 0, 0)

    if total < 3 * min_per_bucket:
        min_per_bucket = 0

    targets = [total * w for w in weights]
    counts = [max(min_per_bucket, int(math.floor(t))) for t in targets]

    while sum(counts) > total:
        # Reduce the bucket furthest above its target without violating min_per_bucket.
        candidates = [i for i in range(3) if counts[i] > min_per_bucket]
        victim = max(candidates, key=lambda i: (counts[i] - targets[i], -i))
        counts[victim] -= 1

    while sum(counts) < total:
        # Increment the bucket with largest remainder; break ties toward test -> val -> cal.
        winner = max(range(3), key=lambda i: (targets[i] - counts[i], i))
        counts[winner] += 1

    return (counts[0], counts[1], counts[2])


def _allocate_normal_groups(
    n_norm: int,
    ratios: SplitRatios,
) -> dict[SplitName, int]:
    """Allocate normal-only specimen group counts across all four splits."""
    if n_norm == 0:
        return {"train": 0, "cal": 0, "val": 0, "test": 0}
    if n_norm == 1:
        return {"train": 1, "cal": 0, "val": 0, "test": 0}
    if n_norm < 4:
        n_train = 1
        cal_n, val_n, test_n = _apportion_eval_counts(
            n_norm - n_train,
            (ratios.cal_ratio, ratios.val_ratio, ratios.test_ratio),
            min_per_bucket=0,
        )
        return {"train": n_train, "cal": cal_n, "val": val_n, "test": test_n}

    n_train = round(n_norm * ratios.train_normal_ratio)
    n_train = max(1, min(n_norm - 3, n_train))
    cal_n, val_n, test_n = _apportion_eval_counts(
        n_norm - n_train,
        (ratios.cal_ratio, ratios.val_ratio, ratios.test_ratio),
        min_per_bucket=1,
    )
    return {"train": n_train, "cal": cal_n, "val": val_n, "test": test_n}


def _allocate_defect_groups(
    n_def: int,
    ratios: SplitRatios,
) -> dict[SplitName, int]:
    """Allocate defective specimen group counts across (cal, val, test), never train."""
    min_bucket = 1 if n_def >= 3 else 0
    cal_d, val_d, test_d = _apportion_eval_counts(
        n_def,
        (ratios.cal_ratio, ratios.val_ratio, ratios.test_ratio),
        min_per_bucket=min_bucket,
    )
    return {"train": 0, "cal": cal_d, "val": val_d, "test": test_d}


def _compute_category_counts(
    assignments: Sequence[SplitAssignment],
) -> dict[str, dict[str, dict[str, int]]]:
    """Build nested `category -> split -> {'normal', 'defect', 'total'}` summary."""
    categories = sorted({a.record.category for a in assignments})
    counts: dict[str, dict[str, dict[str, int]]] = {
        cat: {split: {"normal": 0, "defect": 0, "total": 0} for split in VALID_SPLITS}
        for cat in categories
    }
    for item in assignments:
        bucket = counts[item.record.category][item.split]
        if item.record.label == 0:
            bucket["normal"] += 1
        else:
            bucket["defect"] += 1
        bucket["total"] += 1
    return counts


def build_splits(
    records: Sequence[SampleRecord],
    *,
    seed: int = 42,
    ratios: SplitRatios | None = None,
    max_hamming: int | None = 4,
) -> SplitManifest:
    """Deterministically partition records into train/cal/val/test without leakage."""
    _validate_non_bool_int(seed, "seed", min_value=0)
    threshold = _validate_max_hamming(max_hamming)
    resolved_ratios = ratios if ratios is not None else SplitRatios()

    seen_ids: set[str] = set()
    grouped: dict[str, dict[str, list[SampleRecord]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        if rec.sample_id in seen_ids:
            raise DataLeakageError(f"Duplicate sample_id {rec.sample_id!r} in input records")
        seen_ids.add(rec.sample_id)
        grouped[rec.category][rec.specimen_id].append(rec)

    assignments: list[SplitAssignment] = []
    for category in sorted(grouped.keys()):
        normal_groups: list[tuple[str, list[SampleRecord]]] = []
        defect_groups: list[tuple[str, list[SampleRecord]]] = []

        for specimen_id, group_recs in grouped[category].items():
            ordered_recs = sorted(group_recs, key=lambda r: r.sample_id)
            if any(r.label != 0 for r in ordered_recs):
                defect_groups.append((specimen_id, ordered_recs))
            else:
                normal_groups.append((specimen_id, ordered_recs))

        normal_groups.sort(key=lambda item: _deterministic_group_key(seed, category, item[0]))
        defect_groups.sort(key=lambda item: _deterministic_group_key(seed, category, item[0]))

        norm_counts = _allocate_normal_groups(len(normal_groups), resolved_ratios)
        def_counts = _allocate_defect_groups(len(defect_groups), resolved_ratios)

        cursor = 0
        for split in VALID_SPLITS:
            split_name: SplitName = split  # type: ignore[assignment]
            count = norm_counts[split_name]
            for _, group_recs in normal_groups[cursor : cursor + count]:
                for rec in group_recs:
                    assignments.append(SplitAssignment(record=rec, split=split_name))
            cursor += count

        cursor = 0
        for split_name in _EVAL_SPLITS:
            count = def_counts[split_name]
            for _, group_recs in defect_groups[cursor : cursor + count]:
                for rec in group_recs:
                    assignments.append(SplitAssignment(record=rec, split=split_name))
            cursor += count

    verify_no_leakage(assignments, max_hamming=threshold)
    category_counts = _compute_category_counts(assignments)

    return SplitManifest(
        schema_version=SCHEMA_VERSION,
        seed=seed,
        max_hamming=threshold,
        assignments=tuple(assignments),
        category_counts=category_counts,
    )


def build_splits_from_fixtures(
    seed: int = 42,
    image_size: int = 256,
    max_hamming: int | None = None,
) -> SplitManifest:
    """Generate the 48 deterministic fixture samples and return a verified SplitManifest."""
    _validate_non_bool_int(seed, "seed", min_value=0)
    _validate_non_bool_int(image_size, "image_size", min_value=MIN_IMAGE_SIZE)
    threshold = _validate_max_hamming(max_hamming)

    assignments: list[SplitAssignment] = []
    for category in CATEGORIES:
        for split in SPLITS:
            split_name: SplitName = split  # type: ignore[assignment]
            for index, label in _FIXTURE_SPLIT_SCHEDULE[split_name]:
                sample_id = f"{category}_{split}_{index:02d}"
                rgb, _, defect_type = generate_sample_arrays(
                    category=category,
                    split=split,
                    index=index,
                    label=label,
                    seed=seed,
                    image_size=image_size,
                )
                record = SampleRecord(
                    sample_id=sample_id,
                    dataset="fixtures",
                    category=category,
                    label=label,
                    defect_type=defect_type,
                    specimen_id=sample_id,
                    image_path=f"images/{sample_id}.png",
                    mask_path=f"masks/{sample_id}.png",
                    image_sha256=array_sha256(rgb),
                    dhash64=compute_dhash64(rgb),
                )
                assignments.append(SplitAssignment(record=record, split=split_name))

    verify_no_leakage(assignments, max_hamming=threshold)
    category_counts = _compute_category_counts(assignments)

    return SplitManifest(
        schema_version=SCHEMA_VERSION,
        seed=seed,
        max_hamming=threshold,
        assignments=tuple(assignments),
        category_counts=category_counts,
    )


def save_split_manifest(manifest: SplitManifest, path: Path) -> Path:
    """Persist a SplitManifest as deterministic formatted JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(manifest.model_dump_json(indent=2))
        handle.write("\n")
    return out_path


def load_split_manifest(path: Path) -> SplitManifest:
    """Load and schema-validate a SplitManifest from JSON."""
    in_path = Path(path)
    manifest = SplitManifest.model_validate_json(in_path.read_text(encoding="utf-8"))
    if manifest.schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported split manifest schema_version {manifest.schema_version!r}; "
            f"expected {SCHEMA_VERSION!r}"
        )
    return manifest
