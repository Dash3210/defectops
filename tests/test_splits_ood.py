"""Anti-leakage split verification and deterministic splitting tests."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from defectops.data.fixtures import CATEGORIES, array_sha256, generate_sample_arrays
from defectops.data.splits import (
    VALID_SPLITS,
    DataLeakageError,
    SampleRecord,
    SplitAssignment,
    SplitManifest,
    SplitName,
    SplitRatios,
    build_splits,
    build_splits_from_fixtures,
    compute_dhash64,
    hamming_distance,
    load_split_manifest,
    save_split_manifest,
    verify_no_leakage,
)


def _make_textured_rgb(seed: int, size: int = 128) -> np.ndarray:
    """Create a deterministic high-entropy textured RGB image with distinct 9x8 dHash."""
    rng = np.random.Generator(np.random.PCG64(seed))
    # Coarse 16x16 blocks ensure distinct macro-gradients for 9x8 dHash.
    blocks = rng.integers(15, 240, size=(16, 16, 3), dtype=np.uint8)
    upscaled = np.asarray(
        Image.fromarray(blocks, mode="RGB").resize(
            (size, size), resample=Image.Resampling.BILINEAR
        ),
        dtype=np.int16,
    )
    fine = rng.integers(-12, 13, size=(size, size, 3), dtype=np.int16)
    return np.clip(upscaled + fine, 0, 255).astype(np.uint8)


def _make_record(
    sample_id: str,
    rgb: np.ndarray,
    *,
    dataset: str = "mvtec_ad",
    category: str = "metal_nut",
    label: int = 0,
    defect_type: str | None = None,
    specimen_id: str | None = None,
) -> SampleRecord:
    """Construct a SampleRecord from an RGB image array."""
    resolved_defect = defect_type or ("normal" if label == 0 else "scratch")
    kwargs: dict[str, object] = {
        "sample_id": sample_id,
        "dataset": dataset,
        "category": category,
        "label": label,
        "defect_type": resolved_defect,
        "image_path": f"{category}/{sample_id}.png",
        "mask_path": None if label == 0 else f"{category}/masks/{sample_id}.png",
        "image_sha256": array_sha256(rgb),
        "dhash64": compute_dhash64(rgb),
    }
    if specimen_id is not None:
        kwargs["specimen_id"] = specimen_id
    return SampleRecord(**kwargs)  # type: ignore[arg-type]


def test_exact_sha_leakage_across_splits_fails_loudly() -> None:
    """Identical image_sha256 placed in train and test must raise DataLeakageError."""
    rgb = _make_textured_rgb(seed=101)
    rec_train = _make_record("s_train", rgb, specimen_id="spec_a")
    rec_test = _make_record("s_test", rgb, specimen_id="spec_b")

    assignments = [
        SplitAssignment(record=rec_train, split="train"),
        SplitAssignment(record=rec_test, split="test"),
    ]

    with pytest.raises(DataLeakageError, match="s_train") as exc_info:
        verify_no_leakage(assignments, max_hamming=None)

    message = str(exc_info.value)
    assert "s_test" in message
    assert "train" in message
    assert "test" in message


def test_perceptual_dhash_near_duplicate_leakage_fails_loudly() -> None:
    """JPEG re-encoding or brightness jitter across splits triggers DataLeakageError."""
    rgb, _, _ = generate_sample_arrays("pcb_micro", "train", 0, 0, seed=42, image_size=256)

    # 1. JPEG quality 70 re-encode -> different SHA-256, near-identical dHash.
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=70)
    buf.seek(0)
    jpeg_rgb = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)

    # 2. +/-2 brightness jitter -> different SHA-256, near-identical dHash.
    jitter_rgb = np.clip(rgb.astype(np.int16) + 2, 0, 255).astype(np.uint8)

    orig_sha = array_sha256(rgb)
    jpeg_sha = array_sha256(jpeg_rgb)
    jitter_sha = array_sha256(jitter_rgb)
    assert jpeg_sha != orig_sha
    assert jitter_sha != orig_sha

    orig_hash = compute_dhash64(rgb)
    jpeg_hash = compute_dhash64(jpeg_rgb)
    jitter_hash = compute_dhash64(jitter_rgb)
    assert hamming_distance(orig_hash, jpeg_hash) <= 4
    assert hamming_distance(orig_hash, jitter_hash) <= 4

    rec_orig = _make_record("pcb_orig", rgb, category="pcb_micro", specimen_id="spec_orig")
    rec_jpeg = _make_record("pcb_jpeg", jpeg_rgb, category="pcb_micro", specimen_id="spec_jpeg")
    rec_jitter = _make_record(
        "pcb_jitter", jitter_rgb, category="pcb_micro", specimen_id="spec_jitter"
    )

    with pytest.raises(DataLeakageError, match="pcb_orig") as exc_jpeg:
        verify_no_leakage(
            [
                SplitAssignment(record=rec_orig, split="train"),
                SplitAssignment(record=rec_jpeg, split="val"),
            ],
            max_hamming=4,
        )
    assert "pcb_jpeg" in str(exc_jpeg.value)
    assert "train" in str(exc_jpeg.value)
    assert "val" in str(exc_jpeg.value)

    with pytest.raises(DataLeakageError, match="pcb_jitter"):
        verify_no_leakage(
            [
                SplitAssignment(record=rec_orig, split="cal"),
                SplitAssignment(record=rec_jitter, split="test"),
            ],
            max_hamming=4,
        )


def test_specimen_group_leakage_fails_loudly() -> None:
    """Distinct images sharing (category, specimen_id) across val/test raise DataLeakageError."""
    rgb_a = _make_textured_rgb(seed=201)
    rgb_b = _make_textured_rgb(seed=202)
    assert hamming_distance(compute_dhash64(rgb_a), compute_dhash64(rgb_b)) > 4

    rec_a = _make_record("crop_1", rgb_a, specimen_id="part_42")
    rec_b = _make_record("crop_2", rgb_b, specimen_id="part_42")

    with pytest.raises(DataLeakageError, match="part_42") as exc_info:
        verify_no_leakage(
            [
                SplitAssignment(record=rec_a, split="val"),
                SplitAssignment(record=rec_b, split="test"),
            ],
            max_hamming=4,
        )
    assert "crop_1" in str(exc_info.value)
    assert "crop_2" in str(exc_info.value)

    # Duplicate sample_id anywhere is also rejected loudly.
    with pytest.raises(DataLeakageError, match="crop_1"):
        verify_no_leakage(
            [
                SplitAssignment(record=rec_a, split="val"),
                SplitAssignment(record=rec_a, split="val"),
            ],
            max_hamming=4,
        )


def test_defect_in_train_split_fails_loudly() -> None:
    """Any defective record (label != 0) assigned to train raises DataLeakageError."""
    rgb = _make_textured_rgb(seed=301)
    defective = _make_record("def_01", rgb, label=1, defect_type="crack")

    with pytest.raises(DataLeakageError, match="def_01") as exc_info:
        verify_no_leakage(
            [SplitAssignment(record=defective, split="train")],
            max_hamming=4,
        )
    assert "train" in str(exc_info.value)


def test_build_splits_deterministic_and_stratified() -> None:
    """build_splits is deterministic per seed, keeps specimens together, and avoids leakage."""
    records: list[SampleRecord] = []
    seed_counter = 1000
    for cat in ("metal_nut", "pcb_micro"):
        # 10 normal groups (one specimen has 2 views)
        for i in range(10):
            seed_counter += 1
            spec = f"{cat}_norm_spec_{i}"
            rgb = _make_textured_rgb(seed=seed_counter)
            records.append(
                _make_record(f"{cat}_norm_{i}_a", rgb, category=cat, label=0, specimen_id=spec)
            )
            if i == 0:
                seed_counter += 1
                rgb_view2 = _make_textured_rgb(seed=seed_counter)
                records.append(
                    _make_record(
                        f"{cat}_norm_{i}_b",
                        rgb_view2,
                        category=cat,
                        label=0,
                        specimen_id=spec,
                    )
                )
        # 6 defect groups (one specimen mixes normal + defect -> must NEVER enter train)
        for j in range(6):
            seed_counter += 1
            spec = f"{cat}_def_spec_{j}"
            rgb = _make_textured_rgb(seed=seed_counter)
            records.append(
                _make_record(f"{cat}_def_{j}", rgb, category=cat, label=1, specimen_id=spec)
            )
            if j == 0:
                seed_counter += 1
                rgb_norm_same_part = _make_textured_rgb(seed=seed_counter)
                records.append(
                    _make_record(
                        f"{cat}_def_{j}_normview",
                        rgb_norm_same_part,
                        category=cat,
                        label=0,
                        specimen_id=spec,
                    )
                )

    m1 = build_splits(records, seed=42, max_hamming=4)
    m2 = build_splits(list(reversed(records)), seed=42, max_hamming=4)
    m3 = build_splits(records, seed=99, max_hamming=4)

    assert m1 == m2
    assert [a.record.sample_id for a in m1.assignments] != [
        a.record.sample_id for a in m3.assignments
    ]

    verify_no_leakage(m1.assignments, max_hamming=4)

    for cat in ("metal_nut", "pcb_micro"):
        for split in VALID_SPLITS:
            assert m1.category_counts[cat][split]["total"] >= 1
        assert m1.category_counts[cat]["train"]["defect"] == 0
        for split in ("cal", "val", "test"):
            assert m1.category_counts[cat][split]["normal"] >= 1
            assert m1.category_counts[cat][split]["defect"] >= 1

    # Mixed specimen group must stay together outside train.
    for cat in ("metal_nut", "pcb_micro"):
        mixed_splits = {
            a.split
            for a in m1.assignments
            if a.record.category == cat and a.record.specimen_id == f"{cat}_def_spec_0"
        }
        assert len(mixed_splits) == 1
        assert "train" not in mixed_splits


def test_build_splits_from_fixtures_zero_leakage() -> None:
    """All 48 fixture samples produce a valid SplitManifest with exact category counts."""
    manifest = build_splits_from_fixtures(seed=42, image_size=256)

    assert isinstance(manifest, SplitManifest)
    assert manifest.schema_version == "1.0"
    assert manifest.seed == 42
    assert manifest.max_hamming is None
    assert len(manifest.assignments) == 48

    verify_no_leakage(manifest.assignments, max_hamming=None)

    assert set(manifest.category_counts.keys()) == set(CATEGORIES)
    for category in CATEGORIES:
        counts = manifest.category_counts[category]
        assert counts["train"] == {"normal": 4, "defect": 0, "total": 4}
        for split in ("cal", "val", "test"):
            assert counts[split] == {"normal": 2, "defect": 2, "total": 4}


def test_dhash64_and_hamming_invariants() -> None:
    """dhash64 and hamming_distance validate inputs and obey perceptual distance properties."""
    rgb = _make_textured_rgb(seed=777)
    h1 = compute_dhash64(rgb)
    h2 = compute_dhash64(rgb.copy())
    assert len(h1) == 16
    assert h1 == h1.lower()
    assert h1 == h2
    assert hamming_distance(h1, h2) == 0

    inverted = (255 - rgb).astype(np.uint8)
    h_inv = compute_dhash64(inverted)
    assert hamming_distance(h1, h_inv) >= 48

    # Invalid image shapes / dtypes
    with pytest.raises(ValueError):
        compute_dhash64(np.zeros((32, 32), dtype=np.uint8))
    with pytest.raises(ValueError):
        compute_dhash64(np.zeros((32, 32, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        compute_dhash64(np.zeros((32, 32, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        compute_dhash64(np.zeros((0, 32, 3), dtype=np.uint8))

    # Invalid hex hashes
    with pytest.raises(ValueError):
        hamming_distance("0" * 15, "0" * 16)
    with pytest.raises(ValueError):
        hamming_distance("z" * 16, "0" * 16)

    # Invalid max_hamming values
    with pytest.raises(ValueError):
        verify_no_leakage([], max_hamming=-1)
    with pytest.raises(ValueError):
        verify_no_leakage([], max_hamming=65)
    with pytest.raises(ValueError):
        verify_no_leakage([], max_hamming=True)


def test_sample_record_defaults_and_path_normalization() -> None:
    """SampleRecord defaults specimen_id to sample_id and normalizes POSIX paths."""
    rgb = _make_textured_rgb(seed=808)
    rec = SampleRecord(
        sample_id="nut_001",
        dataset="mvtec_ad",
        category="metal_nut",
        label=0,
        defect_type="normal",
        image_path="metal_nut\\train\\good\\001.png",
        mask_path="metal_nut\\masks\\001.png",
        image_sha256=array_sha256(rgb),
        dhash64=compute_dhash64(rgb),
    )
    assert rec.specimen_id == "nut_001"
    assert rec.image_path == "metal_nut/train/good/001.png"
    assert rec.mask_path == "metal_nut/masks/001.png"

    with pytest.raises(ValidationError):
        SampleRecord(
            sample_id="nut_bad",
            dataset="mvtec_ad",
            category="metal_nut",
            label=True,
            defect_type="normal",
            image_path="a.png",
            image_sha256=array_sha256(rgb),
            dhash64=compute_dhash64(rgb),
        )


def test_build_splits_rejects_near_duplicate_leakage_and_handles_edge_sizes(
    tmp_path: Path,
) -> None:
    """build_splits fails on cross-split near-duplicates and handles empty/small inputs."""
    empty_manifest = build_splits([], seed=42, max_hamming=4)
    assert empty_manifest.assignments == ()
    assert empty_manifest.category_counts == {}

    # Small normal/defect counts (4 normal, 3 defect) guarantee every split has >=1.
    small_records: list[SampleRecord] = []
    for i in range(4):
        rgb = _make_textured_rgb(seed=900 + i)
        small_records.append(_make_record(f"norm_{i}", rgb, label=0))
    for j in range(3):
        rgb = _make_textured_rgb(seed=950 + j)
        small_records.append(_make_record(f"def_{j}", rgb, label=1))

    small_manifest = build_splits(small_records, seed=7, max_hamming=4)
    counts = small_manifest.category_counts["metal_nut"]
    assert counts["train"]["normal"] == 1
    assert counts["train"]["defect"] == 0
    for split in ("cal", "val", "test"):
        assert counts[split]["normal"] == 1
        assert counts[split]["defect"] == 1

    # Inject near-duplicate records with distinct specimen_ids across splits.
    base_rgb, _, _ = generate_sample_arrays("pcb_micro", "train", 0, 0, seed=42, image_size=256)
    leak_records = [
        _make_record(
            f"dup_{k}",
            np.clip(base_rgb.astype(np.int16) + k, 0, 255).astype(np.uint8),
            category="pcb_micro",
            label=0,
            specimen_id=f"spec_{k}",
        )
        for k in range(4)
    ]
    with pytest.raises(DataLeakageError, match="dHash"):
        build_splits(leak_records, seed=42, max_hamming=4)

    # Unsupported manifest schema_version raises ValueError.
    bad_path = tmp_path / "bad_manifest.json"
    bad_payload = empty_manifest.model_copy(update={"schema_version": "9.9"})
    save_split_manifest(bad_payload, bad_path)
    with pytest.raises(ValueError, match="schema_version"):
        load_split_manifest(bad_path)


def test_save_and_load_split_manifest_roundtrip(tmp_path: Path) -> None:
    """SplitManifest round-trips losslessly through JSON and models are frozen/strict."""
    manifest = build_splits_from_fixtures(seed=42, image_size=64)
    out_path = tmp_path / "nested" / "split_manifest.json"
    saved_path = save_split_manifest(manifest, out_path)

    assert saved_path == out_path
    assert saved_path.is_file()

    loaded = load_split_manifest(saved_path)
    assert loaded == manifest

    # Frozen + extra="forbid" checks
    with pytest.raises(ValidationError):
        loaded.__setattr__("seed", 99)
    with pytest.raises(ValidationError):
        SplitRatios(cal_ratio=0.5, val_ratio=0.5, test_ratio=0.5)
    with pytest.raises(ValidationError):
        SplitRatios(train_normal_ratio=1.0)

    # SplitName typing smoke check
    split_val: SplitName = "train"
    assert split_val in VALID_SPLITS
