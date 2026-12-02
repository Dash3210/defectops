"""Tests for deterministic synthetic defect fixture generation and manifest verification."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from defectops.data.fixtures import (
    CATEGORIES,
    SPLITS,
    FixtureManifest,
    FixtureSample,
    array_sha256,
    generate_fixtures,
    generate_sample_arrays,
    verify_fixture_manifest,
)

MANIFEST_PATH = Path(__file__).resolve().parent / "fixtures" / "manifest.json"


def test_fixture_manifest_integrity() -> None:
    """Committed manifest.json regenerates deterministically with exact split invariants."""
    manifest = verify_fixture_manifest(MANIFEST_PATH)

    assert isinstance(manifest, FixtureManifest)
    assert manifest.schema_version == "1.0"
    assert manifest.image_size == 256
    assert len(manifest.samples) == 48

    sample_ids = [sample.sample_id for sample in manifest.samples]
    image_hashes = [sample.image_array_sha256 for sample in manifest.samples]
    assert len(set(sample_ids)) == 48
    assert len(set(image_hashes)) == 48

    for category in CATEGORIES:
        cat_samples = [s for s in manifest.samples if s.category == category]
        assert len(cat_samples) == 16

        train_samples = [s for s in cat_samples if s.split == "train"]
        assert len(train_samples) == 4
        assert all(s.label == 0 for s in train_samples)
        assert all(s.defect_type == "normal" for s in train_samples)
        assert all(s.defect_pixel_count == 0 for s in train_samples)

        for split in ("cal", "val", "test"):
            split_samples = [s for s in cat_samples if s.split == split]
            assert len(split_samples) == 4
            normal_count = sum(1 for s in split_samples if s.label == 0)
            defect_count = sum(1 for s in split_samples if s.label == 1)
            assert normal_count == 2
            assert defect_count == 2

    pcb_defects = [
        s for s in manifest.samples if s.category == "pcb_micro" and s.label == 1
    ]
    assert len(pcb_defects) == 6
    for sample in pcb_defects:
        assert 6 <= sample.defect_pixel_count <= 40


def test_fixture_models_are_frozen_and_forbid_extra_fields() -> None:
    """FixtureSample and FixtureManifest enforce immutability and strict schemas."""
    sample = FixtureSample(
        sample_id="pcb_micro_train_00",
        category="pcb_micro",
        split="train",
        label=0,
        defect_type="normal",
        image_relpath="images/pcb_micro_train_00.png",
        mask_relpath="masks/pcb_micro_train_00.png",
        width=64,
        height=64,
        defect_pixel_count=0,
        image_array_sha256="a" * 64,
        mask_array_sha256="b" * 64,
    )
    with pytest.raises(ValidationError):
        sample.__setattr__("label", 1)

    with pytest.raises(ValidationError):
        FixtureSample.model_validate({**sample.model_dump(), "unexpected_field": True})

    manifest = FixtureManifest(
        schema_version="1.0",
        seed=42,
        image_size=64,
        samples=(sample,),
    )
    with pytest.raises(ValidationError):
        manifest.__setattr__("seed", 99)


def test_generate_sample_arrays_determinism_and_seed_sensitivity() -> None:
    """Identical arguments yield identical arrays; changing seed changes output."""
    rgb_a, mask_a, defect_a = generate_sample_arrays(
        "pcb_micro", "test", 2, 1, seed=42, image_size=128
    )
    rgb_b, mask_b, defect_b = generate_sample_arrays(
        "pcb_micro", "test", 2, 1, seed=42, image_size=128
    )
    assert defect_a == defect_b == "solder_bridge"
    assert np.array_equal(rgb_a, rgb_b)
    assert np.array_equal(mask_a, mask_b)
    assert array_sha256(rgb_a) == array_sha256(rgb_b)
    assert array_sha256(mask_a) == array_sha256(mask_b)

    rgb_other_seed, _, _ = generate_sample_arrays(
        "pcb_micro", "test", 2, 1, seed=99, image_size=128
    )
    assert array_sha256(rgb_a) != array_sha256(rgb_other_seed)

    rgb_other_split, _, _ = generate_sample_arrays(
        "pcb_micro", "val", 2, 1, seed=42, image_size=128
    )
    assert array_sha256(rgb_a) != array_sha256(rgb_other_split)


def test_generate_sample_arrays_does_not_mutate_global_numpy_rng() -> None:
    """Generator uses local PCG64 RNG and never reads or mutates global np.random."""
    np.random.seed(2026)
    expected_next = np.random.random(5)

    np.random.seed(2026)
    state_before = np.random.get_state()
    for category in CATEGORIES:
        for label in (0, 1):
            generate_sample_arrays(category, "test", 2, label, seed=42, image_size=64)
    state_after = np.random.get_state()

    assert isinstance(state_before, tuple)
    assert isinstance(state_after, tuple)
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]
    assert np.array_equal(np.random.random(5), expected_next)


@pytest.mark.parametrize("category", CATEGORIES)
@pytest.mark.parametrize("label", [0, 1])
@pytest.mark.parametrize("image_size", [64, 128, 256])
def test_generate_sample_arrays_mask_binary_and_defect_properties(
    category: str,
    label: int,
    image_size: int,
) -> None:
    """Generated arrays match exact shapes, uint8 dtype, and binary {0, 255} mask rules."""
    rgb, mask, defect_type = generate_sample_arrays(
        category, "test", 2, label, seed=42, image_size=image_size
    )

    assert rgb.shape == (image_size, image_size, 3)
    assert rgb.dtype == np.uint8
    assert mask.shape == (image_size, image_size)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask).tolist()).issubset({0, 255})

    pixel_count = int(np.count_nonzero(mask))
    if label == 0:
        assert pixel_count == 0
        assert defect_type == "normal"
    else:
        assert pixel_count > 0
        assert defect_type != "normal"
        if category == "pcb_micro" and image_size == 256:
            assert 6 <= pixel_count <= 40


def test_array_sha256_includes_shape_dtype_and_contiguous_bytes() -> None:
    """Canonical array hash distinguishes shape and dtype while ignoring stride layout."""
    base = np.arange(16, dtype=np.uint8)
    a = base.reshape(4, 4)
    b = base.reshape(2, 8)
    assert array_sha256(a) != array_sha256(b)

    c = a.astype(np.uint16)
    assert array_sha256(a) != array_sha256(c)

    transposed = a.T
    assert not transposed.flags["C_CONTIGUOUS"]
    assert array_sha256(transposed) == array_sha256(np.ascontiguousarray(transposed))


def test_generate_fixtures_writes_pngs_and_verifies_roundtrip(tmp_path: Path) -> None:
    """generate_fixtures writes PNGs + manifest and passes strict disk verification."""
    out_with_imgs = tmp_path / "with_images"
    manifest = generate_fixtures(out_with_imgs, seed=42, image_size=64, write_images=True)

    manifest_path = out_with_imgs / "manifest.json"
    assert manifest_path.is_file()
    assert len(manifest.samples) == 48

    for sample in manifest.samples:
        assert (out_with_imgs / sample.image_relpath).is_file()
        assert (out_with_imgs / sample.mask_relpath).is_file()

    verified = verify_fixture_manifest(manifest_path, require_images=True)
    assert verified == manifest

    out_manifest_only = tmp_path / "manifest_only"
    manifest_only = generate_fixtures(
        out_manifest_only, seed=42, image_size=64, write_images=False
    )
    assert (out_manifest_only / "manifest.json").is_file()
    assert not (out_manifest_only / "images").exists()
    assert not (out_manifest_only / "masks").exists()
    assert verify_fixture_manifest(out_manifest_only / "manifest.json") == manifest_only

    with pytest.raises(ValueError, match="Missing"):
        verify_fixture_manifest(out_manifest_only / "manifest.json", require_images=True)


def test_verify_fixture_manifest_detects_manifest_tampering(tmp_path: Path) -> None:
    """Corrupting a manifest hash or defect pixel count raises ValueError."""
    generate_fixtures(tmp_path, seed=42, image_size=64, write_images=False)
    manifest_path = tmp_path / "manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Corrupt image hash
    bad_img_hash = json.loads(json.dumps(raw))
    bad_img_hash["samples"][0]["image_array_sha256"] = "0" * 64
    p1 = tmp_path / "bad_img_hash.json"
    p1.write_text(json.dumps(bad_img_hash), encoding="utf-8")
    with pytest.raises(ValueError, match="image_array_sha256"):
        verify_fixture_manifest(p1)

    # Corrupt mask hash
    bad_mask_hash = json.loads(json.dumps(raw))
    bad_mask_hash["samples"][0]["mask_array_sha256"] = "f" * 64
    p2 = tmp_path / "bad_mask_hash.json"
    p2.write_text(json.dumps(bad_mask_hash), encoding="utf-8")
    with pytest.raises(ValueError, match="mask_array_sha256"):
        verify_fixture_manifest(p2)

    # Corrupt defect pixel count
    bad_count = json.loads(json.dumps(raw))
    bad_count["samples"][0]["defect_pixel_count"] = 999
    p3 = tmp_path / "bad_count.json"
    p3.write_text(json.dumps(bad_count), encoding="utf-8")
    with pytest.raises(ValueError, match="defect_pixel_count"):
        verify_fixture_manifest(p3)


def test_verify_fixture_manifest_detects_disk_png_tampering(tmp_path: Path) -> None:
    """Corrupting a written image or mask PNG on disk raises ValueError."""
    manifest = generate_fixtures(tmp_path, seed=42, image_size=64, write_images=True)
    manifest_path = tmp_path / "manifest.json"
    target = manifest.samples[0]

    # Corrupt image PNG pixel
    img_path = tmp_path / target.image_relpath
    original_img_bytes = img_path.read_bytes()
    with Image.open(img_path) as im:
        arr = np.asarray(im, dtype=np.uint8).copy()
    arr[0, 0, 0] = np.uint8((int(arr[0, 0, 0]) + 1) % 256)
    Image.fromarray(arr, mode="RGB").save(img_path, format="PNG")

    with pytest.raises(ValueError, match="disk image"):
        verify_fixture_manifest(manifest_path, require_images=True)

    # Restore image PNG and corrupt mask PNG with non-binary value
    img_path.write_bytes(original_img_bytes)
    mask_path = tmp_path / target.mask_relpath
    with Image.open(mask_path) as im:
        m_arr = np.asarray(im, dtype=np.uint8).copy()
    m_arr[0, 0] = 128
    Image.fromarray(m_arr, mode="L").save(mask_path, format="PNG")

    with pytest.raises(ValueError, match="binary"):
        verify_fixture_manifest(manifest_path, require_images=True)

    # Corrupt mask PNG with binary value mismatch (255 instead of 0)
    m_arr[0, 0] = 255
    Image.fromarray(m_arr, mode="L").save(mask_path, format="PNG")

    with pytest.raises(ValueError, match="disk mask"):
        verify_fixture_manifest(manifest_path, require_images=True)


@pytest.mark.parametrize(
    ("category", "split", "index", "label", "seed", "image_size"),
    [
        ("unknown_cat", "train", 0, 0, 42, 64),
        ("pcb_micro", "invalid_split", 0, 0, 42, 64),
        ("pcb_micro", "train", -1, 0, 42, 64),
        ("pcb_micro", "train", 0, 2, 42, 64),
        ("pcb_micro", "train", 0, -1, 42, 64),
        ("pcb_micro", "train", 0, True, 42, 64),
        ("pcb_micro", "train", 0, 0, -5, 64),
        ("pcb_micro", "train", 0, 0, 42, 0),
        ("pcb_micro", "train", 0, 0, 42, -32),
        ("pcb_micro", "train", 0, 0, 42, 16),
    ],
)
def test_generate_sample_arrays_invalid_inputs_raise_value_error(
    category: str,
    split: str,
    index: int,
    label: int,
    seed: int,
    image_size: int,
) -> None:
    """Invalid category, split, index, label, seed, or image_size raises ValueError."""
    with pytest.raises(ValueError):
        generate_sample_arrays(
            category=category,
            split=split,
            index=index,
            label=label,
            seed=seed,
            image_size=image_size,
        )


def test_verify_fixture_manifest_rejects_structural_and_path_errors(tmp_path: Path) -> None:
    """Manifest verification catches bad schema versions, duplicates, malformed IDs, and escapes."""
    manifest = generate_fixtures(tmp_path, seed=42, image_size=64, write_images=True)
    raw = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))

    # Wrong schema_version
    bad_ver = json.loads(json.dumps(raw))
    bad_ver["schema_version"] = "2.0"
    p_ver = tmp_path / "bad_ver.json"
    p_ver.write_text(json.dumps(bad_ver), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        verify_fixture_manifest(p_ver)

    # Duplicate sample_id
    dup_id = json.loads(json.dumps(raw))
    dup_id["samples"][1]["sample_id"] = dup_id["samples"][0]["sample_id"]
    p_dup_id = tmp_path / "dup_id.json"
    p_dup_id.write_text(json.dumps(dup_id), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        verify_fixture_manifest(p_dup_id)

    # Duplicate image hash
    dup_hash = json.loads(json.dumps(raw))
    dup_hash["samples"][1]["image_array_sha256"] = dup_hash["samples"][0]["image_array_sha256"]
    p_dup_hash = tmp_path / "dup_hash.json"
    p_dup_hash.write_text(json.dumps(dup_hash), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate image_array_sha256"):
        verify_fixture_manifest(p_dup_hash)

    # Malformed sample_id
    bad_id = json.loads(json.dumps(raw))
    bad_id["samples"][0]["sample_id"] = "wrong_prefix_00"
    p_bad_id = tmp_path / "bad_id.json"
    p_bad_id.write_text(json.dumps(bad_id), encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed sample_id"):
        verify_fixture_manifest(p_bad_id)

    # Path traversal escape
    escape = json.loads(json.dumps(raw))
    escape["samples"][0]["image_relpath"] = "../outside.png"
    p_escape = tmp_path / "escape.json"
    p_escape.write_text(json.dumps(escape), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes fixture root"):
        verify_fixture_manifest(p_escape)

    # Incomplete PNG pair on disk (mask removed while image still present)
    target = manifest.samples[0]
    (tmp_path / target.mask_relpath).unlink()
    with pytest.raises(ValueError, match="Incomplete fixture PNG pair"):
        verify_fixture_manifest(tmp_path / "manifest.json")


def test_fixture_manifest_integrity_without_simd_features() -> None:
    """Committed manifest passes verification with AVX512F/AVX2/FMA3 disabled."""
    env = dict(os.environ)
    env["NPY_DISABLE_CPU_FEATURES"] = "AVX512F,AVX2,FMA3"
    code = (
        "from pathlib import Path; "
        "from defectops.data.fixtures import verify_fixture_manifest; "
        f"m = verify_fixture_manifest(Path({str(MANIFEST_PATH)!r})); "
        "assert len(m.samples) == 48"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"SIMD-disabled verification failed:\n{proc.stderr}"


def test_verify_fixture_manifest_rejects_truncated_manifest(tmp_path: Path) -> None:
    """Truncated or empty manifests are rejected by verify_fixture_manifest."""
    generate_fixtures(tmp_path, seed=42, image_size=64, write_images=False)
    raw = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))

    truncated = json.loads(json.dumps(raw))
    truncated["samples"] = truncated["samples"][:-1]
    p_trunc = tmp_path / "truncated.json"
    p_trunc.write_text(json.dumps(truncated), encoding="utf-8")
    with pytest.raises(ValueError, match="sample set mismatch"):
        verify_fixture_manifest(p_trunc)

    empty = json.loads(json.dumps(raw))
    empty["samples"] = []
    p_empty = tmp_path / "empty.json"
    p_empty.write_text(json.dumps(empty), encoding="utf-8")
    with pytest.raises(ValueError, match="sample set mismatch"):
        verify_fixture_manifest(p_empty)


def test_generate_sample_arrays_invariants_across_sizes_and_seeds() -> None:
    """Pure-integer generators satisfy defect bounds across sizes 32..256 and 50 seeds."""
    for image_size in (32, 64, 128, 256):
        for category in CATEGORIES:
            rgb, mask, defect_type = generate_sample_arrays(
                category, "test", 2, 1, seed=42, image_size=image_size
            )
            assert rgb.shape == (image_size, image_size, 3)
            assert rgb.dtype == np.uint8
            assert mask.shape == (image_size, image_size)
            assert mask.dtype == np.uint8
            assert set(np.unique(mask).tolist()).issubset({0, 255})
            assert defect_type != "normal"
            count = int(np.count_nonzero(mask))
            assert count >= 1

    for seed in range(50):
        _, pcb_mask, _ = generate_sample_arrays(
            "pcb_micro", "test", 2, 1, seed=seed, image_size=256
        )
        pcb_count = int(np.count_nonzero(pcb_mask))
        assert 6 <= pcb_count <= 40

        _, nut_mask, _ = generate_sample_arrays(
            "metal_nut", "test", 2, 1, seed=seed, image_size=64
        )
        assert int(np.count_nonzero(nut_mask)) >= 1

        _, tile_mask, _ = generate_sample_arrays(
            "tile_surface", "test", 2, 1, seed=seed, image_size=64
        )
        assert int(np.count_nonzero(tile_mask)) >= 1


def test_public_constants_match_contract() -> None:
    """CATEGORIES and SPLITS expose exact immutable tuple contracts."""
    assert CATEGORIES == ("pcb_micro", "metal_nut", "tile_surface")
    assert SPLITS == ("train", "cal", "val", "test")
