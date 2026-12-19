"""Tests for P1 CLI subcommands (fetch, split, ood-grid) and torch-free data exports."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from PIL import Image

from defectops.cli import main
from defectops.data import (
    ChecksumNotPinnedError,
    FetchResult,
    SplitManifest,
    file_sha256,
    load_split_manifest,
)


def _create_tar_gz(archive_path: Path, members: dict[str, bytes]) -> str:
    """Create a deterministic .tar.gz archive on disk and return its SHA-256 hex digest."""
    with tarfile.open(archive_path, mode="w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return file_sha256(archive_path)


def test_cli_fetch_unpinned_manifest_fails_closed(tmp_path: Path) -> None:
    manifest_path = tmp_path / "unpinned_manifest.json"
    manifest_payload = {
        "schema_version": "1.0",
        "datasets": [
            {
                "dataset": "unpinned_ds",
                "url": "https://example.invalid/unpinned_ds.tar.gz",
                "filename": "unpinned_ds.tar.gz",
                "sha256": None,
                "categories": ["pcb1"],
                "license": "CC BY 4.0",
                "homepage": "https://example.invalid",
                "notes": "Offline unpinned manifest for fail-closed CLI test",
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    with pytest.raises(ChecksumNotPinnedError):
        main(
            [
                "fetch",
                "--manifest",
                str(manifest_path),
                "--raw-dir",
                str(tmp_path / "raw"),
            ]
        )


def test_cli_fetch_local_mock_manifest_json_and_human(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_name = "mock_pcb.tar.gz"
    archive_path = raw_dir / archive_name
    digest = _create_tar_gz(archive_path, {"pcb1/sample.txt": b"defectops-ok"})

    manifest_path = tmp_path / "manifest.json"
    manifest_payload = {
        "schema_version": "1.0",
        "datasets": [
            {
                "dataset": "mock_pcb",
                "url": "https://example.invalid/mock_pcb.tar.gz",
                "filename": archive_name,
                "sha256": digest,
                "categories": ["pcb1"],
                "license": "CC BY 4.0",
                "homepage": "https://example.invalid",
                "notes": "Local unit-test mock manifest",
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    rc = main(
        [
            "fetch",
            "--manifest",
            str(manifest_path),
            "--raw-dir",
            str(raw_dir),
            "--dataset",
            "mock_pcb",
            "--extract",
            "--json",
        ]
    )
    assert rc == 0
    out_json = capsys.readouterr().out
    parsed = json.loads(out_json)
    assert isinstance(parsed, list)
    assert len(parsed) == 1
    result = FetchResult.model_validate(parsed[0])
    assert result.dataset == "mock_pcb"
    assert result.sha256 == digest
    assert result.skipped_existing is True
    assert result.extracted_dir == raw_dir / "mock_pcb"
    assert (raw_dir / "mock_pcb" / "pcb1" / "sample.txt").read_bytes() == b"defectops-ok"

    rc_human = main(
        [
            "fetch",
            "--manifest",
            str(manifest_path),
            "--raw-dir",
            str(raw_dir),
            "--dataset",
            "mock_pcb",
            "--extract",
        ]
    )
    assert rc_human == 0
    out_human = capsys.readouterr().out
    assert "mock_pcb: skipped" in out_human
    assert f"sha256={digest[:12]}" in out_human
    assert "extracted=" in out_human


def test_cli_split_json_and_human(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_path = tmp_path / "splits.json"
    rc = main(
        [
            "split",
            "--source",
            "fixtures",
            "--seed",
            "42",
            "--image-size",
            "64",
            "--output",
            str(out_path),
            "--json",
        ]
    )
    assert rc == 0
    assert out_path.is_file()

    stdout_manifest = SplitManifest.model_validate_json(capsys.readouterr().out)
    disk_manifest = load_split_manifest(out_path)
    assert stdout_manifest == disk_manifest
    assert len(disk_manifest.assignments) == 48
    assert disk_manifest.seed == 42

    human_out_path = tmp_path / "splits_human.json"
    rc_human = main(
        [
            "split",
            "--image-size",
            "64",
            "--output",
            str(human_out_path),
        ]
    )
    assert rc_human == 0
    out_text = capsys.readouterr().out
    assert "48" in out_text
    assert "pcb_micro(" in out_text
    assert human_out_path.is_file()


def test_cli_ood_grid_renders_png(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    grid_path = tmp_path / "grid.png"
    rc = main(["ood-grid", "--output", str(grid_path), "--seed", "42", "--image-size", "64"])
    assert rc == 0
    out_text = capsys.readouterr().out.strip()
    assert Path(out_text) == grid_path
    assert grid_path.is_file()
    assert grid_path.stat().st_size > 0

    with Image.open(grid_path) as img:
        assert img.mode == "RGB"
        assert img.width > 64 * 7
        assert img.height > 64 * 6


def test_phase_todo_p6_docker_exits_2() -> None:
    from defectops._phase import todo

    with pytest.raises(SystemExit) as exc_info:
        todo("P6", "docker")
    assert exc_info.value.code == 2


def test_data_package_exports_are_torch_free() -> None:
    check_script = (
        "import sys, defectops.data as d; "
        "assert 'torch' not in sys.modules, 'torch was imported by defectops.data'; "
        "expected = {"
        "'DEFAULT_MANIFEST_PATH', 'fetch_all', 'fetch_dataset', 'load_manifest', "
        "'extract_archive', 'ChecksumNotPinnedError', 'build_splits', "
        "'build_splits_from_fixtures', 'verify_no_leakage', 'compute_dhash64', "
        "'save_split_manifest', 'load_split_manifest', 'apply_ood_corruption', "
        "'generate_ood_suite', 'render_ood_grid', 'CORRUPTIONS', 'SEVERITIES'"
        "}; "
        "missing = expected - set(d.__all__); "
        "assert not missing, f'Missing exports: {missing}'"
    )
    completed = subprocess.run(
        [sys.executable, "-c", check_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
