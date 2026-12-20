"""Tests for P5/P6 CLI subcommand (serve), artifacts-dir env wiring, and torch-free exports."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from defectops._phase import todo
from defectops.cli import main
from defectops.serve import ServeConfig, ServeManifest


def test_cli_serve_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["serve", "--help"])
    assert exc_info.value.code == 0

    out_text = capsys.readouterr().out
    for flag in (
        "--host",
        "--port",
        "--artifacts-dir",
        "--default-variant",
        "--auto-prepare",
        "--prepare-only",
    ):
        assert flag in out_text


def test_cli_serve_prepare_only(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifacts_dir = tmp_path / "serve_artifacts"
    rc = main(["serve", "--prepare-only", "--artifacts-dir", str(artifacts_dir)])
    assert rc == 0

    printed_path = Path(capsys.readouterr().out.strip())
    expected_manifest = artifacts_dir / "serve_manifest.json"
    assert printed_path == expected_manifest
    assert expected_manifest.is_file()

    manifest = ServeManifest.model_validate_json(expected_manifest.read_text(encoding="utf-8"))
    assert manifest.default_variant == "student_int8"
    assert set(manifest.variants.keys()) == {"student_fp32", "student_fp16", "student_int8"}
    for spec in manifest.variants.values():
        assert (artifacts_dir / spec.onnx_filename).is_file()


def test_cli_serve_invokes_run_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_run_server(
        config: ServeConfig | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        auto_prepare: bool = False,
    ) -> None:
        captured["config"] = config
        captured["host"] = host
        captured["port"] = port
        captured["auto_prepare"] = auto_prepare

    monkeypatch.setattr("defectops.serve.run_server", _fake_run_server)

    artifacts_dir = tmp_path / "custom_serve"
    rc = main(
        [
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "8080",
            "--artifacts-dir",
            str(artifacts_dir),
            "--default-variant",
            "student_fp16",
            "--auto-prepare",
        ]
    )
    assert rc == 0
    assert captured["config"] == ServeConfig(
        artifacts_dir=artifacts_dir,
        default_variant="student_fp16",
    )
    assert captured["host"] == "0.0.0.0"
    assert captured["port"] == 8080
    assert captured["auto_prepare"] is True


def _capture_serve_config(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def _fake_run_server(
        config: ServeConfig | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        auto_prepare: bool = False,
    ) -> None:
        captured["config"] = config

    monkeypatch.setattr("defectops.serve.run_server", _fake_run_server)
    return captured


def test_cli_serve_artifacts_dir_env_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_serve_config(monkeypatch)
    env_dir = tmp_path / "env_artifacts"
    monkeypatch.setenv("DEFECTOPS_ARTIFACTS_DIR", f"  {env_dir}  ")

    assert main(["serve"]) == 0
    assert captured["config"].artifacts_dir == env_dir


@pytest.mark.parametrize("blank", ["", "   "])
def test_cli_serve_artifacts_dir_blank_env_uses_default(
    blank: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_serve_config(monkeypatch)
    monkeypatch.setenv("DEFECTOPS_ARTIFACTS_DIR", blank)

    assert main(["serve"]) == 0
    assert captured["config"].artifacts_dir == Path("artifacts/serve")


def test_cli_serve_unset_env_uses_default(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_serve_config(monkeypatch)
    monkeypatch.delenv("DEFECTOPS_ARTIFACTS_DIR", raising=False)

    assert main(["serve"]) == 0
    assert captured["config"].artifacts_dir == Path("artifacts/serve")


def test_cli_serve_explicit_artifacts_dir_overrides_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_serve_config(monkeypatch)
    monkeypatch.setenv("DEFECTOPS_ARTIFACTS_DIR", str(tmp_path / "env_artifacts"))
    explicit = tmp_path / "explicit"

    assert main(["serve", "--artifacts-dir", str(explicit)]) == 0
    assert captured["config"].artifacts_dir == explicit


def test_phase_todo_p6_docker_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        todo("P6", "docker")
    assert exc_info.value.code == 2
    err_text = capsys.readouterr().err
    assert "P6" in err_text
    assert "docker" in err_text


def test_serve_and_cli_modules_are_torch_free() -> None:
    check_script = (
        "import sys; "
        "import defectops.cli as cli; "
        "import defectops.serve as srv; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'torchvision' not in sys.modules, 'torchvision was imported eagerly'; "
        "expected_serve = {"
        "'STATIC_INDEX_PATH', 'ServeConfig', 'ServeManifest', 'ServeVariantSpec', "
        "'create_app', 'prepare_default_serve_artifacts', 'run_server'"
        "}; "
        "missing = expected_serve - set(srv.__all__); "
        "assert not missing, f'Missing serve exports: {missing}'; "
        "assert cli._PHASE_STUBS == {}"
    )
    completed = subprocess.run(
        [sys.executable, "-c", check_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
