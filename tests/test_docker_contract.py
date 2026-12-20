"""Static contract tests for Dockerfile, .dockerignore, and hash-pinned requirements.lock."""

from __future__ import annotations

import re
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE_PATH = REPO_ROOT / "Dockerfile"
DOCKERIGNORE_PATH = REPO_ROOT / ".dockerignore"
REQUIREMENTS_LOCK_PATH = REPO_ROOT / "requirements.lock"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

EXPECTED_BASE_DIGEST = (
    "sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d"
)
_FROM_RE = re.compile(
    r"^FROM\s+([^\s@]+)@(sha256:[0-9a-f]{64})\s+AS\s+([A-Za-z0-9_-]+)\s*$"
)
_PIN_RE = re.compile(r"^([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+-]+)\s+\\$")
_HASH_RE = re.compile(r"^--hash=sha256:[0-9a-f]{64}(?:\s+\\)?$")


def _parse_lock_entries(lock_text: str) -> dict[str, tuple[str, list[str]]]:
    entries: dict[str, tuple[str, list[str]]] = {}
    current_pkg: str | None = None
    current_ver: str = ""
    current_hashes: list[str] = []

    for raw_line in lock_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            if current_pkg is not None:
                entries[current_pkg] = (current_ver, current_hashes)
                current_pkg = None
                current_hashes = []
            continue

        if stripped.startswith("--hash="):
            assert current_pkg is not None, f"Orphan hash line: {raw_line}"
            assert _HASH_RE.fullmatch(stripped), f"Malformed hash line: {raw_line}"
            digest = stripped.rstrip("\\").strip().split("=", 1)[1]
            current_hashes.append(digest)
            if not stripped.endswith("\\"):
                entries[current_pkg] = (current_ver, current_hashes)
                current_pkg = None
                current_hashes = []
            continue

        if current_pkg is not None:
            entries[current_pkg] = (current_ver, current_hashes)
            current_hashes = []

        pin_match = _PIN_RE.fullmatch(stripped)
        assert pin_match is not None, f"Lockfile entry must be pinned with == and '\\': {raw_line}"
        current_pkg = canonicalize_name(pin_match.group(1))
        current_ver = pin_match.group(2)
        assert current_pkg not in entries, f"Duplicate lockfile package: {current_pkg}"

    if current_pkg is not None:
        entries[current_pkg] = (current_ver, current_hashes)

    return entries


def test_dockerfile_stages_digest_and_non_root_runtime() -> None:
    assert DOCKERFILE_PATH.is_file(), "Dockerfile is missing"
    content = DOCKERFILE_PATH.read_text(encoding="utf-8")
    lines = [line.strip() for line in content.splitlines() if line.strip()]

    from_lines = [line for line in lines if line.upper().startswith("FROM ")]
    assert len(from_lines) == 3, f"Expected 3 FROM stages, got {len(from_lines)}"

    stages: list[tuple[str, str, str]] = []
    for line in from_lines:
        match = _FROM_RE.fullmatch(line)
        assert match is not None, f"FROM must use @sha256:<64-hex> AS <stage>: {line}"
        image, digest, stage = match.groups()
        assert image == "python:3.10-slim", f"Unexpected base image: {image}"
        assert digest == EXPECTED_BASE_DIGEST, (
            f"Base image digest mismatch: expected {EXPECTED_BASE_DIGEST}, got {digest}"
        )
        stages.append((image, digest, stage))

    assert [stage for _, _, stage in stages] == [
        "serve-builder",
        "artifact-builder",
        "runtime",
    ]

    assert "--require-hashes" in content
    assert "--no-deps" in content
    assert "requirements.lock" in content
    assert "defectops serve --prepare-only --artifacts-dir /artifacts/serve" in content

    builder_section = content.split("AS serve-builder", maxsplit=1)[1].split(
        "AS artifact-builder", maxsplit=1
    )[0]
    assert "/opt/venv/bin/python -m pip uninstall -y pip setuptools wheel" in builder_section
    assert (
        "('torch', 'torchvision', 'onnx', 'pip', 'setuptools', 'wheel')" in builder_section
    )
    assert builder_section.index("pip uninstall") < builder_section.index("find_spec")
    assert builder_section.index("--find-links /tmp/wheels defectops") < builder_section.index(
        "pip uninstall"
    )

    artifact_section = content.split("AS artifact-builder", maxsplit=1)[1].split(
        "AS runtime", maxsplit=1
    )[0]
    assert "COPY requirements.lock ./" in artifact_section
    assert "-c /tmp/constraints.txt" in artifact_section
    assert '"onnx==1.23.2"' in artifact_section
    assert "rm -f /tmp/constraints.txt" in artifact_section

    runtime_section = content.split("AS runtime", maxsplit=1)[1]
    assert "COPY --from=serve-builder /opt/venv /opt/venv" in runtime_section
    assert "COPY --from=artifact-builder /artifacts/serve /artifacts/serve" in runtime_section
    assert "--chown=10001" not in runtime_section
    assert "http://127.0.0.1:8000/ready" in runtime_section
    assert ":8000/health" not in runtime_section
    assert "USER 10001:10001" in runtime_section
    assert "EXPOSE 8000" in runtime_section
    assert "HEALTHCHECK " in runtime_section
    assert "DEFECTOPS_ARTIFACTS_DIR=/artifacts/serve" in runtime_section
    assert (
        'CMD ["defectops", "serve", "--host", "0.0.0.0", "--port", "8000", '
        '"--artifacts-dir", "/artifacts/serve"]' in runtime_section
    )


def test_requirements_lock_pinned_hashed_and_torch_free() -> None:
    assert REQUIREMENTS_LOCK_PATH.is_file(), "requirements.lock is missing"
    lock_text = REQUIREMENTS_LOCK_PATH.read_text(encoding="utf-8")
    entries = _parse_lock_entries(lock_text)
    assert entries, "requirements.lock must not be empty"

    for forbidden in ("torch", "torchvision", "onnx"):
        assert forbidden not in entries, f"{forbidden} must not appear in requirements.lock"
    assert not re.search(
        r"(?im)^(?:torch|torchvision)\b", lock_text
    ), "torch/torchvision token found in requirements.lock"

    for pkg, (ver, hashes) in entries.items():
        assert ver, f"Empty version for {pkg}"
        assert hashes, f"Package {pkg}=={ver} has no --hash=sha256 entries"

    with PYPROJECT_PATH.open("rb") as handle:
        pyproject = tomllib.load(handle)

    direct_specs = list(pyproject["project"]["dependencies"]) + list(
        pyproject["project"]["optional-dependencies"]["serve"]
    )
    for spec in direct_specs:
        req = Requirement(spec)
        cname = canonicalize_name(req.name)
        assert cname in entries, f"Missing direct dependency {cname} from requirements.lock"
        locked_ver, _ = entries[cname]
        assert req.specifier.contains(locked_ver, prereleases=True), (
            f"Locked {cname}=={locked_ver} violates pyproject constraint {req.specifier}"
        )


def test_dockerignore_excludes_sensitive_and_heavy_paths() -> None:
    assert DOCKERIGNORE_PATH.is_file(), ".dockerignore is missing"
    patterns = {
        line.strip().rstrip("/")
        for line in DOCKERIGNORE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in (".venv", ".git", "data/raw", "data/processed", "artifacts", "tests", ".env"):
        assert required in patterns, f".dockerignore missing required pattern: {required}"
