"""Static contract and security hardening tests for `.github/workflows/ci.yml`."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"

EXPECTED_JOBS = ("check", "eval-gate", "gate-negative", "docker-smoke")
SHA_PIN_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")


def _read_workflow() -> str:
    assert CI_WORKFLOW_PATH.is_file(), f"Missing CI workflow file: {CI_WORKFLOW_PATH}"
    return CI_WORKFLOW_PATH.read_text(encoding="utf-8")


def _extract_job_sections(text: str) -> dict[str, str]:
    """Extract top-level job blocks under `jobs:` using indentation (stdlib only)."""
    lines = text.splitlines()
    jobs_idx: int | None = None
    for idx, line in enumerate(lines):
        if re.match(r"^jobs:\s*$", line):
            jobs_idx = idx
            break
    assert jobs_idx is not None, "Workflow is missing top-level `jobs:` section"

    sections: dict[str, list[str]] = {}
    current_job: str | None = None
    for line in lines[jobs_idx + 1 :]:
        if line and not line.startswith(" ") and not line.startswith("#"):
            break
        job_match = re.match(r"^  ([a-z0-9][a-z0-9_-]*):\s*$", line)
        if job_match is not None:
            current_job = job_match.group(1)
            sections[current_job] = [line]
        elif current_job is not None:
            sections[current_job].append(line)

    return {name: "\n".join(block) for name, block in sections.items()}


def test_ci_workflow_exists_and_triggers_safely() -> None:
    text = _read_workflow()
    assert re.search(r"^name:\s+CI\s*$", text, flags=re.MULTILINE)
    assert "pull_request_target" not in text
    assert re.search(r"^permissions:\s*\n  contents:\s+read\s*$", text, flags=re.MULTILINE)
    concurrency_re = (
        r"^concurrency:\s*\n"
        r"  group:\s+\$\{\{\s*github\.workflow\s*\}\}-\$\{\{\s*github\.ref\s*\}\}\s*\n"
        r"  cancel-in-progress:\s+true\s*$"
    )
    assert re.search(concurrency_re, text, flags=re.MULTILINE)


def test_every_action_uses_is_pinned_to_40_char_hex_sha() -> None:
    text = _read_workflow()
    uses_refs: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^\s*(?:-\s+)?uses:\s+([^\s#]+)", line)
        if match is not None:
            uses_refs.append(match.group(1).strip("'\""))

    assert uses_refs, "Workflow must declare at least one `uses:` action step"
    for ref in uses_refs:
        assert SHA_PIN_PATTERN.match(ref), f"Action reference is not 40-char SHA-pinned: {ref}"


def test_checkout_steps_disable_persist_credentials() -> None:
    text = _read_workflow()
    assert not re.search(r"persist-credentials:\s*true\b", text)

    checkout_steps = re.findall(r"^\s*(?:-\s+)?uses:\s+actions/checkout@[0-9a-f]{40}\b", text, re.M)
    persist_false = re.findall(r"^\s*persist-credentials:\s*false\s*$", text, re.M)

    assert len(checkout_steps) == len(EXPECTED_JOBS)
    assert len(persist_false) == len(checkout_steps)


def test_four_required_jobs_and_make_targets_present() -> None:
    text = _read_workflow()
    jobs = _extract_job_sections(text)

    assert set(jobs.keys()) == set(EXPECTED_JOBS)
    for job_name, block in jobs.items():
        assert "runs-on: ubuntu-latest" in block, f"Job `{job_name}` must run on ubuntu-latest"
        assert re.search(r"^\s+timeout-minutes:\s+\d+\s*$", block, re.M), (
            f"Job `{job_name}` must declare timeout-minutes"
        )

    assert "make check" in jobs["check"]
    assert "make eval" in jobs["eval-gate"]
    assert "make gate-negative" in jobs["gate-negative"]
    assert "make docker" in jobs["docker-smoke"]

    for python_job in ("check", "eval-gate", "gate-negative"):
        assert "make install TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu" in jobs[
            python_job
        ]


def test_docker_smoke_verifies_security_size_and_endpoints() -> None:
    jobs = _extract_job_sections(_read_workflow())
    docker_job = jobs["docker-smoke"]

    assert "10001" in docker_job
    assert "--entrypoint id defectops:local -u" in docker_job
    assert "find_spec('torch') is None" in docker_job
    assert "find_spec('torchvision') is None" in docker_job
    assert "900000000" in docker_job
    assert "docker image inspect defectops:local" in docker_job
    assert "/health" in docker_job
    assert "/ready" in docker_job
    assert "/metrics" in docker_job
    assert "defectops_" in docker_job
    assert "/eval" in docker_job
    assert "/inspect" in docker_job
    assert "POST" in docker_job
    assert "is_defect" in docker_job
    assert "anomaly_score" in docker_job
    assert "variant" in docker_job
    assert "zlib" in docker_job
    assert "struct" in docker_job


def test_no_untrusted_github_expression_in_run_steps() -> None:
    text = _read_workflow()
    lines = text.splitlines()
    in_run_block = False
    run_indent = 0

    for line in lines:
        inline_run = re.match(r"^(\s*)(?:-\s+)?run:\s*(.*)$", line)
        if inline_run is not None:
            run_indent = len(inline_run.group(1))
            rhs = inline_run.group(2).strip()
            if rhs in ("|", ">", "|-", ">-"):
                in_run_block = True
            else:
                in_run_block = False
                assert "${{ github." not in rhs, f"Untrusted github expression in run: {line}"
            continue

        if in_run_block:
            if line.strip() == "":
                continue
            current_indent = len(line) - len(line.lstrip(" "))
            if current_indent <= run_indent:
                in_run_block = False
            else:
                assert "${{ github." not in line, (
                    f"Untrusted github expression inside run block: {line}"
                )
