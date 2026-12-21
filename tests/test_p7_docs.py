"""Phase P7 documentation checks: README, model card, failure log, static report.

Pure stdlib and pytest. No network access.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
MODEL_CARD = ROOT / "MODEL_CARD.md"
FAILURES_MD = ROOT / "docs" / "failures.md"
INDEX_HTML = ROOT / "docs" / "index.html"
FAILURES_JSON = ROOT / "artifacts" / "colab_p3_p4" / "failures.json"

MIN_FAILURE_ROWS = 20

# Each tuple lists accepted spellings of one headline metric.
HEADLINE_METRICS: tuple[tuple[str, ...], ...] = (
    ("0.9749", "0.975"),
    ("0.5006", "0.501"),
    ("0.115",),
    ("0.223",),
    ("0.0777",),
    ("627",),
)

CDN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<script\b[^>]*\bsrc\s*=\s*[\"']?\s*(?:https?:)?//", re.IGNORECASE),
    re.compile(r"<link\b[^>]*\bhref\s*=\s*[\"']?\s*(?:https?:)?//", re.IGNORECASE),
    re.compile(r"<img\b[^>]*\bsrc\s*=\s*[\"']?\s*(?:https?:)?//", re.IGNORECASE),
)
CDN_SUBSTRINGS: tuple[str, ...] = (
    '<script src="http',
    "fonts.googleapis",
    "fonts.gstatic",
    "cdn.jsdelivr",
    "unpkg.com",
    "cdnjs.cloudflare",
)
INNERHTML_ASSIGNMENT = re.compile(r"innerHTML\s*(?:[-+*/|&^]|\?\?|\|\|)?=(?!=)")


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _collect_relpaths(node: object) -> set[str]:
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "relpath" and isinstance(value, str):
                found.add(value)
            else:
                found |= _collect_relpaths(value)
    elif isinstance(node, list):
        for item in node:
            found |= _collect_relpaths(item)
    return found


@pytest.mark.parametrize(
    "path",
    [README, MODEL_CARD, FAILURES_MD, INDEX_HTML],
    ids=lambda p: p.name,
)
def test_doc_exists_and_non_empty(path: Path) -> None:
    assert path.is_file(), f"missing {path.relative_to(ROOT)}"
    assert _text(path).strip(), f"{path.relative_to(ROOT)} is empty"


@pytest.mark.parametrize(
    "path",
    [README, MODEL_CARD, FAILURES_MD, INDEX_HTML],
    ids=lambda p: p.name,
)
def test_doc_has_no_bom(path: Path) -> None:
    rel = path.relative_to(ROOT)
    assert b"\xef\xbb\xbf" not in path.read_bytes(), f"{rel} contains a UTF-8 BOM"
    assert "\ufeff" not in _text(path), f"{rel} contains a U+FEFF BOM character"


def test_index_html_is_zero_cdn() -> None:
    html = _text(INDEX_HTML)
    lowered = html.lower()
    for needle in CDN_SUBSTRINGS:
        assert needle not in lowered, f"CDN reference in docs/index.html: {needle}"
    for pattern in CDN_PATTERNS:
        match = pattern.search(html)
        assert match is None, f"remote asset in docs/index.html: {match.group(0) if match else ''}"


def test_index_html_has_no_innerhtml_assignment() -> None:
    match = INNERHTML_ASSIGNMENT.search(_text(INDEX_HTML))
    assert match is None, "docs/index.html assigns innerHTML; use textContent or DOM nodes"


def test_failures_md_logs_real_failure_rows() -> None:
    known = _collect_relpaths(json.loads(_text(FAILURES_JSON)))
    assert known, "failures.json contains no relpath entries"

    rows: set[str] = set()
    referenced: set[str] = set()
    for line in _text(FAILURES_MD).splitlines():
        if not line.lstrip().startswith("|"):
            continue
        hits = {rel for rel in known if rel in line}
        if hits:
            rows.add(line.strip())
            referenced |= hits

    assert len(rows) >= MIN_FAILURE_ROWS, (
        f"docs/failures.md has {len(rows)} table rows citing real relpaths; "
        f"need >= {MIN_FAILURE_ROWS}"
    )
    assert len(referenced) >= MIN_FAILURE_ROWS, (
        f"docs/failures.md cites {len(referenced)} distinct relpaths; need >= {MIN_FAILURE_ROWS}"
    )


@pytest.mark.parametrize("spellings", HEADLINE_METRICS, ids=lambda s: s[0])
@pytest.mark.parametrize(
    "path",
    [README, MODEL_CARD, INDEX_HTML],
    ids=lambda p: p.name,
)
def test_headline_metric_present(path: Path, spellings: tuple[str, ...]) -> None:
    text = _text(path)
    assert any(s in text for s in spellings), (
        f"{path.relative_to(ROOT)} is missing headline metric {' or '.join(spellings)}"
    )


def test_headline_metrics_match_source_artifacts() -> None:
    real = json.loads(_text(ROOT / "artifacts" / "colab_p3_p4" / "real_eval.json"))
    assert real["p3_cu_total"] == 0.0777
    failures = json.loads(_text(FAILURES_JSON))
    assert failures["total_failures"] == 627

    by_key = {(r["category"], r["model"], r["regime"]): r for r in real["rows"]}
    assert by_key[("metal_nut", "dinov2_tiled_sahi", "clean")]["pixel_aupro"] == 0.9749
    assert by_key[("pcb2", "dinov2_tiled_sahi", "clean")]["pixel_aupro"] == 0.5006

    summary = json.loads(_text(ROOT / "artifacts" / "colab_p3_p4" / "p3_p4_summary.json"))
    sizes = {r["variant"]: r["model_size_mb"] for r in summary["bench"]["rows"]}
    assert round(sizes["student_fp32"], 3) == 0.223
    assert round(sizes["student_int8"], 3) == 0.115


def test_readme_links_and_baseline_are_honest() -> None:
    text = _text(README)
    for link in (
        "https://Dash3210.github.io/defectops/",
        "https://github.com/Dash3210/defectops/pull/1",
        "MODEL_CARD.md",
        "docs/failures.md",
    ):
        assert link in text, f"README.md is missing link {link}"
    assert "!" not in re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text).replace("!=", ""), (
        "README.md contains an exclamation mark"
    )
    for value in ("0.8611", "0.6870", "0.8333", "0.1661", "0.5556"):
        assert value in text, f"README.md is missing synthetic baseline value {value}"
    assert "not comparable" in text
