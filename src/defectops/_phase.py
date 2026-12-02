"""Phase-gating helper for commands scheduled in later DefectOps phases."""

from __future__ import annotations

import sys
from typing import NoReturn


def todo(phase: str, feature: str) -> NoReturn:
    """Emit a standardized phase-stub message to stderr and exit with code 2.

    Args:
        phase: Target roadmap phase identifier (for example, ``"P1"``).
        feature: CLI subcommand or Makefile target name.

    Raises:
        SystemExit: Always exits with status code ``2``.
    """
    print(
        f"defectops: '{feature}' arrives in Phase {phase} (not yet implemented).",
        file=sys.stderr,
    )
    raise SystemExit(2)
