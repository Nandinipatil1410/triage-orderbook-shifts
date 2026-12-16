"""Where the files that ship with TRIAGE live: config, models, calibration, demo recordings, dashboards.

In an installed package they are inside it (`triage/assets/...`). In a checkout of the repository they
are at their normal place (`config/`, `results/`, `data/demo/`). Either way nothing depends on the folder
you start from.
"""
from __future__ import annotations

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
INSTALLED = (PACKAGE / "assets").is_dir()
ROOT = PACKAGE / "assets" if INSTALLED else PACKAGE.parent


def asset(relative: str) -> Path:
    """Full path of a shipped file, given its path inside the repository."""
    return ROOT / relative
