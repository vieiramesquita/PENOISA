"""Runtime path resolution supporting both source installs and PyInstaller frozen executables."""

from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_assets_dir() -> Path:
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        candidate = Path(getattr(sys, "_MEIPASS")) / "penoisa" / "assets"
        if candidate.exists():
            return candidate
    return Path(__file__).resolve().parent / "assets"
