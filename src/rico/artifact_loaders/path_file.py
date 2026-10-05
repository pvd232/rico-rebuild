"""Expose a verified file artifact by its materialized path."""

from __future__ import annotations

from pathlib import Path


def load(path: Path) -> Path:
    """Return the path without loading a potentially large artifact into memory."""
    if not path.is_file():
        raise ValueError(f"artifact is not a regular file: {path}")
    return path
