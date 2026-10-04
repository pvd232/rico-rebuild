"""Expose a verified directory artifact by its materialized path."""

from pathlib import Path


def load(path: Path) -> Path:
    """Return one existing artifact directory without loading its members."""

    if not path.is_dir():
        raise ValueError(f"artifact is not a directory: {path}")
    return path
