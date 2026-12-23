"""Expose a verified resume-state artifact."""

from __future__ import annotations

from pathlib import Path

from viper.artifact_values import Readable
from viper.resume import ResumeState, load_resume_state


def load(path: Path | Readable) -> ResumeState:
    """Load and validate a resume-state artifact without executing its contents."""
    if isinstance(path, Path):
        return load_resume_state(path)
    with path.open() as stream:
        return load_resume_state(stream)
