"""Expose a verified resume-state artifact."""

from __future__ import annotations

from pathlib import Path

from viper.resume import ResumeState, load_resume_state


def load(path: Path) -> ResumeState:
    """Load and validate a resume-state artifact without executing its contents."""
    return load_resume_state(path)
