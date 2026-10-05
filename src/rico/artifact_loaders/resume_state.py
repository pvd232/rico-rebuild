"""Expose a verified resume-state artifact."""

from __future__ import annotations

from pathlib import Path

import torch
from viper.resume import ResumeState


def load(path: Path) -> ResumeState:
    """Load and validate a resume-state artifact without executing its contents."""
    loaded = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )
    return ResumeState.model_validate(loaded)
