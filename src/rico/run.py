"""Execute authored RICO plans through VIPER."""

from __future__ import annotations

from pathlib import Path

from viper import execution
from viper.authoring import RunPlanDraft
from viper.execution.results import RunResult


def execute(root: Path, draft: RunPlanDraft) -> RunResult:
    """Compile and execute one authored plan."""
    return execution.run(draft, repository_root=root)
