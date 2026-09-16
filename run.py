"""Run one authored workspace plan."""

from pathlib import Path

from viper import execution
from viper.authoring import RunPlanDraft


def execute(root: Path, draft: RunPlanDraft):
    """Compile and execute one authored plan."""
    return execution.run(draft, repository_root=root)
