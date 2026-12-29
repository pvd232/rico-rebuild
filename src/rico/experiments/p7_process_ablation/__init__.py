"""Expose the process declaration and retain the input check used by older studies."""

from __future__ import annotations

from pathlib import Path

from viper.artifact_values import Artifact

from rico.stages.mil.config import MILTrainConfig

from .design import Arm, arm_config, declare, expected_intent

__all__ = ["arm_config", "declare", "expected_intent", "preflight"]


def preflight(
    root: Path, arm: Arm, model_inputs: Path, intent_path: Path
) -> tuple[dict[str, Artifact], MILTrainConfig]:
    """Support prior callers while keeping command imports out of design inspection."""
    from rico.commands.p7_process import preflight as resolve

    return resolve(root, arm, model_inputs, intent_path)
