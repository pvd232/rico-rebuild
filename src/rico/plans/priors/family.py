"""Declare shared Family64 fitting from original-source annotations and responses."""

from __future__ import annotations

from collections.abc import Mapping

from viper.authoring import StageDraft, StageInputDraft, stage
from viper.outputs import StageOutputs

from rico.plans.mil import artifact
from rico.stages.priors.family import annotation_family


def declare_annotation_family(
    inputs: Mapping[str, StageInputDraft],
) -> StageDraft:
    """Bind the common model coordinates to download-rooted FIT measurements."""
    return stage(
        annotation_family,
        stage_id="fit_main_family64",
        inputs={
            name: inputs[name]
            for name in (
                "memberships",
                "annotation_metadata",
                "catalog",
                "response_geometry",
                "partitions",
            )
        },
        outputs=StageOutputs(family=artifact("family/main_family64.pt", "validation")),
        input_roots="download",
        reuse="verified",
    )
