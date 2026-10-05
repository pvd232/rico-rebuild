"""Connect the original atlas and control-program bank to model response targets."""

from __future__ import annotations

from viper.authoring import StageDraft, StageInputDraft, stage
from viper.outputs import StageOutputs

from rico.config import ControlStateProjectionConfig, MatchedControlTransportConfig
from rico.domain.control_state import PerturbationSplitOrder
from rico.plans.mil import artifact
from rico.stages.response_sources import (
    ResponseSplitConfig,
    control_state,
    matched_responses,
    perturbation_splits,
)


def declare_response_source_pipeline(
    *,
    slim_atlas: StageInputDraft,
    control_program_bank: StageInputDraft,
    control_program_bank_metadata: StageInputDraft,
    response_program_panel: StageInputDraft,
    partitions: PerturbationSplitOrder,
) -> dict[str, StageDraft]:
    """Reconstruct the adopted FIT/TUNE responses from download-rooted measurements."""
    splits = stage(
        perturbation_splits,
        stage_id="build_perturbation_splits",
        config=ResponseSplitConfig(partitions=partitions),
        inputs={"slim_atlas": slim_atlas},
        outputs=StageOutputs(perturbation_splits=artifact("splits/perturbations.json")),
        input_roots="download",
        reuse="verified",
    )
    projection = stage(
        control_state,
        stage_id="build_control_state_projection",
        config=ControlStateProjectionConfig(),
        inputs={
            "slim_atlas": slim_atlas,
            "control_program_bank": control_program_bank,
            "control_program_bank_metadata": control_program_bank_metadata,
            "perturbation_splits": splits.outputs["perturbation_splits"],
        },
        outputs=StageOutputs(
            control_state=artifact("control/control_state.npz"),
            control_state_metadata=artifact("control/control_state.json"),
        ),
        input_roots="download",
        reuse="verified",
    )
    responses = stage(
        matched_responses,
        stage_id="build_matched_control_residuals",
        config=MatchedControlTransportConfig(),
        inputs={
            "slim_atlas": slim_atlas,
            "control_state": projection.outputs["control_state"],
            "control_state_metadata": projection.outputs["control_state_metadata"],
            "response_program_panel": response_program_panel,
            "perturbation_splits": splits.outputs["perturbation_splits"],
        },
        outputs=StageOutputs(
            matched_control_residuals=artifact(
                "responses/matched_means.npz", "validation"
            ),
            matched_control_residual_cells=artifact(
                "responses/matched_cells.npy", "validation"
            ),
            matched_control_residuals_metadata=artifact(
                "responses/matched.json", "validation"
            ),
        ),
        input_roots="download",
        reuse="verified",
    )
    return {
        "build_perturbation_splits": splits,
        "build_control_state_projection": projection,
        "build_matched_control_residuals": responses,
    }
