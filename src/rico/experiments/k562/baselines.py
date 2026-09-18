"""Compose shared K562 stages for the Hopfield and MIL baseline variants."""

from viper.authoring import StageDraft, StageInputDraft, stage
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import (
    ControlStateProjectionConfig,
    MatchedControlTransportConfig,
)
from rico.stages.k562.control_state import (
    control_state_projection,
    matched_control_residuals,
)


def _control_state_stages(
    *,
    slim_atlas: StageInputDraft,
    control_program_bank: StageInputDraft,
    control_program_bank_metadata: StageInputDraft,
    response_program_panel: StageInputDraft,
    perturbation_splits: StageInputDraft,
) -> tuple[StageDraft, StageDraft]:
    """Connect ctrl19 projection to matched-control response construction."""
    projection = stage(
        control_state_projection,
        stage_id="build_control_state_projection",
        config=ControlStateProjectionConfig(),
        inputs={
            "slim_atlas": slim_atlas,
            "control_program_bank": control_program_bank,
            "control_program_bank_metadata": control_program_bank_metadata,
            "perturbation_splits": perturbation_splits,
        },
        outputs=StageOutputs.model_validate(
            {
                "control_state": output(
                    path="control_state/control_state.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "control_state_metadata": output(
                    path="control_state/control_state.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )
    residuals = stage(
        matched_control_residuals,
        stage_id="build_matched_control_residuals",
        config=MatchedControlTransportConfig(),
        inputs={
            "slim_atlas": slim_atlas,
            "control_state": projection.outputs["control_state"],
            "control_state_metadata": projection.outputs["control_state_metadata"],
            "response_program_panel": response_program_panel,
            "perturbation_splits": perturbation_splits,
        },
        outputs=StageOutputs.model_validate(
            {
                "matched_control_residuals": output(
                    path="responses/matched_control_residuals.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "matched_control_residuals_metadata": output(
                    path="responses/matched_control_residuals.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )
    return projection, residuals
