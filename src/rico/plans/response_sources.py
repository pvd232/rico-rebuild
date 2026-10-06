"""Connect the original atlas and control-program bank to model response targets."""

from __future__ import annotations

from viper.authoring import StageDraft, StageInputDraft, stage
from viper.outputs import StageOutputs

from rico.config import ControlStateProjectionConfig
from rico.domain.control_state import PerturbationSplitOrder
from rico.plans.mil import artifact
from rico.stages.response_sources import (
    ResponseSplitConfig,
    control_state,
    perturbation_splits,
    response_geometry,
    response_populations,
)


def declare_response_source_pipeline(
    *,
    raw_atlas: StageInputDraft,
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
        config=ControlStateProjectionConfig(max_iterations=1500),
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
    populations = stage(
        response_populations,
        stage_id="build_response_populations",
        config=ResponseSplitConfig(partitions=partitions),
        inputs={
            "raw_atlas": raw_atlas,
            "slim_atlas": slim_atlas,
            "control_state": projection.outputs["control_state"],
            "control_state_metadata": projection.outputs["control_state_metadata"],
            "control_program_bank": control_program_bank,
            "control_program_bank_metadata": control_program_bank_metadata,
            "response_program_panel": response_program_panel,
        },
        outputs=StageOutputs(
            population_responses=artifact(
                "responses/population_responses.npz", "validation"
            ),
            mil_cell_residuals=artifact("responses/mil_cells.npy", "validation"),
        ),
        input_roots="download",
        reuse="verified",
    )
    geometry = stage(
        response_geometry,
        stage_id="fit_response_geometry",
        config=ResponseSplitConfig(partitions=partitions),
        inputs={
            "population_responses": populations.outputs["population_responses"],
            "mil_cell_residuals": populations.outputs["mil_cell_residuals"],
        },
        outputs=StageOutputs(
            response_geometry=artifact("responses/response_geometry.pt", "validation"),
            cell_pool=artifact("responses/cell_pool.pt", "validation"),
        ),
        input_roots="download",
        reuse="verified",
    )
    return {
        "build_perturbation_splits": splits,
        "build_control_state_projection": projection,
        "build_response_populations": populations,
        "fit_response_geometry": geometry,
    }
