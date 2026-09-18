"""Declare the canonical K562 response-coordinate build."""

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import ResponseCoordinateConfig
from rico.stages.k562.response_coordinates import response_coordinates


def response_coordinate_stage(
    *,
    matched_control_residuals: StageInputDraft,
    matched_control_residual_cells: StageInputDraft,
    matched_control_residuals_metadata: StageInputDraft,
    response_program_bank: StageInputDraft,
    response_program_bank_metadata: StageInputDraft,
) -> StageDraft:
    """Connect validated residual and response-program artifacts to one fit."""
    return stage(
        response_coordinates,
        stage_id="build_response_coordinates",
        config=ResponseCoordinateConfig(),
        inputs={
            "matched_control_residuals": matched_control_residuals,
            "matched_control_residual_cells": matched_control_residual_cells,
            "matched_control_residuals_metadata": matched_control_residuals_metadata,
            "response_program_bank": response_program_bank,
            "response_program_bank_metadata": response_program_bank_metadata,
        },
        outputs=StageOutputs.model_validate(
            {
                "response_coordinates": output(
                    path="responses/response_coordinates.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "response_coordinates_metadata": output(
                    path="responses/response_coordinates.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )


def declare_response_coordinate_experiment(
    *,
    matched_control_residuals: StageInputDraft,
    matched_control_residual_cells: StageInputDraft,
    matched_control_residuals_metadata: StageInputDraft,
    response_program_bank: StageInputDraft,
    response_program_bank_metadata: StageInputDraft,
) -> ExperimentDraft:
    """Declare one canonical response-coordinate experiment."""
    coordinates = response_coordinate_stage(
        matched_control_residuals=matched_control_residuals,
        matched_control_residual_cells=matched_control_residual_cells,
        matched_control_residuals_metadata=matched_control_residuals_metadata,
        response_program_bank=response_program_bank,
        response_program_bank_metadata=response_program_bank_metadata,
    )
    return experiment(
        experiment_id="k562_response_coordinates",
        variants=(
            variant(
                "canonical",
                stages=(coordinates,),
                estimator=coordinates.outputs["response_coordinates"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
