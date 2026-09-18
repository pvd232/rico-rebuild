"""Declare the historical K562 response40 build."""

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
from rico.config import Response40Config
from rico.stages.k562.response40 import response40


def response40_stage(
    *,
    response_target_base: StageInputDraft,
    response_block_definitions: StageInputDraft,
    family64: StageInputDraft,
) -> StageDraft:
    """Connect source-derived targets, block definitions, and family64 rows."""
    return stage(
        response40,
        stage_id="build_response40",
        config=Response40Config(),
        inputs={
            "response_target_base": response_target_base,
            "response_block_definitions": response_block_definitions,
            "family64": family64,
        },
        outputs=StageOutputs.model_validate(
            {
                "response40": output(
                    path="models/hopfield/response40.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "response40_metadata": output(
                    path="models/hopfield/response40.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )


def declare_response40_experiment(
    *,
    response_target_base: StageInputDraft,
    response_block_definitions: StageInputDraft,
    family64: StageInputDraft,
) -> ExperimentDraft:
    """Declare one exact response40 reconstruction."""
    build = response40_stage(
        response_target_base=response_target_base,
        response_block_definitions=response_block_definitions,
        family64=family64,
    )
    return experiment(
        experiment_id="k562_response40",
        variants=(
            variant(
                "historical_v1938",
                stages=(build,),
                estimator=build.outputs["response40"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
