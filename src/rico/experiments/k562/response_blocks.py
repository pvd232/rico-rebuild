"""Declare the canonical K562 response-block definition build."""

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
from rico.config import ResponseBlockConfig
from rico.stages.k562.response_blocks import response_block_definitions


def response_block_stage(
    *,
    response_program_bank: StageInputDraft,
    response_program_bank_metadata: StageInputDraft,
) -> StageDraft:
    """Connect one response-program bank to its reconstructed block definitions."""
    return stage(
        response_block_definitions,
        stage_id="build_response_block_definitions",
        config=ResponseBlockConfig(),
        inputs={
            "response_program_bank": response_program_bank,
            "response_program_bank_metadata": response_program_bank_metadata,
        },
        outputs=StageOutputs.model_validate(
            {
                "response_block_definitions": output(
                    path="responses/response_block_definitions.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "response_block_definitions_metadata": output(
                    path="responses/response_block_definitions.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )


def declare_response_block_experiment(
    *,
    response_program_bank: StageInputDraft,
    response_program_bank_metadata: StageInputDraft,
) -> ExperimentDraft:
    """Declare one canonical response-block definition experiment."""
    definitions = response_block_stage(
        response_program_bank=response_program_bank,
        response_program_bank_metadata=response_program_bank_metadata,
    )
    return experiment(
        experiment_id="k562_response_block_definitions",
        variants=(
            variant(
                "canonical",
                stages=(definitions,),
                estimator=definitions.outputs["response_block_definitions"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
