"""Declare the sparse response-program treatment and dense ablation."""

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
from rico.config import ResponseProgramBankConfig
from rico.stages.response_programs import response_program_bank


def response_program_stage(
    *,
    stage_id: str,
    config: ResponseProgramBankConfig,
    matched_control_residuals: StageInputDraft,
    matched_control_residuals_metadata: StageInputDraft,
    response_program_panel: StageInputDraft,
) -> StageDraft:
    """Declare one response-program build variant with shared inputs."""

    return stage(
        response_program_bank,
        stage_id=stage_id,
        config=config,
        inputs={
            "matched_control_residuals": matched_control_residuals,
            "matched_control_residuals_metadata": (matched_control_residuals_metadata),
            "response_program_panel": response_program_panel,
        },
        outputs=StageOutputs.model_validate(
            {
                "response_program_bank": output(
                    path="responses/response_program_bank.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "response_program_bank_metadata": output(
                    path="responses/response_program_bank.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )


def declare_response_program_experiment(
    *,
    matched_control_residuals: StageInputDraft,
    matched_control_residuals_metadata: StageInputDraft,
    response_program_panel: StageInputDraft,
    config: ResponseProgramBankConfig | None = None,
) -> ExperimentDraft:
    """Compare sparse response programs with the zero-threshold ablation."""

    selected = ResponseProgramBankConfig() if config is None else config
    sparse = response_program_stage(
        stage_id="build_sparse_response_program_bank",
        config=selected,
        matched_control_residuals=matched_control_residuals,
        matched_control_residuals_metadata=matched_control_residuals_metadata,
        response_program_panel=response_program_panel,
    )
    dense = response_program_stage(
        stage_id="build_dense_response_program_ablation",
        config=selected.model_copy(update={"coefficient_threshold": 0.0}),
        matched_control_residuals=matched_control_residuals,
        matched_control_residuals_metadata=matched_control_residuals_metadata,
        response_program_panel=response_program_panel,
    )

    return experiment(
        experiment_id="k562_response_programs",
        variants=(
            variant(
                "sparse",
                stages=(sparse,),
                estimator=sparse.outputs["response_program_bank"],
            ),
            variant(
                "dense_ablation",
                stages=(dense,),
                estimator=dense.outputs["response_program_bank"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
