"""Define the K562 control-program experiment."""

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import ControlProgramBankConfig, ControlResidualsConfig
from rico.stages.k562.control_programs import (
    control_program_bank,
    control_residuals,
)


def declare_control_program_experiment(
    *,
    slim_atlas: RunArtifactDraft,
    control_program_panel: RunArtifactDraft,
) -> ExperimentDraft:
    """Compare control-program variants on one source-closed expression surface."""
    residuals = stage(
        control_residuals,
        stage_id="build_control_residuals",
        config=ControlResidualsConfig(),
        inputs={
            "slim_atlas": slim_atlas,
            "control_program_panel": control_program_panel,
        },
        outputs=StageOutputs.model_validate(
            {
                "control_residuals": output(
                    path="programs/control_residuals.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "control_residuals_metadata": output(
                    path="programs/control_residuals.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )
    bank = _control_program_bank_stage(
        control_residuals=residuals.outputs["control_residuals"],
        control_residuals_metadata=residuals.outputs["control_residuals_metadata"],
        control_program_panel=control_program_panel,
    )
    return experiment(
        experiment_id="k562_control_program_bank",
        variants=(
            variant(
                "canonical",
                stages=(residuals, bank),
                estimator=bank.outputs["control_program_bank"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def _control_program_bank_stage(
    *,
    control_residuals: StageInputDraft,
    control_residuals_metadata: StageInputDraft,
    control_program_panel: StageInputDraft,
) -> StageDraft:
    """Declare one configured control-program fit within the experiment."""
    return stage(
        control_program_bank,
        stage_id="build_control_program_bank",
        config=ControlProgramBankConfig(),
        inputs={
            "control_residuals": control_residuals,
            "control_residuals_metadata": control_residuals_metadata,
            "control_program_panel": control_program_panel,
        },
        outputs=StageOutputs.model_validate(
            {
                "control_program_bank": output(
                    path="programs/control_program_bank.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "control_program_bank_metadata": output(
                    path="programs/control_program_bank.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )
