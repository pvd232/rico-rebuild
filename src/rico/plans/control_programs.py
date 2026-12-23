"""Declare normalized control residuals and consensus program fitting."""

from viper.authoring import StageDraft, StageInputDraft, stage
from viper.outputs import output
from viper.roles import DataRole

from rico.config import ControlProgramBankConfig
from rico.stages.control_programs import control_program_bank, control_residuals


def control_program_stages(
    slim_atlas: StageInputDraft, panel: StageInputDraft
) -> tuple[StageDraft, StageDraft]:
    """Fit the program bank on normalized control cells from the chosen gene panel."""
    sources = {"slim_atlas": slim_atlas, "panel": panel}
    residuals = stage(
        control_residuals,
        stage_id="build_control_residuals",
        inputs=sources,
        outputs={
            "residuals": output(
                relative_path="control/residuals.npz", data_role=DataRole.TRAIN
            ),
            "metadata": output(
                relative_path="control/residuals.json", data_role=DataRole.TRAIN
            ),
        },
        input_roots="download",
        reuse="verified",
    )
    bank = stage(
        control_program_bank,
        stage_id="build_control_program_bank",
        config=ControlProgramBankConfig(),
        inputs={
            "residuals": residuals.outputs["residuals"],
            "metadata": residuals.outputs["metadata"],
            "panel": sources["panel"],
        },
        outputs={
            "control_program_bank": output(
                relative_path="control/bank.npz", data_role=DataRole.TRAIN
            ),
            "control_program_bank_metadata": output(
                relative_path="control/bank.json", data_role=DataRole.TRAIN
            ),
        },
        input_roots="download",
        reuse="verified",
    )
    return residuals, bank
