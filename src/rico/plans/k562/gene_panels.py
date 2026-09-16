"""Declare the K562 core IEG and control-program gene-panel build."""

from viper.authoring import experiment, replicate, stage, variant
from viper.benchmark import RunArtifactDraft
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import ControlProgramPanelConfig, ImmediateEarlyGeneConfig
from rico.stages.k562.gene_panels import (
    control_program_panel,
    immediate_early_genes,
)


def declare_control_program_panel_experiment(
    *,
    raw_atlas: RunArtifactDraft,
    cell_qc: RunArtifactDraft,
):
    """Declare IEG provenance followed by control-cell Seurat v3 ranking."""
    ieg = stage(
        immediate_early_genes,
        stage_id="freeze_immediate_early_genes",
        config=ImmediateEarlyGeneConfig(),
        inputs={},
        outputs=StageOutputs.model_validate(
            {
                "immediate_early_genes": output(
                    path="immediate_early_genes.json",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
    )
    panel = stage(
        control_program_panel,
        stage_id="build_control_program_panel",
        config=ControlProgramPanelConfig(),
        inputs={
            "raw_atlas": raw_atlas,
            "cell_qc": cell_qc,
            "immediate_early_genes": ieg.outputs["immediate_early_genes"],
        },
        outputs=StageOutputs.model_validate(
            {
                "control_program_panel": output(
                    path="control_program_gene_panel.json",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
    )
    return experiment(
        experiment_id="k562_control_program_panel",
        variants=(
            variant(
                "canonical",
                stages=(ieg, panel),
                estimator=panel.outputs["control_program_panel"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
