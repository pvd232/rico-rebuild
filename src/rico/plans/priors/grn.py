"""Declare the source-backed K562 regulatory-graph build."""

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.config import BuildConfig
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.stages.priors.grn import fusion_donor_faithful_mixed


def declare_grn_build_pipeline(
    *,
    dorothea: RunArtifactDraft,
    collectri: RunArtifactDraft,
) -> dict[str, StageDraft]:
    """Declare one transform from verified provider bytes to retained edge sets."""
    graph = stage(
        fusion_donor_faithful_mixed,
        stage_id="build_fusion_donor_faithful_mixed_grn",
        config=BuildConfig(),
        inputs={"dorothea": dorothea, "collectri": collectri},
        outputs=StageOutputs.model_validate(
            {
                "unsigned_edges": output(
                    path="unsigned_edges.json",
                    loader=load_path,
                    data_role="training",
                ),
                "signed_edges": output(
                    path="signed_edges.json",
                    loader=load_path,
                    data_role="training",
                ),
                "summary": output(
                    path="summary.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
    )
    return {"build_fusion_donor_faithful_mixed_grn": graph}


def declare_grn_build_experiment(
    *,
    dorothea: RunArtifactDraft,
    collectri: RunArtifactDraft,
) -> ExperimentDraft:
    """Declare the accepted two-provider GRN selection experiment."""
    stages = declare_grn_build_pipeline(dorothea=dorothea, collectri=collectri)
    graph = stages["build_fusion_donor_faithful_mixed_grn"]
    return experiment(
        experiment_id="k562_fusion_donor_faithful_mixed_grn",
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=graph.outputs["summary"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
