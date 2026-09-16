"""Declare the canonical K562 H5AD reader comparison."""

from viper.authoring import experiment, replicate, stage, variant
from viper.benchmark import RunArtifactDraft
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import FastH5ADComparisonConfig
from rico.stages.k562.fast_h5ad import compare_h5ad_readers


def declare_fast_h5ad_experiment(slim_atlas: RunArtifactDraft):
    """Declare one diagnostic over the accepted canonical slim atlas."""
    comparison = stage(
        compare_h5ad_readers,
        stage_id="compare_h5ad_readers",
        config=FastH5ADComparisonConfig(),
        inputs={"slim_atlas": slim_atlas},
        outputs=StageOutputs.model_validate(
            {
                "comparison": output(
                    path="fast_h5ad_comparison.json",
                    loader=load_path,
                    data_role="benchmark",
                )
            }
        ),
    )
    return experiment(
        experiment_id="k562_fast_h5ad_comparison",
        variants=(
            variant(
                "canonical",
                stages=(comparison,),
                estimator=comparison.outputs["comparison"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
