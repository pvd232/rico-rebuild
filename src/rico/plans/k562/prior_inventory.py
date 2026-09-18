"""Declare the K562 prior provenance inventory experiment."""

from collections.abc import Mapping

from viper.authoring import ExperimentDraft, experiment, replicate, stage, variant
from viper.benchmark import RunArtifactDraft
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import PriorInventoryConfig
from rico.stages.k562.prior_inventory import prior_inventory


def declare_prior_inventory_experiment(
    *,
    source_sets: Mapping[str, RunArtifactDraft],
    parity_reports: Mapping[str, RunArtifactDraft],
    compressed_manifest: RunArtifactDraft,
    family64_build_config: RunArtifactDraft,
    family64_source_paths: RunArtifactDraft,
) -> ExperimentDraft:
    """Declare one inventory over retained source, array, and model-input records."""
    inputs = {
        **{f"source_set__{key}": value for key, value in source_sets.items()},
        **{f"parity_report__{key}": value for key, value in parity_reports.items()},
        "compressed_manifest": compressed_manifest,
        "family64_build_config": family64_build_config,
        "family64_source_paths": family64_source_paths,
    }
    inventory = stage(
        prior_inventory,
        stage_id="inventory_k562_priors",
        config=PriorInventoryConfig(),
        inputs=inputs,
        outputs=StageOutputs.model_validate(
            {
                "prior_inventory": output(
                    path="prior_inventory.json",
                    loader=load_path,
                    data_role="benchmark",
                )
            }
        ),
    )
    return experiment(
        experiment_id="k562_prior_inventory",
        variants=(
            variant(
                "canonical",
                stages=(inventory,),
                estimator=inventory.outputs["prior_inventory"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
