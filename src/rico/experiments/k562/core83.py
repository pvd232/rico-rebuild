"""Declare the exact historical K562 core83 build."""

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
from rico.config import Core83Config
from rico.stages.k562.core83 import core83


def core83_stage(
    *,
    response_target_base: StageInputDraft,
    response_target_base_metadata: StageInputDraft,
    ctrl19_holdout: StageInputDraft,
    ctrl19_holdout_metadata: StageInputDraft,
) -> StageDraft:
    """Connect the exact target-base and ctrl19 artifacts to core83."""
    return stage(
        core83,
        stage_id="build_core83",
        config=Core83Config(),
        inputs={
            "response_target_base": response_target_base,
            "response_target_base_metadata": response_target_base_metadata,
            "ctrl19_holdout": ctrl19_holdout,
            "ctrl19_holdout_metadata": ctrl19_holdout_metadata,
        },
        outputs=StageOutputs.model_validate(
            {
                "core83": output(
                    path="models/hopfield/core83.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "core83_metadata": output(
                    path="models/hopfield/core83.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )


def declare_core83_experiment(
    *,
    response_target_base: StageInputDraft,
    response_target_base_metadata: StageInputDraft,
    ctrl19_holdout: StageInputDraft,
    ctrl19_holdout_metadata: StageInputDraft,
) -> ExperimentDraft:
    """Declare one exact v1938 core83 reconstruction."""
    build_stage = core83_stage(
        response_target_base=response_target_base,
        response_target_base_metadata=response_target_base_metadata,
        ctrl19_holdout=ctrl19_holdout,
        ctrl19_holdout_metadata=ctrl19_holdout_metadata,
    )
    return experiment(
        experiment_id="k562_control_core_descriptor",
        variants=(
            variant(
                "historical_v1938",
                stages=(build_stage,),
                estimator=build_stage.outputs["core83"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
