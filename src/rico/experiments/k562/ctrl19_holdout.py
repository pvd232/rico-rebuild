"""Declare held-out ctrl19 estimation from fitted control state."""

from viper.authoring import (
    ExperimentDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.domain.k562.ctrl19_holdout import Ctrl19HoldoutConfig
from rico.stages.k562.ctrl19_holdout import ctrl19_holdout


def declare_ctrl19_holdout_experiment(
    *,
    control_state: StageInputDraft,
    perturbation_splits: StageInputDraft,
    family64: StageInputDraft,
    config: Ctrl19HoldoutConfig,
) -> ExperimentDraft:
    prediction = stage(
        ctrl19_holdout,
        stage_id="predict_ctrl19_holdout",
        config=config,
        inputs={
            "control_state": control_state,
            "perturbation_splits": perturbation_splits,
            "family64": family64,
        },
        outputs=StageOutputs.model_validate(
            {
                "ctrl19_holdout": output(
                    path="control_state/ctrl19_holdout.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "ctrl19_holdout_metadata": output(
                    path="control_state/ctrl19_holdout.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )
    return experiment(
        experiment_id="k562_control_state_holdout",
        variants=(
            variant(
                "canonical",
                stages=(prediction,),
                estimator=prediction.outputs["ctrl19_holdout"],
            ),
        ),
        replicates=(replicate(seed=config.seed),),
    )
