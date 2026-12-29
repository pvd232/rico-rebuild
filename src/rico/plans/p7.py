"""Connect the shared MIL training pipeline to the outcome-blind P7 replay."""

from __future__ import annotations

from collections.abc import Mapping

from viper.authoring import StageInputDraft, VariantDraft, stage, variant
from viper.outputs import output
from viper.roles import DataRole

from rico.plans.mil import declare_training_pipeline
from rico.stages.mil.config import MILTrainConfig
from rico.stages.mil.process_replay import replay_p7_selection


def process_variant(
    arm: str,
    inputs: Mapping[str, StageInputDraft],
    config: MILTrainConfig,
    *,
    levels: tuple[tuple[str, str], ...] = (),
) -> VariantDraft:
    """Replay the selected estimator and retain predictions for the separate scorer."""
    stages, training, prepared = declare_training_pipeline(inputs, config)
    replay = stage(
        replay_p7_selection,
        stage_id="replay_selected_p7",
        inputs={
            **{
                k: prepared[k]
                for k in (
                    "response_data",
                    "manifest",
                    "tune_truth",
                    "g_features",
                    "go_membership",
                )
                if k in prepared
            },
            "model": training.outputs["model"],
            "selection_predictions": training.outputs["selection_predictions"],
        },
        outputs={
            "hold_predictions": output(
                relative_path="hold_predictions.npz", data_role=DataRole.TEST
            ),
            "tune_diagnostics": output(
                relative_path="tune_diagnostics.json", data_role=DataRole.TUNE
            ),
        },
        file_access="declared",
        reuse="never",
    )
    return variant(
        arm,
        levels=levels,
        stages=(*stages, replay),
        estimator=training.outputs["model"],
    )
