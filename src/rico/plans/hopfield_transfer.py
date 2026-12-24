"""Declare the matched target-cell Hopfield transfer experiment without HOLD scoring."""

from collections.abc import Mapping
from typing import Literal

from viper.authoring import (
    ExperimentDraft,
    StageInputDraft,
    experiment,
    replicate,
    variant,
)

from rico.plans.asymmetric_hopfield import declare_hopfield_training
from rico.plans.hopfield_sources import declare_hopfield_source_pipeline
from rico.stages.hopfield.config import HopfieldTrainConfig
from rico.stages.hopfield.family import TransferQueryConfig


def declare_transfer_fit(
    inputs: Mapping[str, StageInputDraft],
    *,
    experiment_id: str,
    representation: Literal["family64", "graph_on", "graph_off"],
    source_cell_line: Literal["k562", "rpe1"],
    seed: int,
) -> ExperimentDraft:
    """Reuse the native stage graph; source queries never supply target response values."""
    (dataset,) = declare_hopfield_source_pipeline(
        inputs, rebuild_truth=False, zero_shift=True, recovered_axis=True
    )
    config = HopfieldTrainConfig(
        seed=seed,
        epochs=50,
        tune_interval=50,
        candidate_counts=(1600,),
        temperature_rules=(("fixed_070", {"fixed": 0.07}),),
    )
    transfer = (
        TransferQueryConfig(
            source_cell_line="k562",
            target_cell_line="rpe1",
            representation=representation,
        )
        if source_cell_line == "k562"
        else None
    )
    if source_cell_line == "rpe1" and representation != "family64":
        raise ValueError("Target-native baseline uses its own Family64 fit")
    stages, training, _, _ = declare_hopfield_training(
        dataset.outputs, config=config, transfer=transfer, recovered_axis=True
    )
    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "baseline",
                stages=(dataset, *stages),
                estimator=training.outputs["model"],
            ),
        ),
        replicates=(replicate(seed=seed),),
    )
