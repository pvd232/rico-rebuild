"""Declare Hopfield input reconstruction from original-source measurements."""

from __future__ import annotations

from collections.abc import Mapping

from viper.authoring import StageDraft, StageInputDraft, stage

from rico.plans.mil import artifact
from rico.plans.response_sources import declare_benchmark_truth
from rico.stages.hopfield.sources import source_dataset

HOPFIELD_SOURCES = (
    "population_responses",
    "partitions",
    "control_components",
    "dictionary",
    "family",
    "catalog",
)


def declare_hopfield_source_pipeline(
    inputs: Mapping[str, StageInputDraft],
    *,
    rebuild_truth: bool = True,
    zero_shift: bool = False,
    recovered_axis: bool = False,
) -> tuple[StageDraft, ...]:
    """Assemble inputs from the saved dictionary and isolate benchmark truth."""
    required = set(HOPFIELD_SOURCES)
    if zero_shift:
        required.remove("control_components")
    with_atlas = required | {"raw_atlas", "slim_atlas", "control_state"}
    if set(inputs) != with_atlas and (rebuild_truth or set(inputs) != required):
        raise ValueError("Hopfield source reconstruction input names differ")
    dataset = stage(
        source_dataset,
        stage_id="build_hopfield_dataset",
        inputs={name: inputs[name] for name in HOPFIELD_SOURCES if name in required},
        outputs={
            name: artifact(f"dataset/{name}.{extension}", "validation")
            for name, extension in (
                ("responses", "pt"),
                ("queries", "pt"),
                ("validation", "pt"),
                ("split", "json"),
                ("family", "pt"),
                ("catalog", "json"),
            )
        },
        input_roots="any" if recovered_axis else "download",
        reuse="verified",
    )
    if not rebuild_truth:
        return (dataset,)
    if recovered_axis:
        raise ValueError("Declare HOLD truth separately for recovered-axis transfer")
    truth = declare_benchmark_truth(
        raw_atlas=inputs["raw_atlas"],
        slim_atlas=inputs["slim_atlas"],
        control_state=inputs["control_state"],
        population_responses=inputs["population_responses"],
        partitions=inputs["partitions"],
    )
    return dataset, truth
