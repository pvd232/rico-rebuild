"""Declare Hopfield input reconstruction from original-source measurements."""

from __future__ import annotations

from collections.abc import Mapping

from viper.authoring import StageDraft, StageInputDraft, stage

from rico.plans.mil import artifact
from rico.stages.hopfield.sources import source_dataset
from rico.stages.response_sources import benchmark_truth


def declare_hopfield_source_pipeline(
    inputs: Mapping[str, StageInputDraft],
    *,
    rebuild_truth: bool = True,
) -> tuple[StageDraft, ...]:
    """Assemble inputs from the saved dictionary and isolate benchmark truth."""
    required = {
        "population_responses",
        "partitions",
        "control_components",
        "dictionary",
        "family",
        "catalog",
    }
    with_atlas = required | {"raw_atlas", "slim_atlas", "control_state"}
    if set(inputs) != with_atlas and (rebuild_truth or set(inputs) != required):
        raise ValueError("Hopfield source reconstruction input names differ")
    dataset = stage(
        source_dataset,
        stage_id="build_hopfield_dataset",
        inputs={
            name: inputs[name]
            for name in (
                "population_responses",
                "partitions",
                "control_components",
                "dictionary",
                "family",
                "catalog",
            )
        },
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
        input_roots="download",
        reuse="verified",
    )
    if not rebuild_truth:
        return (dataset,)
    truth = stage(
        benchmark_truth,
        stage_id="build_benchmark_truth",
        inputs={
            name: inputs[name]
            for name in (
                "raw_atlas",
                "slim_atlas",
                "control_state",
                "population_responses",
                "partitions",
            )
        },
        outputs={
            "truth": artifact("truth/hold.npz", "benchmark"),
            "split": artifact("truth/hold_split.npz", "benchmark"),
        },
        input_roots="download",
        reuse="verified",
    )
    return dataset, truth
