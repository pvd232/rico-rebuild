"""Declare Hopfield input reconstruction from original-source measurements."""

from __future__ import annotations

from collections.abc import Mapping

from viper.authoring import StageDraft, StageInputDraft, stage
from viper.outputs import StageOutputs

from rico.plans.mil import artifact
from rico.stages.hopfield.sources import source_dataset
from rico.stages.response_sources import benchmark_truth


def declare_hopfield_source_pipeline(
    inputs: Mapping[str, StageInputDraft],
) -> tuple[StageDraft, StageDraft]:
    """Assemble inputs from the saved dictionary and isolate benchmark truth."""
    if set(inputs) != {
        "population_responses",
        "partitions",
        "control_components",
        "control_state",
        "raw_atlas",
        "slim_atlas",
        "family",
        "catalog",
        "dictionary",
    }:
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
        outputs=StageOutputs(
            **{
                name: artifact(f"dataset/{name}.{extension}", "validation")
                for name, extension in (
                    ("responses", "pt"),
                    ("queries", "pt"),
                    ("validation", "pt"),
                    ("split", "json"),
                    ("family", "pt"),
                    ("catalog", "json"),
                )
            }
        ),
        input_roots="download",
        reuse="verified",
    )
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
        outputs=StageOutputs(
            truth=artifact("truth/hold.npz", "benchmark"),
            split=artifact("truth/hold_split.npz", "benchmark"),
        ),
        input_roots="download",
        reuse="verified",
    )
    return dataset, truth
