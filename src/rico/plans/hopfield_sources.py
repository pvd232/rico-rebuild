"""Declare Hopfield input reconstruction from original-source measurements."""

from __future__ import annotations

from collections.abc import Mapping

from viper.authoring import StageDraft, StageInputDraft, stage
from viper.outputs import StageOutputs

from rico.config import ResponseProgramBankConfig
from rico.plans.mil import artifact
from rico.stages.hopfield.sources import response_dictionary, source_dataset
from rico.stages.response_sources import benchmark_truth


def declare_hopfield_source_pipeline(
    inputs: Mapping[str, StageInputDraft],
) -> tuple[StageDraft, StageDraft, StageDraft]:
    """Fit the dictionary, assemble response inputs and isolate benchmark truth."""
    if set(inputs) != {
        "population_responses",
        "partitions",
        "control_components",
        "control_state",
        "raw_atlas",
        "slim_atlas",
        "family",
        "catalog",
    }:
        raise ValueError("Hopfield source reconstruction input names differ")
    dictionary = stage(
        response_dictionary,
        stage_id="fit_hopfield_dictionary",
        config=ResponseProgramBankConfig(refit_scope="fit_only"),
        inputs={name: inputs[name] for name in ("population_responses", "partitions")},
        outputs=StageOutputs(
            dictionary=artifact("responses/dictionary.pt", "validation")
        ),
        input_roots="download",
        reuse="verified",
    )
    dataset = stage(
        source_dataset,
        stage_id="build_hopfield_dataset",
        inputs={
            **{
                name: inputs[name]
                for name in ("population_responses", "partitions", "control_components")
            },
            "dictionary": dictionary.outputs["dictionary"],
        },
        outputs=StageOutputs(
            **{
                name: artifact(f"dataset/{name}.{extension}", "validation")
                for name, extension in (
                    ("responses", "pt"),
                    ("queries", "pt"),
                    ("validation", "pt"),
                    ("split", "json"),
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
    return dictionary, dataset, truth
