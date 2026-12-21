"""Connect biological control priors to the separate Family64 and MLP fits."""

from __future__ import annotations

from collections.abc import Mapping

from viper.authoring import StageDraft, StageInputDraft, stage

from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig
from rico.plans.mil import artifact
from rico.stages.priors.control import (
    control_distribution,
    control_family,
    control_shift_baselines,
    control_shifts,
)


def declare_control_reconstruction(
    inputs: Mapping[str, StageInputDraft],
    *,
    predictor: Ctrl19HoldoutConfig = Ctrl19HoldoutConfig(device="cuda"),
) -> tuple[StageDraft, StageDraft, StageDraft, StageDraft]:
    """Predict control states and fit gene expression corrections on FIT.

    The main and control regressions use the same gene annotations. Only
    the control regression adds protein interactions and complex membership.
    """
    names = (
        "catalog",
        "gene_annotations",
        "main_family",
        "response_geometry",
        "partitions",
        "ppi_spectral",
        "corum",
    )
    if set(inputs) != set(names) | {"control_state", "population_responses"}:
        raise ValueError("Control reconstruction input names differ")
    family = stage(
        control_family,
        stage_id="fit_control_family64",
        inputs={name: inputs[name] for name in names},
        outputs={
            "family": artifact("control/family64.npz", "validation"),
            "metadata": artifact("control/family64.json", "validation"),
        },
        input_roots="download",
        reuse="verified",
    )
    distribution = stage(
        control_distribution,
        stage_id="fit_control_distribution",
        config=predictor,
        inputs={
            "family": family.outputs["family"],
            "control_state": inputs["control_state"],
            "partitions": inputs["partitions"],
        },
        outputs={
            "predictions": artifact("control/distribution.npz", "validation"),
            "metadata": artifact("control/distribution.json", "validation"),
        },
        input_roots="download",
        reuse="verified",
    )
    shifts = stage(
        control_shifts,
        stage_id="fit_control_shifts",
        inputs={
            "family": family.outputs["family"],
            "distribution": distribution.outputs["predictions"],
            "population_responses": inputs["population_responses"],
            "partitions": inputs["partitions"],
        },
        outputs={"control_components": artifact("control/components.pt", "validation")},
        input_roots="download",
        reuse="verified",
    )
    baselines = stage(
        control_shift_baselines,
        stage_id="fit_control_shift_baselines",
        inputs={
            "control_components": shifts.outputs["control_components"],
            "family": family.outputs["family"],
            "population_responses": inputs["population_responses"],
            "partitions": inputs["partitions"],
        },
        outputs={
            "direct_ridge": artifact("control/direct_ridge.pt", "validation"),
            "zero": artifact("control/zero.pt", "validation"),
        },
        input_roots="download",
        reuse="verified",
    )
    return family, distribution, shifts, baselines
