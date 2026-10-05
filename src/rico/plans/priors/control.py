"""Connect biological control priors to the separate Family64 and MLP fits."""

from __future__ import annotations

from collections.abc import Mapping

from viper.authoring import StageDraft, StageInputDraft, stage
from viper.outputs import StageOutputs

from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig
from rico.plans.mil import artifact
from rico.priors.family64 import GeneFamilyConfig
from rico.stages.priors.control import (
    control_distribution,
    control_family,
    control_shifts,
)
from rico.stages.priors.control_annotations import control_annotations


def declare_control_reconstruction(
    inputs: Mapping[str, StageInputDraft],
    annotation_sources: Mapping[str, StageInputDraft],
) -> tuple[StageDraft, StageDraft, StageDraft, StageDraft]:
    """Persist each fitted control representation under its producing stage."""
    names = (
        "catalog",
        "main_family",
        "response_geometry",
        "partitions",
        "ppi_spectral",
        "grn_ppr_src",
        "corum",
    )
    if set(inputs) != set(names) | {"control_state", "population_responses"}:
        raise ValueError("Control reconstruction input names differ")
    if not {"catalog", "request_manifest", "source_index", "hgnc_complete_set"} <= set(
        annotation_sources
    ):
        raise ValueError(
            "Control annotation sources require original HGNC and UniProt downloads"
        )
    annotations = stage(
        control_annotations,
        stage_id="build_control_gene_family",
        config=GeneFamilyConfig(),
        inputs=annotation_sources,
        outputs=StageOutputs(
            gene_family=artifact("control/gene_family.npz", "training"),
            metadata=artifact("control/gene_family.json", "training"),
        ),
        input_roots="download",
        reuse="verified",
    )
    family = stage(
        control_family,
        stage_id="fit_control_family64",
        inputs={
            **{name: inputs[name] for name in names},
            "gene_family": annotations.outputs["gene_family"],
        },
        outputs=StageOutputs(
            family=artifact("control/family64.npz", "validation"),
            metadata=artifact("control/family64.json", "validation"),
        ),
        input_roots="download",
        reuse="verified",
    )
    distribution = stage(
        control_distribution,
        stage_id="fit_control_distribution",
        config=Ctrl19HoldoutConfig(device="cuda", refit_scope="fit_only"),
        inputs={
            "family": family.outputs["family"],
            "control_state": inputs["control_state"],
            "partitions": inputs["partitions"],
        },
        outputs=StageOutputs(
            predictions=artifact("control/distribution.npz", "validation"),
            metadata=artifact("control/distribution.json", "validation"),
        ),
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
        outputs=StageOutputs(
            control_components=artifact("control/components.pt", "validation")
        ),
        input_roots="download",
        reuse="verified",
    )
    return annotations, family, distribution, shifts
