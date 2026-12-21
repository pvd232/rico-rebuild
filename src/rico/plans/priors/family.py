"""Build the gene-by-term matrix and fit the shared response coordinates."""

from collections.abc import Mapping
from typing import Literal

from viper.authoring import StageDraft, StageInputDraft, stage

from rico.plans.mil import artifact
from rico.priors.supervised_family import BASE_RIDGE
from rico.stages.priors.family import FamilyFitConfig, annotation_family
from rico.stages.priors.gene_annotations import gene_annotations


def declare_annotation_family(
    annotations: Mapping[str, StageInputDraft],
    measurements: Mapping[str, StageInputDraft],
    *,
    device: Literal["cpu", "cuda"],
    penalty: float = BASE_RIDGE,
) -> tuple[StageDraft, StageDraft]:
    """Use the same catalog for the annotation rows and the perturbation labels.

    The annotation stage receives only database files. The regression stage
    receives the split order and FIT response coordinates. Neither stage
    receives measured TUNE or HOLD responses.
    """
    matrix = stage(
        gene_annotations,
        stage_id="build_gene_annotations",
        inputs=annotations,
        outputs={
            "memberships": artifact("memberships.npz"),
            "metadata": artifact("metadata.json"),
        },
        input_roots="download",
        reuse="verified",
    )
    family = declare_family_fit(
        {
            "memberships": matrix.outputs["memberships"],
            "annotation_metadata": matrix.outputs["metadata"],
            "catalog": annotations["catalog"],
            "response_geometry": measurements["response_geometry"],
            "partitions": measurements["partitions"],
        },
        device=device,
        penalty=penalty,
    )
    return matrix, family


FAMILY_INPUTS = {
    "memberships",
    "annotation_metadata",
    "catalog",
    "response_geometry",
    "partitions",
}


def declare_family_fit(
    inputs: Mapping[str, StageInputDraft],
    *,
    device: Literal["cpu", "cuda"],
    penalty: float = BASE_RIDGE,
) -> StageDraft:
    """Fit response coordinates from a gene-by-term matrix and FIT responses."""
    if set(inputs) != FAMILY_INPUTS:
        raise ValueError(
            "Family64 requires the annotation matrix, metadata, catalog, response geometry and split"
        )
    return stage(
        annotation_family,
        stage_id="fit_main_family64",
        config=FamilyFitConfig(device=device, penalty=penalty),
        inputs=inputs,
        outputs={"family": artifact("family/main_family64.pt", "validation")},
        input_roots="download",
        reuse="verified",
    )
