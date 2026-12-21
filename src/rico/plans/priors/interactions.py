"""Declare the source-to-compressed interaction-family VIPER graph."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from viper.authoring import (
    ExperimentDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.outputs import OutputDraft, output
from viper.roles import DataRole

from rico.priors.interactions import CompressionConfig, CorumConfig, PpiUnionConfig
from rico.stages.priors.interactions import corum, ppi_spectral, ppi_union


@dataclass(frozen=True)
class InteractionSourceArtifacts:
    """Map provider files to the genes and UniProt accessions in the K562 catalog."""

    gene_catalog: StageInputDraft
    request_manifest: StageInputDraft
    interaction_sources: Mapping[str, StageInputDraft]
    corum_source: StageInputDraft


@dataclass(frozen=True)
class InteractionBuildConfigs:
    """Bind the three immutable interaction-stage configurations."""

    union: PpiUnionConfig
    spectral: CompressionConfig
    corum: CorumConfig


def _outputs(root: str, names: tuple[str, ...]) -> dict[str, OutputDraft]:
    return {
        name: output(
            relative_path=f"{root}/{name}.{'json' if name == 'metadata' else 'npz'}",
            data_role=DataRole.TRAIN,
        )
        for name in names
    }


def declare_interaction_family_experiment(
    sources: InteractionSourceArtifacts,
    configs: InteractionBuildConfigs,
) -> ExperimentDraft:
    """Build the interaction matrix and align its SVD and CORUM columns to the same gene rows."""
    union = stage(
        ppi_union,
        stage_id="build_ppi_union",
        config=configs.union,
        inputs={
            "gene_catalog": sources.gene_catalog,
            "request_manifest": sources.request_manifest,
            **dict(sources.interaction_sources),
        },
        outputs=_outputs("interactions/ppi_union", ("ppi_union", "edges", "metadata")),
        input_roots="download",
    )
    spectral = stage(
        ppi_spectral,
        stage_id="compress_ppi_spectral",
        config=configs.spectral,
        inputs={
            "ppi_union": union.outputs["ppi_union"],
            "ppi_union_metadata": union.outputs["metadata"],
        },
        outputs=_outputs("interactions/ppi_spectral", ("ppi_spectral", "metadata")),
        input_roots="download",
    )
    complexes = stage(
        corum,
        stage_id="compress_corum",
        config=configs.corum,
        inputs={
            "gene_catalog": sources.gene_catalog,
            "request_manifest": sources.request_manifest,
            configs.corum.source.input_name: sources.corum_source,
            "ppi_union_metadata": union.outputs["metadata"],
        },
        outputs=_outputs("interactions/corum", ("corum", "metadata")),
        input_roots="download",
    )
    return experiment(
        experiment_id="interaction_family",
        variants=(
            variant(
                "canonical",
                stages=(union, spectral, complexes),
                estimator=spectral.outputs["ppi_spectral"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
