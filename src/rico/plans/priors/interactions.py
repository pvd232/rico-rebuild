"""Declare the source-to-compressed interaction-family VIPER graph."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.outputs import OutputDraft, output
from viper.roles import DataRole

from rico.priors.interactions import (
    INTERACTION_SOURCES,
    CompressionConfig,
    CorumConfig,
    PpiUnionConfig,
    SourceIdentity,
)
from rico.priors.sources import load_prior_source_catalog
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


def interaction_stages(
    root: Path, inputs: Mapping[str, StageInputDraft]
) -> tuple[StageDraft, ...]:
    """Bind provider byte identities to the protein graph and CORUM regressors."""
    catalog = load_prior_source_catalog(root / "configs/priors/source_catalog.json")
    providers = {source.source_id: source for source in catalog.sources}
    identities = {}
    for name in (*INTERACTION_SOURCES, "comppi_localizations", "corum"):
        provider = providers[name]
        if len(provider.files) != 1:
            raise ValueError(f"{name} requires exactly one original provider file")
        source = provider.files[0]
        identities[name] = SourceIdentity(
            input_name=name,
            source_id=name,
            bytes=source.bytes,
            sha256=source.sha256,
        )
    study = declare_interaction_family_experiment(
        InteractionSourceArtifacts(
            gene_catalog=inputs["catalog"],
            request_manifest=inputs["request_manifest"],
            interaction_sources={
                name: inputs[name]
                for name in (*INTERACTION_SOURCES, "comppi_localizations")
            },
            corum_source=inputs["corum"],
        ),
        InteractionBuildConfigs(
            union=PpiUnionConfig(
                sources=tuple(
                    identities[name]
                    for name in (*INTERACTION_SOURCES, "comppi_localizations")
                )
            ),
            spectral=CompressionConfig(),
            corum=CorumConfig(source=identities["corum"]),
        ),
    )
    return tuple(study.variants["canonical"].stages.values())
