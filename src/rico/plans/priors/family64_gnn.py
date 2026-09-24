"""Declare the graph-convolutional family64 VIPER experiment."""

from __future__ import annotations

from dataclasses import dataclass

from viper.authoring import (
    ExperimentDraft,
    StageInputDraft,
    experiment,
    replicate,
    variant,
)
from viper.authoring import stage as viper_stage
from viper.outputs import OutputDraft, StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.priors.family64_gnn import Family64GNNConfig
from rico.stages.priors.family64_gnn import family64_gnn

Artifact = StageInputDraft


@dataclass(frozen=True)
class GraphFamily64SourceArtifacts:
    """Bind source artifacts for the graph-convolutional family64 producer."""

    gene_catalog: Artifact
    gene_family: Artifact
    protein_domains: Artifact
    subcellular: Artifact
    corum: Artifact
    pathway_hallmark: Artifact
    ppi_spectral: Artifact
    joung_tfatlas: Artifact
    split_identity: Artifact
    coefficient_targets: Artifact
    grn_ppr_src: Artifact | None = None
    grn_ppr_snk: Artifact | None = None
    grn_ripple: Artifact | None = None
    curated_grn_edges: Artifact | None = None


def declare_graph_family64_experiment(
    sources: GraphFamily64SourceArtifacts,
    config: Family64GNNConfig = Family64GNNConfig(),
    experiment_id: str = "k562_graph_family64",
) -> ExperimentDraft:
    """Declare one stage that emits the standard family64 artifact schema."""
    stage = viper_stage(
        family64_gnn,
        stage_id="build_multiplex_family64",
        config=config,
        inputs={
            "gene_catalog": sources.gene_catalog,
            "gene_family": sources.gene_family,
            "protein_domains": sources.protein_domains,
            "subcellular": sources.subcellular,
            "corum": sources.corum,
            "pathway_hallmark": sources.pathway_hallmark,
            "ppi_spectral": sources.ppi_spectral,
            "joung_tfatlas": sources.joung_tfatlas,
            "split_identity": sources.split_identity,
            "coefficient_targets": sources.coefficient_targets,
            **_optional_input("grn_ppr_src", sources.grn_ppr_src),
            **_optional_input("grn_ppr_snk", sources.grn_ppr_snk),
            **_optional_input("grn_ripple", sources.grn_ripple),
            **_optional_input("curated_grn_edges", sources.curated_grn_edges),
        },
        outputs=StageOutputs[OutputDraft](
            prior=output(
                path="family64/family64.npz",
                loader=load_path,
                data_role="training",
            ),
            metadata=output(
                path="family64/metadata.json",
                loader=load_path,
                data_role="training",
            ),
        ),
    )
    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "graph_family64", stages=(stage,), estimator=stage.outputs["prior"]
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def _optional_input(name: str, artifact: Artifact | None) -> dict[str, Artifact]:
    """Bind one optional source artifact when present."""
    return {} if artifact is None else {name: artifact}
