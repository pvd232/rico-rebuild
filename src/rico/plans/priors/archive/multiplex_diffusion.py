"""Declare the VIPER pipeline for Multiplex Graph Diffusion and Family64 Fusion."""

from __future__ import annotations

from dataclasses import dataclass

from viper.authoring import (
    ExperimentDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.outputs import OutputDraft, StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.priors.family64 import Family64Config
from rico.priors.family64_mlp import Family64MLPConfig
from rico.stages.priors.family64 import family64_mlp, family64_noninteraction
from rico.stages.priors.graph_diffusion import (
    MultiplexGraphConfig,
    build_multiplex_graph_diffusion,
)

Artifact = StageInputDraft


@dataclass(frozen=True)
class MultiplexSourceArtifacts:
    """Bind every upstream canonical artifact needed by multiplex diffusion and family64."""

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
    curated_grn_edges: Artifact | None = None


def declare_multiplex_diffusion_experiment(
    sources: MultiplexSourceArtifacts,
    diffusion_config: MultiplexGraphConfig = MultiplexGraphConfig(),
    family_config: Family64Config | None = None,
    experiment_id: str = "k562_multiplex_graph_diffusion_and_family64",
) -> ExperimentDraft:
    """Declare the coupled multiplex graph diffusion and response-informed family64 fusion."""
    if family_config is None:
        family_config = Family64Config(
            dimensions=64,
            source_names=(
                "gene_family",
                "protein_domains",
                "subcellular",
                "corum",
                "pathway_hallmark",
                "ppi_spectral",
                "grn_ppr_src",
                "grn_ppr_snk",
                "grn_ripple",
            ),
            penalties={
                "gene_family": 1.0,
                "protein_domains": 1.0,
                "subcellular": 1.0,
                "corum": 1.0,
                "pathway_hallmark": 1.0,
                "ppi_spectral": 0.25,
                "grn_ppr_src": 1.0,
                "grn_ppr_snk": 1.0,
                "grn_ripple": 1.0,
            },
            ridge_scale=10_000.0,
        )

    # 1. Multiplex Graph Diffusion Stage
    diffusion_stage = stage(
        build_multiplex_graph_diffusion,
        stage_id="build_multiplex_graph_diffusion",
        config=diffusion_config,
        inputs={
            "gene_catalog": sources.gene_catalog,
            "gene_family": sources.gene_family,
            "ppi_spectral": sources.ppi_spectral,
            "joung_tfatlas": sources.joung_tfatlas,
            **_optional_input("curated_grn_edges", sources.curated_grn_edges),
        },
        outputs=StageOutputs[OutputDraft](
            ppr_src=output(
                path="priors/grn_ppr_src.npz",
                loader=load_path,
                data_role="training",
            ),
            ppr_snk=output(
                path="priors/grn_ppr_snk.npz",
                loader=load_path,
                data_role="training",
            ),
            ripple=output(
                path="priors/grn_ripple.npz",
                loader=load_path,
                data_role="training",
            ),
            metadata=output(
                path="priors/multiplex_diffusion_metadata.json",
                loader=load_path,
                data_role="training",
            ),
        ),
    )

    # 2. Family64 Multiplex Fusion Stage
    family_stage = stage(
        family64_noninteraction,
        stage_id="build_multiplex_family64",
        config=family_config,
        inputs={
            "gene_catalog": sources.gene_catalog,
            "gene_family": sources.gene_family,
            "protein_domains": sources.protein_domains,
            "subcellular": sources.subcellular,
            "corum": sources.corum,
            "pathway_hallmark": sources.pathway_hallmark,
            "ppi_spectral": sources.ppi_spectral,
            "grn_ppr_src": diffusion_stage.outputs["ppr_src"],
            "grn_ppr_snk": diffusion_stage.outputs["ppr_snk"],
            "grn_ripple": diffusion_stage.outputs["ripple"],
            "split_identity": sources.split_identity,
            "coefficient_targets": sources.coefficient_targets,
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
            comparison=output(
                path="family64/comparison.json",
                loader=load_path,
                data_role="training",
            ),
        ),
    )

    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "multiplex_closed_form",
                stages=(diffusion_stage, family_stage),
                estimator=family_stage.outputs["prior"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_multiplex_mlp_diffusion_experiment(
    sources: MultiplexSourceArtifacts,
    diffusion_config: MultiplexGraphConfig = MultiplexGraphConfig(),
    family_config: Family64MLPConfig | None = None,
) -> ExperimentDraft:
    """Declare multiplex graph diffusion coupled with non-linear MLP Family64 fusion."""
    if family_config is None:
        family_config = Family64MLPConfig(
            dimensions=64,
            source_names=(
                "gene_family",
                "protein_domains",
                "subcellular",
                "corum",
                "pathway_hallmark",
                "ppi_spectral",
                "grn_ppr_src",
                "grn_ppr_snk",
                "grn_ripple",
            ),
            hidden_dims=(512, 256),
            dropout=0.10,
            learning_rate=1.0e-3,
            max_epochs=200,
            patience=25,
            batch_size=64,
        )

    # 1. Multiplex Graph Diffusion Stage
    diffusion_stage = stage(
        build_multiplex_graph_diffusion,
        stage_id="build_multiplex_graph_diffusion",
        config=diffusion_config,
        inputs={
            "gene_catalog": sources.gene_catalog,
            "gene_family": sources.gene_family,
            "ppi_spectral": sources.ppi_spectral,
            "joung_tfatlas": sources.joung_tfatlas,
            **_optional_input("curated_grn_edges", sources.curated_grn_edges),
        },
        outputs=StageOutputs[OutputDraft](
            ppr_src=output(
                path="priors/grn_ppr_src.npz",
                loader=load_path,
                data_role="training",
            ),
            ppr_snk=output(
                path="priors/grn_ppr_snk.npz",
                loader=load_path,
                data_role="training",
            ),
            ripple=output(
                path="priors/grn_ripple.npz",
                loader=load_path,
                data_role="training",
            ),
            metadata=output(
                path="priors/multiplex_diffusion_metadata.json",
                loader=load_path,
                data_role="training",
            ),
        ),
    )

    # 2. MLP Family64 Multiplex Fusion Stage
    family_stage = stage(
        family64_mlp,
        stage_id="build_multiplex_family64_mlp",
        config=family_config,
        inputs={
            "gene_catalog": sources.gene_catalog,
            "gene_family": sources.gene_family,
            "protein_domains": sources.protein_domains,
            "subcellular": sources.subcellular,
            "corum": sources.corum,
            "pathway_hallmark": sources.pathway_hallmark,
            "ppi_spectral": sources.ppi_spectral,
            "grn_ppr_src": diffusion_stage.outputs["ppr_src"],
            "grn_ppr_snk": diffusion_stage.outputs["ppr_snk"],
            "grn_ripple": diffusion_stage.outputs["ripple"],
            "split_identity": sources.split_identity,
            "coefficient_targets": sources.coefficient_targets,
        },
        outputs=StageOutputs[OutputDraft](
            prior=output(
                path="family64_mlp/family64.npz",
                loader=load_path,
                data_role="training",
            ),
            metadata=output(
                path="family64_mlp/metadata.json",
                loader=load_path,
                data_role="training",
            ),
        ),
    )

    return experiment(
        experiment_id="k562_multiplex_graph_diffusion_and_family64_mlp",
        variants=(
            variant(
                "multiplex_mlp",
                stages=(diffusion_stage, family_stage),
                estimator=family_stage.outputs["prior"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def _optional_input(name: str, artifact: Artifact | None) -> dict[str, Artifact]:
    """Bind one optional source artifact when the variant declares it."""
    return {} if artifact is None else {name: artifact}
