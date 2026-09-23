"""Declare the source-derived non-interaction family64 build graph."""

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
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.priors.family64 import (
    Family64Config,
    GeneFamilyConfig,
    JoungAtlasConfig,
    PathwayHallmarkConfig,
    SubcellularConfig,
)
from rico.priors.family64_mlp import Family64MLPConfig
from rico.stages.priors.family64 import (
    family64_mlp,
    family64_noninteraction,
    gene_family,
    joung_tfatlas,
    pathway_hallmark,
    subcellular,
)

Artifact = StageInputDraft


@dataclass(frozen=True)
class Family64SourceArtifacts:
    """Bind every source-derived artifact consumed by the Family64 graph."""

    gene_catalog: Artifact
    hgnc_complete_set: Artifact
    request_manifest: Artifact
    source_index: Artifact
    response_chunks: Mapping[str, Artifact]
    jensen_compartments: Artifact
    joung_h5ad: Artifact
    hallmark_gmt: Artifact
    protein_domains: Artifact
    corum: Artifact
    ppi_spectral: Artifact
    split_identity: Artifact
    coefficient_targets: Artifact


@dataclass(frozen=True)
class Family64BaselineArtifacts:
    """Bind optional historical or repeated-modern comparison artifacts."""

    gene_family_historical: Artifact | None = None
    gene_family_repeated: Artifact | None = None
    subcellular_historical: Artifact | None = None
    subcellular_repeated: Artifact | None = None
    pathway_hallmark_historical: Artifact | None = None
    pathway_hallmark_repeated: Artifact | None = None
    joung_tfatlas_repeated: Artifact | None = None
    family64_historical: Artifact | None = None
    family64_repeated: Artifact | None = None


def declare_noninteraction_family64_experiment(
    sources: Family64SourceArtifacts,
    baselines: Family64BaselineArtifacts = Family64BaselineArtifacts(),
    *,
    config: Family64Config | None = None,
) -> ExperimentDraft:
    """Declare four source builders and their FutureInputRef-bound 64D fusion."""
    selected = Family64Config() if config is None else config
    gene_family_stage = stage(
        gene_family,
        stage_id="build_gene_family",
        config=GeneFamilyConfig(),
        inputs={
            "gene_catalog": sources.gene_catalog,
            "hgnc_complete_set": sources.hgnc_complete_set,
            "request_manifest": sources.request_manifest,
            "source_index": sources.source_index,
            **{
                f"response_{request_id}": artifact
                for request_id, artifact in sorted(sources.response_chunks.items())
            },
            **_optional_input("historical", baselines.gene_family_historical),
            **_optional_input("repeated_modern", baselines.gene_family_repeated),
        },
        outputs=_prior_outputs("gene_family"),
    )
    subcellular_stage = stage(
        subcellular,
        stage_id="build_subcellular",
        config=SubcellularConfig(),
        inputs={
            "gene_catalog": sources.gene_catalog,
            "jensen_compartments": sources.jensen_compartments,
            **_optional_input("historical", baselines.subcellular_historical),
            **_optional_input("repeated_modern", baselines.subcellular_repeated),
        },
        outputs=_prior_outputs("subcellular"),
    )
    joung_stage = stage(
        joung_tfatlas,
        stage_id="build_joung_tfatlas",
        config=JoungAtlasConfig(),
        inputs={
            "gene_catalog": sources.gene_catalog,
            "joung_h5ad": sources.joung_h5ad,
            **_optional_input("repeated_modern", baselines.joung_tfatlas_repeated),
        },
        outputs=_prior_outputs("joung_tfatlas"),
    )
    hallmark_stage = stage(
        pathway_hallmark,
        stage_id="build_pathway_hallmark",
        config=PathwayHallmarkConfig(),
        inputs={
            "gene_catalog": sources.gene_catalog,
            "hallmark_gmt": sources.hallmark_gmt,
            **_optional_input("historical", baselines.pathway_hallmark_historical),
            **_optional_input("repeated_modern", baselines.pathway_hallmark_repeated),
        },
        outputs=_prior_outputs("pathway_hallmark"),
    )
    family_stage = stage(
        family64_noninteraction,
        stage_id="assemble_family64_noninteraction",
        config=selected,
        inputs={
            "gene_catalog": sources.gene_catalog,
            "gene_family": gene_family_stage.outputs["prior"],
            "protein_domains": sources.protein_domains,
            "subcellular": subcellular_stage.outputs["prior"],
            "corum": sources.corum,
            "pathway_hallmark": hallmark_stage.outputs["prior"],
            "ppi_spectral": sources.ppi_spectral,
            "joung_tfatlas": joung_stage.outputs["prior"],
            "split_identity": sources.split_identity,
            "coefficient_targets": sources.coefficient_targets,
            **_optional_input("historical", baselines.family64_historical),
            **_optional_input("repeated_modern", baselines.family64_repeated),
        },
        outputs=_prior_outputs("family64_noninteraction"),
    )
    return experiment(
        experiment_id="family64_noninteraction",
        variants=(
            variant(
                "canonical",
                stages=(
                    gene_family_stage,
                    subcellular_stage,
                    joung_stage,
                    hallmark_stage,
                    family_stage,
                ),
                estimator=family_stage.outputs["prior"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_noninteraction_family64_mlp_experiment(
    sources: Family64SourceArtifacts,
    *,
    config: Family64MLPConfig | None = None,
) -> ExperimentDraft:
    """Declare the source-derived non-linear MLP Family64 graph."""
    if config is None:
        config = Family64MLPConfig()

    gene_family_stage = stage(
        gene_family,
        stage_id="build_gene_family",
        config=GeneFamilyConfig(),
        inputs={
            "gene_catalog": sources.gene_catalog,
            "hgnc_complete_set": sources.hgnc_complete_set,
            "request_manifest": sources.request_manifest,
            "source_index": sources.source_index,
            **{
                f"chunk__{chunk_id}": artifact
                for chunk_id, artifact in sources.response_chunks.items()
            },
        },
        outputs=_prior_outputs("gene_family"),
    )
    subcellular_stage = stage(
        subcellular,
        stage_id="build_subcellular",
        config=SubcellularConfig(),
        inputs={
            "gene_catalog": sources.gene_catalog,
            "jensen_compartments": sources.jensen_compartments,
        },
        outputs=_prior_outputs("subcellular"),
    )
    joung_stage = stage(
        joung_tfatlas,
        stage_id="build_joung_tfatlas",
        config=JoungAtlasConfig(),
        inputs={
            "gene_catalog": sources.gene_catalog,
            "joung_h5ad": sources.joung_h5ad,
        },
        outputs=_prior_outputs("joung_tfatlas"),
    )
    hallmark_stage = stage(
        pathway_hallmark,
        stage_id="build_pathway_hallmark",
        config=PathwayHallmarkConfig(),
        inputs={
            "gene_catalog": sources.gene_catalog,
            "hallmark_gmt": sources.hallmark_gmt,
        },
        outputs=_prior_outputs("pathway_hallmark"),
    )
    family_stage = stage(
        family64_mlp,
        stage_id="assemble_family64_mlp",
        config=config,
        inputs={
            "gene_catalog": sources.gene_catalog,
            "gene_family": gene_family_stage.outputs["prior"],
            "protein_domains": sources.protein_domains,
            "subcellular": subcellular_stage.outputs["prior"],
            "corum": sources.corum,
            "pathway_hallmark": hallmark_stage.outputs["prior"],
            "ppi_spectral": sources.ppi_spectral,
            "joung_tfatlas": joung_stage.outputs["prior"],
            "split_identity": sources.split_identity,
            "coefficient_targets": sources.coefficient_targets,
        },
        outputs=_mlp_outputs("family64_mlp"),
    )
    return experiment(
        experiment_id="family64_mlp",
        variants=(
            variant(
                "canonical",
                stages=(
                    gene_family_stage,
                    subcellular_stage,
                    joung_stage,
                    hallmark_stage,
                    family_stage,
                ),
                estimator=family_stage.outputs["prior"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def _mlp_outputs(prior_id: str) -> StageOutputs:
    """Declare the two retained outputs for the MLP prior build."""
    return StageOutputs.model_validate(
        {
            "prior": output(
                path=f"priors/{prior_id}/{prior_id}.npz",
                loader=load_path,
                data_role="training",
            ),
            "metadata": output(
                path=f"priors/{prior_id}/{prior_id}.json",
                loader=load_path,
                data_role="training",
            ),
        }
    )


def _prior_outputs(prior_id: str) -> StageOutputs:
    """Declare the three retained outputs shared by every prior build."""
    return StageOutputs.model_validate(
        {
            "prior": output(
                path=f"priors/{prior_id}/{prior_id}.npz",
                loader=load_path,
                data_role="training",
            ),
            "metadata": output(
                path=f"priors/{prior_id}/{prior_id}.json",
                loader=load_path,
                data_role="training",
            ),
            "comparison": output(
                path=f"priors/{prior_id}/{prior_id}.comparison.json",
                loader=load_path,
                data_role="training",
            ),
        }
    )


def _optional_input(name: str, artifact: Artifact | None) -> dict[str, Artifact]:
    """Add one comparison input only when its retained artifact exists."""
    return {} if artifact is None else {name: artifact}
