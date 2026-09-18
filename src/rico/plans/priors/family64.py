"""Declare the source-derived non-interaction family64 build graph."""

from __future__ import annotations

from collections.abc import Mapping

from viper.authoring import (
    ExperimentDraft,
    StageDraftOutputRef,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.priors.family64 import (
    Family64Config,
    GeneFamilyConfig,
    JoungAtlasConfig,
    PathwayHallmarkConfig,
    SubcellularConfig,
)
from rico.stages.priors.family64 import (
    family64_noninteraction,
    gene_family,
    joung_tfatlas,
    pathway_hallmark,
    subcellular,
)

Artifact = RunArtifactDraft | StageDraftOutputRef


def declare_noninteraction_family64_experiment(
    *,
    gene_catalog: Artifact,
    hgnc_complete_set: Artifact,
    request_manifest: Artifact,
    source_index: Artifact,
    response_chunks: Mapping[str, Artifact],
    jensen_compartments: Artifact,
    joung_h5ad: Artifact,
    hallmark_gmt: Artifact,
    protein_domains: Artifact,
    corum: Artifact,
    ppi_spectral: Artifact,
    split_identity: Artifact,
    coefficient_targets: Artifact,
    historical_gene_family: Artifact | None = None,
    repeated_gene_family: Artifact | None = None,
    historical_subcellular: Artifact | None = None,
    repeated_subcellular: Artifact | None = None,
    historical_pathway_hallmark: Artifact | None = None,
    repeated_pathway_hallmark: Artifact | None = None,
    repeated_joung_tfatlas: Artifact | None = None,
    historical_family64: Artifact | None = None,
    repeated_family64: Artifact | None = None,
) -> ExperimentDraft:
    """Declare four source builders and their FutureInputRef-bound 64D fusion."""
    gene_family_stage = stage(
        gene_family,
        stage_id="build_gene_family",
        config=GeneFamilyConfig(),
        inputs={
            "gene_catalog": gene_catalog,
            "hgnc_complete_set": hgnc_complete_set,
            "request_manifest": request_manifest,
            "source_index": source_index,
            **{
                f"response_{request_id}": artifact
                for request_id, artifact in sorted(response_chunks.items())
            },
            **_optional_input("historical", historical_gene_family),
            **_optional_input("repeated_modern", repeated_gene_family),
        },
        outputs=_prior_outputs("gene_family"),
    )
    subcellular_stage = stage(
        subcellular,
        stage_id="build_subcellular",
        config=SubcellularConfig(),
        inputs={
            "gene_catalog": gene_catalog,
            "jensen_compartments": jensen_compartments,
            **_optional_input("historical", historical_subcellular),
            **_optional_input("repeated_modern", repeated_subcellular),
        },
        outputs=_prior_outputs("subcellular"),
    )
    joung_stage = stage(
        joung_tfatlas,
        stage_id="build_joung_tfatlas",
        config=JoungAtlasConfig(),
        inputs={
            "gene_catalog": gene_catalog,
            "joung_h5ad": joung_h5ad,
            **_optional_input("repeated_modern", repeated_joung_tfatlas),
        },
        outputs=_prior_outputs("joung_tfatlas"),
    )
    hallmark_stage = stage(
        pathway_hallmark,
        stage_id="build_pathway_hallmark",
        config=PathwayHallmarkConfig(),
        inputs={
            "gene_catalog": gene_catalog,
            "hallmark_gmt": hallmark_gmt,
            **_optional_input("historical", historical_pathway_hallmark),
            **_optional_input("repeated_modern", repeated_pathway_hallmark),
        },
        outputs=_prior_outputs("pathway_hallmark"),
    )
    family_stage = stage(
        family64_noninteraction,
        stage_id="assemble_family64_noninteraction",
        config=Family64Config(),
        inputs={
            "gene_catalog": gene_catalog,
            "gene_family": gene_family_stage.outputs["prior"],
            "protein_domains": protein_domains,
            "subcellular": subcellular_stage.outputs["prior"],
            "corum": corum,
            "pathway_hallmark": hallmark_stage.outputs["prior"],
            "ppi_spectral": ppi_spectral,
            "joung_tfatlas": joung_stage.outputs["prior"],
            "split_identity": split_identity,
            "coefficient_targets": coefficient_targets,
            **_optional_input("historical", historical_family64),
            **_optional_input("repeated_modern", repeated_family64),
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
