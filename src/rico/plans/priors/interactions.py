"""Declare the source-to-compressed interaction-family VIPER graph."""

from __future__ import annotations

from collections.abc import Mapping

from viper.authoring import ExperimentDraft, experiment, replicate, stage, variant
from viper.benchmark import RunArtifactDraft
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.priors.interactions import CompressionConfig, CorumConfig, PpiUnionConfig
from rico.stages.priors.interactions import corum, ppi_spectral, ppi_union


def _outputs(root: str, names: tuple[str, ...]) -> StageOutputs:
    return StageOutputs.model_validate(
        {
            name: output(
                path=f"{root}/{name}.{'npz' if name not in {'metadata'} else 'json'}",
                loader=load_path,
                data_role="training",
            )
            for name in names
        }
    )


def declare_interaction_family_experiment(
    *,
    gene_catalog: RunArtifactDraft,
    request_manifest: RunArtifactDraft,
    interaction_sources: Mapping[str, RunArtifactDraft],
    corum_source: RunArtifactDraft,
    union_config: PpiUnionConfig,
    spectral_config: CompressionConfig,
    corum_config: CorumConfig,
) -> ExperimentDraft:
    """Connect primitive source artifacts to all three retained family arrays."""
    union = stage(
        ppi_union,
        stage_id="build_ppi_union",
        config=union_config,
        inputs={"gene_catalog": gene_catalog, **dict(interaction_sources)},
        outputs=_outputs("interactions/ppi_union", ("ppi_union", "edges", "metadata")),
    )
    spectral = stage(
        ppi_spectral,
        stage_id="compress_ppi_spectral",
        config=spectral_config,
        inputs={
            "ppi_union": union.outputs["ppi_union"],
            "ppi_union_metadata": union.outputs["metadata"],
        },
        outputs=_outputs("interactions/ppi_spectral", ("ppi_spectral", "metadata")),
    )
    complexes = stage(
        corum,
        stage_id="compress_corum",
        config=corum_config,
        inputs={
            "gene_catalog": gene_catalog,
            "request_manifest": request_manifest,
            corum_config.source.input_name: corum_source,
            "ppi_union_metadata": union.outputs["metadata"],
        },
        outputs=_outputs("interactions/corum", ("corum", "metadata")),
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
