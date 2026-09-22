"""Declare sparse graph refinement of response-informed Family64."""

from __future__ import annotations

from viper.authoring import ExperimentDraft, StageInputDraft, experiment, replicate, stage, variant
from viper.outputs import OutputDraft, StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.priors.graph_refine import GraphRefineConfig
from rico.stages.priors.graph_refine import graph_refine_family64


def declare_graph_refine_experiment(
    *,
    gene_catalog: StageInputDraft,
    family64: StageInputDraft,
    ppi_spectral: StageInputDraft,
    joung_tfatlas: StageInputDraft,
    coefficient_targets: StageInputDraft,
    config: GraphRefineConfig = GraphRefineConfig(),
) -> ExperimentDraft:
    """Train FIT-only graph attention and emit a drop-in Family64 artifact."""
    refinement = stage(
        graph_refine_family64,
        stage_id="graph_refine_family64",
        config=config,
        inputs={
            "gene_catalog": gene_catalog,
            "family64": family64,
            "ppi_spectral": ppi_spectral,
            "joung_tfatlas": joung_tfatlas,
            "coefficient_targets": coefficient_targets,
        },
        outputs=StageOutputs[OutputDraft](
            prior=output(
                path="graph_refine/family64.npz",
                loader=load_path,
                data_role="training",
            ),
            metadata=output(
                path="graph_refine/metadata.json",
                loader=load_path,
                data_role="training",
            ),
        ),
    )
    return experiment(
        experiment_id="k562_direct_svd_graph_refine",
        variants=(
            variant(
                "sparse_relation_attention",
                stages=(refinement,),
                estimator=refinement.outputs["prior"],
            ),
        ),
        replicates=(replicate(seed=123_457),),
    )
