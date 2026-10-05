"""Declare protein-domain construction from catalog-bound UniProt artifacts."""

from __future__ import annotations

from collections.abc import Mapping

from viper.authoring import ExperimentDraft, experiment, replicate, stage, variant
from viper.benchmark import RunArtifactDraft
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import ProteinDomainConfig
from rico.stages.priors.protein_domains import protein_domains


def declare_protein_domain_experiment(
    *,
    gene_catalog: RunArtifactDraft,
    request_manifest: RunArtifactDraft,
    source_index: RunArtifactDraft,
    response_chunks: Mapping[str, RunArtifactDraft],
) -> ExperimentDraft:
    """Declare one canonical protein-domain matrix build."""
    build_stage = stage(
        protein_domains,
        stage_id="build_protein_domains",
        config=ProteinDomainConfig(),
        inputs={
            "gene_catalog": gene_catalog,
            "request_manifest": request_manifest,
            "source_index": source_index,
            **{
                f"response_{request_id}": artifact
                for request_id, artifact in sorted(response_chunks.items())
            },
        },
        outputs=StageOutputs.model_validate(
            {
                "protein_domains": output(
                    path="protein_domains/protein_domains.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "metadata": output(
                    path="protein_domains/protein_domains.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )
    return experiment(
        experiment_id="protein_domains",
        variants=(
            variant(
                "canonical",
                stages=(build_stage,),
                estimator=build_stage.outputs["protein_domains"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
