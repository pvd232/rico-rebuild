"""Declare protein-domain construction from catalog-bound UniProt artifacts."""

from __future__ import annotations

from collections.abc import Mapping

from viper.authoring import (
    ExperimentDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.outputs import output
from viper.roles import DataRole

from rico.config import ProteinDomainConfig
from rico.stages.priors.protein_domains import protein_domains


def declare_protein_domain_experiment(
    *,
    gene_catalog: StageInputDraft,
    request_manifest: StageInputDraft,
    source_index: StageInputDraft,
    response_chunks: Mapping[str, StageInputDraft],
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
        outputs={
            "protein_domains": output(
                relative_path="protein_domains/protein_domains.npz",
                data_role=DataRole.TRAIN,
            ),
            "metadata": output(
                relative_path="protein_domains/protein_domains.json",
                data_role=DataRole.TRAIN,
            ),
        },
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
