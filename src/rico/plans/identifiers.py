"""Declare HGNC acquisition and the canonical K562 gene-identity build."""

from __future__ import annotations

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
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole

from rico.plans.priors.sources import declare_http_source_file
from rico.priors.sources import PrimitiveSource, load_prior_source_catalog
from rico.stages.identifiers import gene_catalog


def declare_gene_catalog_build_pipeline(
    *,
    slim_atlas: StageInputDraft,
    hgnc_complete_set: StageInputDraft,
) -> dict[str, StageDraft]:
    """Declare one build from the accepted atlas and verified HGNC bytes."""
    catalog = stage(
        gene_catalog,
        stage_id="build_k562_gene_catalog",
        config=BuildConfig(),
        inputs={
            "slim_atlas": slim_atlas,
            "hgnc_complete_set": hgnc_complete_set,
        },
        outputs={
            "gene_catalog": output(
                relative_path="gene_catalog.json",
                data_role=DataRole.TRAIN,
            ),
            "perturbation_identity_map": output(
                relative_path="perturbation_identity_map.json",
                data_role=DataRole.TRAIN,
            ),
            "uniprot_request_manifest": output(
                relative_path="uniprot_feature_requests.json",
                data_role=DataRole.TRAIN,
            ),
        },
        input_roots="download",
    )
    return {"build_k562_gene_catalog": catalog}


def declare_gene_catalog_pipeline(
    *,
    slim_atlas: StageInputDraft,
    source_catalog_path: Path,
) -> dict[str, StageDraft]:
    """Declare pinned HGNC acquisition followed by K562 identity construction."""
    source = _hgnc_source(source_catalog_path)
    if len(source.files) != 1:
        raise ValueError("HGNC source must declare exactly one complete-set file")
    acquisition = declare_http_source_file(source, source.files[0])
    acquisition_id = acquisition.stage_id
    if acquisition_id is None:
        raise ValueError("HGNC acquisition stage requires an identifier")
    return {
        acquisition_id: acquisition,
        **declare_gene_catalog_build_pipeline(
            slim_atlas=slim_atlas,
            hgnc_complete_set=acquisition.outputs["source"],
        ),
    }


def declare_gene_catalog_experiment(
    *,
    slim_atlas: StageInputDraft,
    source_catalog_path: Path,
) -> ExperimentDraft:
    """Declare the source-to-canonical K562 identity experiment."""
    stages = declare_gene_catalog_pipeline(
        slim_atlas=slim_atlas,
        source_catalog_path=source_catalog_path,
    )
    catalog = stages["build_k562_gene_catalog"]
    return experiment(
        experiment_id="k562_gene_catalog",
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=catalog.outputs["gene_catalog"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_gene_catalog_build_experiment(
    *,
    slim_atlas: StageInputDraft,
    hgnc_complete_set: StageInputDraft,
) -> ExperimentDraft:
    """Declare identity construction from two completed source runs."""
    stages = declare_gene_catalog_build_pipeline(
        slim_atlas=slim_atlas,
        hgnc_complete_set=hgnc_complete_set,
    )
    catalog = stages["build_k562_gene_catalog"]
    return experiment(
        experiment_id="k562_gene_catalog_build",
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=catalog.outputs["gene_catalog"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def _hgnc_source(source_catalog_path: Path) -> PrimitiveSource:
    """Select the single HGNC primitive source from the reviewed catalog."""
    catalog = load_prior_source_catalog(source_catalog_path)
    matches = tuple(source for source in catalog.sources if source.source_id == "hgnc")
    if len(matches) != 1:
        raise ValueError("source catalog must contain exactly one HGNC source")
    return matches[0]
