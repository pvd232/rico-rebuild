"""Connect original K562, GEARS, HGNC and UniProt downloads to shared model axes."""

from __future__ import annotations

from pathlib import Path

from viper.authoring import (
    BuildSpecDraft,
    ExperimentDraft,
    StageDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.outputs import StageOutputs

from rico.plans.atlas_foundation import declare_atlas_pipeline
from rico.plans.gene_panels import declare_gene_panel_pipeline
from rico.plans.identifiers import declare_gene_catalog_pipeline
from rico.plans.mil import artifact
from rico.plans.priors.uniprot import declare_uniprot_source_pipeline
from rico.priors.uniprot import load_uniprot_response_pins
from rico.stages.priors.modern_annotations import modern_annotations


def declare_source_foundation(
    *,
    source_catalog: Path,
    uniprot_pins: Path,
) -> dict[str, StageDraft]:
    """Build cell selection, gene panels and canonical identities from provider bytes."""
    stages = declare_atlas_pipeline()
    stages.update(
        declare_gene_panel_pipeline(
            raw_atlas=stages["download_k562_gwps"].outputs["raw_atlas"],
            cell_qc=stages["select_cells"].outputs["cell_qc"],
        )
    )
    stages.update(
        declare_gene_catalog_pipeline(
            slim_atlas=stages["build_slim_atlas"].outputs["slim_atlas"],
            source_catalog_path=source_catalog,
        )
    )
    stages.update(
        declare_uniprot_source_pipeline(
            request_manifest=stages["build_k562_gene_catalog"].outputs[
                "uniprot_request_manifest"
            ],
            pins=load_uniprot_response_pins(uniprot_pins),
        )
    )
    catalog = stages["build_k562_gene_catalog"]
    if not isinstance(catalog.spec, BuildSpecDraft):
        raise TypeError("Gene catalog producer must be a build stage")
    responses = {
        f"response_{name.removeprefix('download_uniprot_')}": producer.outputs["source"]
        for name, producer in stages.items()
        if name.startswith("download_uniprot_")
    }
    stages["build_modern_annotations"] = stage(
        modern_annotations,
        stage_id="build_modern_annotations",
        inputs={
            "catalog": catalog.outputs["gene_catalog"],
            "request_manifest": catalog.outputs["uniprot_request_manifest"],
            "source_index": stages["index_uniprot_sources"].outputs["source_index"],
            "hgnc_complete_set": catalog.spec.inputs["hgnc_complete_set"],
            **responses,
        },
        outputs=StageOutputs(
            memberships=artifact("priors/modern_annotations/memberships.npz"),
            metadata=artifact("priors/modern_annotations/metadata.json"),
        ),
        input_roots="download",
    )
    return stages


def declare_source_foundation_experiment(
    experiment_id: str,
    *,
    source_catalog: Path,
    uniprot_pins: Path,
) -> ExperimentDraft:
    """Declare one shared original-source foundation for the MIL and Hopfield models."""
    stages = declare_source_foundation(
        source_catalog=source_catalog,
        uniprot_pins=uniprot_pins,
    )
    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=stages["build_modern_annotations"].outputs["memberships"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
