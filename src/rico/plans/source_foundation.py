"""Connect original K562, GEARS, HGNC and UniProt downloads to shared model axes."""

from __future__ import annotations

from collections.abc import Mapping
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
from viper.outputs import output
from viper.roles import DataRole

from rico.plans.atlas_foundation import (
    declare_atlas_build_pipeline,
    declare_atlas_pipeline,
)
from rico.plans.gene_panels import declare_gene_panel_pipeline
from rico.plans.identifiers import (
    declare_gene_catalog_build_pipeline,
    declare_gene_catalog_pipeline,
)
from rico.plans.priors.uniprot import (
    declare_uniprot_index,
    declare_uniprot_source_pipeline,
)
from rico.priors.uniprot import load_uniprot_response_pins
from rico.stages.priors.gene_annotations import gene_annotations


def declare_source_foundation(
    *,
    source_catalog: Path,
    uniprot_pins: Path,
    raw_atlas: StageInputDraft | None = None,
) -> dict[str, StageDraft]:
    """Build the shared inputs for predicting K562 perturbation responses.

    HGNC IDs identify perturbation rows. The control and response panels
    identify expression columns independently, since a measured gene need
    not be a perturbation target. Both panels index the same raw atlas.
    """
    if raw_atlas is None:
        stages = declare_atlas_pipeline()
        atlas_input = stages["download_k562_gwps"].outputs["raw_atlas"]
    else:
        stages = declare_atlas_build_pipeline(raw_atlas)
        atlas_input = raw_atlas
    stages.update(
        declare_gene_panel_pipeline(
            raw_atlas=atlas_input,
            cell_qc=stages["select_cells"].outputs["cell_qc"],
            use_bami_exclusions=True,
        )
    )
    # Target identities come from the raw cell labels. Filtering cells or
    # normalizing expression cannot change which targets enter the catalog.
    stages.update(
        declare_gene_catalog_pipeline(
            raw_atlas=atlas_input,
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
    responses = {
        f"response_{name.removeprefix('download_uniprot_')}": producer.outputs["source"]
        for name, producer in stages.items()
        if name.startswith("download_uniprot_")
    }
    stages["build_gene_annotations"] = annotation_stage(
        catalog,
        stages["index_uniprot_sources"],
        stages["download_hgnc_complete_set"].outputs["source"],
        responses,
    )
    return stages


def publisher_annotations(
    atlas: StageInputDraft,
    hgnc: StageInputDraft,
    responses: Mapping[str, StageInputDraft],
) -> dict[str, StageDraft]:
    """Resolve the atlas targets and annotate them using one set of publisher downloads."""
    stages = declare_gene_catalog_build_pipeline(
        raw_atlas=atlas, hgnc_complete_set=hgnc
    )
    catalog = stages["build_k562_gene_catalog"]
    index = declare_uniprot_index(
        {"request_manifest": catalog.outputs["uniprot_request_manifest"], **responses},
        pins=None,
    )
    stages["index_uniprot_sources"] = index
    stages["build_gene_annotations"] = annotation_stage(catalog, index, hgnc, responses)
    return stages


def annotation_stage(
    catalog: StageDraft,
    index: StageDraft,
    hgnc: StageInputDraft,
    responses: Mapping[str, StageInputDraft],
) -> StageDraft:
    """Use the same HGNC records for gene identities and group membership."""
    return stage(
        gene_annotations,
        stage_id="build_gene_annotations",
        inputs={
            "catalog": catalog.outputs["gene_catalog"],
            "request_manifest": catalog.outputs["uniprot_request_manifest"],
            "source_index": index.outputs["source_index"],
            "hgnc_complete_set": hgnc,
            **responses,
        },
        outputs={
            "memberships": output(
                relative_path="priors/gene_annotations/memberships.npz",
                data_role=DataRole.TRAIN,
            ),
            "metadata": output(
                relative_path="priors/gene_annotations/metadata.json",
                data_role=DataRole.TRAIN,
            ),
        },
        input_roots="download",
    )


def declare_source_foundation_experiment(
    experiment_id: str,
    *,
    source_catalog: Path,
    uniprot_pins: Path,
    raw_atlas: StageInputDraft | None = None,
) -> ExperimentDraft:
    """Declare one shared original-source foundation for the MIL and Hopfield models."""
    stages = declare_source_foundation(
        source_catalog=source_catalog,
        uniprot_pins=uniprot_pins,
        raw_atlas=raw_atlas,
    )
    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=stages["build_gene_annotations"].outputs["memberships"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
