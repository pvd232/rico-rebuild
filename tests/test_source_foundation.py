"""Verify transitive source relationships in the shared original-source preparation."""

from pathlib import Path

from viper.authoring import DownloadSpecDraft, StageDraftOutputRef, input
from viper.roles import DataRole

from rico.plans.source_foundation import declare_source_foundation


def test_source_foundation_contains_only_original_downloads_and_builds() -> None:
    """Require every build input to follow an earlier declared producer to a download."""
    stages = declare_source_foundation(
        source_catalog=Path("configs/priors/source_catalog.json"),
        uniprot_pins=Path("configs/priors/uniprot_feature_sources.json"),
    )
    completed = set()
    downloaded_hosts = set()
    for name, stage in stages.items():
        if isinstance(stage.spec, DownloadSpecDraft):
            downloaded_hosts.update(
                request.url.host for request in stage.spec.inputs.values()
            )
        else:
            assert stage.spec.input_roots == "download", name
            for value in stage.spec.inputs.values():
                assert isinstance(value, StageDraftOutputRef), (name, value)
                assert value.producer.stage_id in completed, name
        completed.add(name)
    assert downloaded_hosts == {
        "ndownloader.figshare.com",
        "dataverse.harvard.edu",
        "raw.githubusercontent.com",
        "storage.googleapis.com",
        "rest.uniprot.org",
    }
    assert "download_mil_dependency" not in stages
    assert "download_hopfield_responses" not in stages
    assert "response_pins" not in stages["index_uniprot_sources"].spec.inputs


def test_source_foundation_reuses_raw_download_without_reusing_prepared_data() -> None:
    """Rebuild QC, atlas and panels while preserving the original download reference."""
    source = input(
        "raw_atlas",
        path="inputs/original/K562_essential_raw_singlecell_01.h5ad",
        data_role=DataRole.TRAIN,
    )
    stages = declare_source_foundation(
        source_catalog=Path("configs/priors/source_catalog.json"),
        uniprot_pins=Path("configs/priors/uniprot_feature_sources.json"),
        raw_atlas=source,
    )
    assert "download_k562_gwps" not in stages
    assert stages["select_cells"].spec.inputs["raw_atlas"] == source
    assert stages["build_slim_atlas"].spec.inputs["raw_atlas"] == source
    assert stages["build_gene_panels"].spec.inputs["raw_atlas"] == source
    assert (
        stages["build_k562_gene_catalog"].spec.inputs["slim_atlas"]
        == (stages["build_slim_atlas"].outputs["slim_atlas"])
    )
    for producer in stages.values():
        if not isinstance(producer.spec, DownloadSpecDraft):
            assert producer.spec.input_roots == "download"
