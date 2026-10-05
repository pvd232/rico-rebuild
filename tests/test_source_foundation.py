"""Verify transitive source relationships in the shared original-source preparation."""

from pathlib import Path

from viper.authoring import DownloadSpecDraft, StageDraftOutputRef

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
