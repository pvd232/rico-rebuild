"""Check that refreshing public sources never reads the historical workspace."""

from pathlib import Path

from viper.authoring import DownloadSpecDraft

from rico.commands.download_sources import publisher_stages


def test_publisher_requests_are_public() -> None:
    stages = publisher_stages(Path(__file__).resolve().parents[1])
    files = 0
    for stage in stages.values():
        spec = stage.spec
        assert isinstance(spec, DownloadSpecDraft)
        assert spec.inputs.keys() == spec.outputs.keys()
        files += len(spec.inputs)
        for request in spec.inputs.values():
            assert request.credentials is None
            if request.url.host == "storage.googleapis.com":
                assert (request.url.path or "").startswith(
                    "/public-download-files/hgnc/"
                )
            assert request.url.host != "raw.githubusercontent.com"
    assert files == 55


def test_txpert_and_uniprot_have_distinct_version_policies() -> None:
    stages = publisher_stages(Path(__file__).resolve().parents[1])
    split = stages["txpert"].spec
    assert isinstance(split, DownloadSpecDraft)
    assert split.policy.accepted_statuses == {206}
    request = split.inputs["txpert_deflate"]
    assert request.expected_body_bytes == 4557
    assert request.expected_body_sha256
    uniprot = stages["uniprot"].spec
    assert isinstance(uniprot, DownloadSpecDraft)
    assert len(uniprot.inputs) == 33
    for query in uniprot.inputs.values():
        assert query.url.host == "rest.uniprot.org"
        assert query.expected_body_sha256 is None
