"""Verify reusable, byte-pinned acquisition of primitive prior sources."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest
from viper.authoring import DownloadSpecDraft
from viper.http import BuiltinHttpImplementationSpec, CustomHttpDraft, EnvSecretRef
from viper.stages import StageContext

from rico.config import (
    FormPostConfig,
    GzipDecompressionConfig,
    PriorSourceRestoreConfig,
)
from rico.http import _persisted_response_headers, transfer_form_post
from rico.plans.priors.joung import declare_joung_tfatlas_experiment
from rico.plans.priors.sources import (
    declare_catalog_source_experiment,
    declare_form_post_source_file,
    declare_http_source_file,
    declare_source_acquisition_experiment,
)
from rico.priors.sources import (
    ParserInput,
    PrimitiveSource,
    PrimitiveSourceFile,
    PriorSourceCatalog,
    SourceRequest,
    TypedOutput,
    load_prior_source_catalog,
    write_prior_source_catalog,
)
from rico.stages.priors.sources import decompress_gzip_source, restore_prior_source


def _file(**updates: object) -> PrimitiveSourceFile:
    """Return one complete source-file fixture."""
    values: dict[str, object] = {
        "file_id": "records",
        "filename": "records.tsv",
        "media_type": "text/tab-separated-values",
        "sha256": "a" * 64,
        "bytes": 21,
        "request": {
            "method": "GET",
            "url": "https://example.org/releases/v1/records.tsv",
        },
    }
    values.update(updates)
    return PrimitiveSourceFile.model_validate(values)


def _source(*files: PrimitiveSourceFile) -> PrimitiveSource:
    """Return one primitive source consumed by two derived priors."""
    return PrimitiveSource(
        source_id="example_source",
        provider="Example Data Authority",
        version="v1",
        consumers=("prior_a", "prior_b"),
        files=files or (_file(),),
        parser=ParserInput(
            implementation="rico.domain.priors.example:parse",
            parameters={"minimum_score": 0.5},
        ),
        typed_outputs=(
            TypedOutput(role="typed_edges", media_type="application/x-parquet"),
        ),
    )


def test_catalog_round_trip_preserves_shared_source_authority(tmp_path: Path) -> None:
    """Keep one source identity while naming every derived prior consumer."""
    catalog = PriorSourceCatalog(
        scope="hopfield_family64_graph_sources",
        sources=(_source(),),
    )
    destination = tmp_path / "catalog.json"

    write_prior_source_catalog(destination, catalog)

    assert load_prior_source_catalog(destination) == catalog
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["sources"][0]["consumers"] == ["prior_a", "prior_b"]
    assert not destination.with_suffix(".json.tmp").exists()


def test_authenticated_raw_replay_uses_native_http_with_origin_scoped_credentials() -> (
    None
):
    """Keep private raw-response authentication outside the aria2 command line."""
    credential = EnvSecretRef.model_validate(
        {
            "variable": "RICO_DATA_TOKEN",
            "header": "authorization",
            "prefix": "Bearer ",
            "authorized_origins": [
                {"scheme": "https", "host": "example.org", "port": 443}
            ],
        }
    )
    file = _file(
        request={
            "method": "GET",
            "url": "https://example.org/releases/v1/records.tsv",
            "credentials": credential.model_dump(mode="json"),
        }
    )
    acquisition = declare_http_source_file(_source(file), file)
    assert isinstance(acquisition.spec, DownloadSpecDraft)
    assert isinstance(acquisition.spec.http, BuiltinHttpImplementationSpec)
    assert acquisition.spec.inputs["source"].credentials == credential
    assert acquisition.spec.inputs["source"].expected_body_sha256 == file.sha256


def test_hgnc_replay_preserves_original_response_and_provider_identity() -> None:
    """Use the sealed response without changing its biological release or content."""
    catalog = load_prior_source_catalog(Path("configs/priors/source_catalog.json"))
    hgnc = next(source for source in catalog.sources if source.source_id == "hgnc")
    file = hgnc.files[0]
    assert hgnc.version == "retrieved_2026_09_17"
    assert (
        file.sha256
        == "54b5b60ab82d1640a66e98fb4eec2f30ba5807c2d5c684150f17f72554cd39aa"
    )
    assert file.bytes == 33_129_110
    assert file.origin_url is not None
    assert "public-download-files/hgnc" in str(file.origin_url)
    assert "3491908d4c3fb6c48fd7951ec585062fce3dbb6eb2dd00508a4e10cdc8e8827e" in str(
        file.request.url
    )
    assert file.request.credentials is not None


def test_retained_graph_source_catalog_is_valid() -> None:
    """Keep every reviewed baseline and variant source executable."""
    repository_root = Path(__file__).resolve().parents[1]
    catalog = load_prior_source_catalog(
        repository_root / "configs" / "priors" / "source_catalog.json"
    )

    assert tuple(source.source_id for source in catalog.sources) == (
        "corum",
        "string",
        "joung_tfatlas",
        "dorothea_omnipath",
        "collectri",
        "hgnc",
        "jensen_compartments",
        "msigdb_hallmark",
        "apid",
        "biogrid",
        "complex_portal",
        "comppi_interactions",
        "comppi_localizations",
        "huri",
        "intact",
    )
    assert sum(len(source.files) for source in catalog.sources) == 17
    for source in catalog.sources:
        for source_file in source.files:
            if source_file.request.method == "GET":
                declare_http_source_file(source, source_file)

    declaration = declare_catalog_source_experiment(
        repository_root / "configs" / "priors" / "source_catalog.json",
        "string",
    )
    assert tuple(declaration.variants["canonical"].stages) == (
        "download_string_aliases",
        "download_string_links",
    )

    joung = declare_joung_tfatlas_experiment(
        repository_root / "configs" / "priors" / "source_catalog.json"
    )
    assert tuple(joung.variants["canonical"].stages) == (
        "download_joung_tfatlas_differentiated_h5ad_gzip",
        "download_joung_tfatlas_chip_targets",
        "decompress_joung_tfatlas",
    )
    supplement = joung.variants["canonical"].stages[
        "download_joung_tfatlas_chip_targets"
    ]
    assert isinstance(supplement.spec, DownloadSpecDraft)
    assert "us.aws.cdn.hf.co" in supplement.spec.policy.allowed_hosts
    assert "us.gcp.cdn.hf.co" in supplement.spec.policy.allowed_hosts


def test_source_status_covers_every_pinned_source() -> None:
    """Keep the live acquisition ledger aligned with the executable catalog."""
    repository_root = Path(__file__).resolve().parents[1]
    catalog = load_prior_source_catalog(
        repository_root / "configs" / "priors" / "source_catalog.json"
    )
    status = json.loads(
        (
            repository_root / "archive/evidence" / "priors" / "source_status.json"
        ).read_text(encoding="utf-8")
    )
    by_source = {item["source_id"]: item for item in status["sources"]}

    assert set(by_source) >= {source.source_id for source in catalog.sources}
    assert all(
        by_source[source.source_id]["gcs_verified"] for source in catalog.sources
    )
    assert by_source["uniprot"]["historical_relation"] == ("reproducible_modern_source")
    assert by_source["uniprot"]["run_id"] == "01M2QYQG16DQ46JCC53ZXA5KK4"


def test_rejects_duplicate_source_and_file_identities() -> None:
    """Prevent one declaration from silently overwriting another source or file."""
    with pytest.raises(ValueError, match="repeats a file_id"):
        _source(_file(), _file(filename="other.tsv"))
    with pytest.raises(ValueError, match="repeats a source_id"):
        PriorSourceCatalog(
            scope="hopfield_family64_graph_sources",
            sources=(_source(), _source()),
        )


def test_requires_complete_request_route() -> None:
    """Reject network requests without a URL and restores without an artifact URI."""
    with pytest.raises(ValueError, match="network requests require only url"):
        SourceRequest(method="GET")
    with pytest.raises(ValueError, match="restore requests require only restore_uri"):
        SourceRequest(method="restore")


def test_declares_native_viper_download_with_exact_byte_identity() -> None:
    """Bind a provider GET to its reviewed digest, byte count, and aria2 transport."""
    source = _source()
    declared = declare_http_source_file(source, source.files[0])

    assert isinstance(declared.spec, DownloadSpecDraft)
    request = declared.spec.inputs["source"]
    assert request.expected_body_sha256 == "a" * 64
    assert request.expected_body_bytes == 21
    assert request.version == "v1"
    assert declared.spec.policy.max_body_bytes == 21
    assert isinstance(declared.spec.http, CustomHttpDraft)


def test_one_source_with_two_files_declares_two_independent_stages() -> None:
    """Acquire each file independently while retaining one primitive source identity."""
    source = _source(
        _file(),
        _file(
            file_id="aliases",
            filename="aliases.tsv",
            sha256="b" * 64,
            bytes=13,
        ),
    )

    declaration = declare_source_acquisition_experiment(source)
    stages = declaration.variants["canonical"].stages

    assert tuple(stages) == (
        "download_example_source_records",
        "download_example_source_aliases",
    )


def test_form_post_source_keeps_provider_fields_in_stage_config() -> None:
    """Use one generic transport while retaining each provider's reviewed form."""
    source_file = _file(
        request={
            "method": "POST",
            "url": "https://example.org/export",
            "form": {"taxon": "9606"},
        }
    )

    declared = declare_form_post_source_file(_source(source_file), source_file)

    assert isinstance(declared.spec, DownloadSpecDraft)
    assert isinstance(declared.spec.http, CustomHttpDraft)
    assert declared.spec.http.config == FormPostConfig(form={"taxon": "9606"})
    assert getattr(transfer_form_post, "__viper_http__").id == "form_post"


def test_form_post_receipt_discards_transport_headers() -> None:
    """Persist representation identity without volatile server metadata."""
    assert _persisted_response_headers(
        {
            "Content-Type": "text/plain",
            "Content-Length": "13",
            "Date": "Thu, 17 Sep 2026 12:01:59 GMT",
            "Server": "example",
        }
    ) == {"content-type": "text/plain", "content-length": "13"}


def test_restore_verifies_before_atomic_publication(tmp_path: Path) -> None:
    """Publish restored bytes only after their reviewed size and digest both match."""
    retained = tmp_path / "retained.tsv"
    retained.write_bytes(b"gene_a\tgene_b\nA\tB\n")
    destination = tmp_path / "artifact" / "records.tsv"
    digest = hashlib.sha256(retained.read_bytes()).hexdigest()
    config = PriorSourceRestoreConfig(
        source_id="example_source",
        source_version="v1",
        expected_sha256=digest,
        expected_bytes=retained.stat().st_size,
    )
    context = StageContext(
        run_id="0" * 26,
        attempt_id=1,
        stage_id="restore_example_source",
        config=config,
        inputs={"retained_source": retained},
        outputs={"source": destination},
        metrics={},
        numpy_generators={},
    )

    restore_prior_source(context)

    assert destination.read_bytes() == retained.read_bytes()
    assert not destination.with_suffix(".tsv.tmp").exists()


def test_failed_restore_leaves_no_partial_output(tmp_path: Path) -> None:
    """Reject changed retained bytes before creating the final artifact path."""
    retained = tmp_path / "changed.tsv"
    retained.write_bytes(b"changed")
    destination = tmp_path / "artifact" / "records.tsv"
    context = StageContext(
        run_id="0" * 26,
        attempt_id=1,
        stage_id="restore_example_source",
        config=PriorSourceRestoreConfig(
            source_id="example_source",
            source_version="v1",
            expected_sha256="0" * 64,
            expected_bytes=retained.stat().st_size,
        ),
        inputs={"retained_source": retained},
        outputs={"source": destination},
        metrics={},
        numpy_generators={},
    )

    with pytest.raises(ValueError, match="SHA-256 changed"):
        restore_prior_source(context)

    assert not destination.exists()
    assert not destination.with_suffix(".tsv.tmp").exists()


def test_gzip_expansion_verifies_complete_output(tmp_path: Path) -> None:
    """Hash the expanded bytes before publishing the final source artifact."""
    compressed = tmp_path / "source.bin.gz"
    raw = b"reviewed source bytes\n" * 100
    with gzip.GzipFile(filename=compressed, mode="wb", mtime=0) as stream:
        stream.write(raw)
    destination = tmp_path / "artifact" / "source.bin"
    context = StageContext(
        run_id="0" * 26,
        attempt_id=1,
        stage_id="decompress_source",
        config=GzipDecompressionConfig(
            expected_sha256=hashlib.sha256(raw).hexdigest(),
            expected_bytes=len(raw),
        ),
        inputs={"compressed_source": compressed},
        outputs={"decompressed_source": destination},
        metrics={},
        numpy_generators={},
    )

    decompress_gzip_source(context)

    assert destination.read_bytes() == raw
    assert not destination.with_suffix(".bin.tmp").exists()
