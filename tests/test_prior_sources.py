"""Verify reusable, byte-pinned acquisition of primitive prior sources."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from rico.config import PriorSourceRestoreConfig
from rico.plans.priors.sources import (
    declare_catalog_source_experiment,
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
from rico.stages.priors.sources import restore_prior_source
from viper.authoring import DownloadSpecDraft
from viper.http import CustomHttpDraft
from viper.stages import StageContext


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
            implementation="rico.cell_types.k562.priors.example:parse",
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


def test_retained_graph_source_catalog_is_valid() -> None:
    """Keep the reviewed CORUM and STRING catalog executable."""
    repository_root = Path(__file__).resolve().parents[1]
    catalog = load_prior_source_catalog(
        repository_root / "evidence" / "priors" / "source_catalog.json"
    )

    assert tuple(source.source_id for source in catalog.sources) == (
        "corum",
        "string",
    )
    assert sum(len(source.files) for source in catalog.sources) == 3

    declaration = declare_catalog_source_experiment(
        repository_root / "evidence" / "priors" / "source_catalog.json",
        "string",
    )
    assert tuple(declaration.variants["canonical"].stages) == (
        "download_string_aliases",
        "download_string_links",
    )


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
