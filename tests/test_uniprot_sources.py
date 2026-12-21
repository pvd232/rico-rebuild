"""Verify the catalog-bound UniProt feature-source collection."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from pydantic import HttpUrl, TypeAdapter
from viper.authoring import ComputationDraft, input
from viper.roles import DataRole

from rico.domain.identifiers import (
    UNIPROT_FIELDS,
    ExcludedProteinGene,
    ProteinGeneAccessions,
    UniProtFeatureRequestManifest,
    UniProtRequestChunk,
)
from rico.plans.priors.uniprot import declare_uniprot_source_experiment
from rico.priors.uniprot import (
    UniProtResponseChunkPin,
    UniProtResponsePinManifest,
    build_uniprot_source_index,
    load_uniprot_response_pins,
)
from rico.serialization import canonical_model_json_bytes
from rico.stages.priors.uniprot import UniProtSourceConfig

HEADER = (
    "Entry\tGene Ontology (molecular function)\t"
    "Gene Ontology (biological process)\t"
    "Gene Ontology (cellular component)\tKeywords\tPfam\tInterPro\n"
)
HTTP_URL = TypeAdapter(HttpUrl)


def _request_manifest() -> UniProtFeatureRequestManifest:
    accessions = ("P00001", "P00002", "P00003")
    accession_bytes = ("\n".join(accessions) + "\n").encode()
    chunks = (
        UniProtRequestChunk(
            chunk_index=0,
            request_id="chunk_000",
            accessions=("P00001", "P00002"),
            query="accession:(P00001 OR P00002)",
            url=HTTP_URL.validate_python(
                "https://rest.uniprot.org/uniprotkb/search?"
                "query=accession%3A%28P00001+OR+P00002%29&format=tsv&"
                "fields=accession%2Cgo_f%2Cgo_p%2Cgo_c%2Ckeyword%2Cxref_pfam%2C"
                "xref_interpro&size=2"
            ),
            fields=UNIPROT_FIELDS,
            size=2,
        ),
        UniProtRequestChunk(
            chunk_index=1,
            request_id="chunk_001",
            accessions=("P00003",),
            query="accession:(P00003)",
            url=HTTP_URL.validate_python(
                "https://rest.uniprot.org/uniprotkb/search?"
                "query=accession%3A%28P00003%29&format=tsv&"
                "fields=accession%2Cgo_f%2Cgo_p%2Cgo_c%2Ckeyword%2Cxref_pfam%2C"
                "xref_interpro&size=1"
            ),
            fields=UNIPROT_FIELDS,
            size=1,
        ),
    )
    return UniProtFeatureRequestManifest(
        catalog_sha256="a" * 64,
        catalog_gene_count=2057,
        protein_gene_count=1,
        gene_accessions=(
            ProteinGeneAccessions(hgnc_id="HGNC:1", accessions=accessions),
        ),
        excluded_genes=tuple(
            sorted(
                (
                    ExcludedProteinGene(
                        hgnc_id=f"HGNC:{index}",
                        symbol=f"G{index}",
                        biotype="RNA, long non-coding",
                    )
                    for index in range(2, 2058)
                ),
                key=lambda gene: gene.hgnc_id,
            )
        ),
        accessions=accessions,
        accession_list_sha256=hashlib.sha256(accession_bytes).hexdigest(),
        chunks=chunks,
    )


def _write_fixture(tmp_path: Path):
    manifest = _request_manifest()
    request_path = tmp_path / "requests.json"
    request_bytes = canonical_model_json_bytes(manifest)
    request_path.write_bytes(request_bytes)
    responses = {
        "chunk_000": HEADER + "P00002\t\t\t\t\t\t\nP00001\t\t\t\t\t\t\n",
        "chunk_001": HEADER,
    }
    response_paths = {}
    chunk_pins = []
    for request in manifest.chunks:
        payload = responses[request.request_id].encode()
        path = tmp_path / f"{request.request_id}.tsv"
        path.write_bytes(payload)
        response_paths[request.request_id] = path
        chunk_pins.append(
            UniProtResponseChunkPin(
                request_id=request.request_id,
                url=request.url,
                sha256=hashlib.sha256(payload).hexdigest(),
                bytes=len(payload),
            )
        )
    pins = UniProtResponsePinManifest(
        request_manifest_sha256=hashlib.sha256(request_bytes).hexdigest(),
        catalog_sha256=manifest.catalog_sha256,
        accession_list_sha256=manifest.accession_list_sha256,
        fields=UNIPROT_FIELDS,
        chunks=tuple(chunk_pins),
    )
    pin_path = tmp_path / "pins.json"
    pin_path.write_bytes(canonical_model_json_bytes(pins))
    return manifest, request_path, pin_path, response_paths


def _request_input():
    return input(
        "request_manifest",
        path="inputs/k562/uniprot_feature_requests.json",
        data_role=DataRole.TRAIN,
    )


def test_source_index_records_complete_and_missing_accessions(tmp_path: Path) -> None:
    """Accept requested rows and retain an explicit missing-accession ledger."""
    _, request_path, pin_path, responses = _write_fixture(tmp_path)

    index = build_uniprot_source_index(
        request_path, load_uniprot_response_pins(pin_path), responses
    )

    assert index.requested_accession_count == 3
    assert index.returned_accession_count == 2
    assert index.missing_accessions == ("P00003",)
    assert index.chunks[0].returned_accessions == ("P00001", "P00002")


def test_source_index_rejects_unrequested_accession(tmp_path: Path) -> None:
    """Stop a provider response from silently widening the accession universe."""
    _, request_path, pin_path, responses = _write_fixture(tmp_path)
    path = responses["chunk_000"]
    payload = path.read_text().replace("P00002", "P99999").encode()
    path.write_bytes(payload)
    pins = UniProtResponsePinManifest.model_validate_json(pin_path.read_bytes())
    changed = pins.model_copy(
        update={
            "chunks": (
                pins.chunks[0].model_copy(
                    update={
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "bytes": len(payload),
                    }
                ),
                pins.chunks[1],
            )
        }
    )
    pin_path.write_bytes(canonical_model_json_bytes(changed))

    with pytest.raises(ValueError, match="unrequested accessions"):
        build_uniprot_source_index(
            request_path, load_uniprot_response_pins(pin_path), responses
        )


def test_plan_declares_one_download_per_response_pin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep source retrieval separate from the terminal coverage validator."""
    _, _, pin_path, _ = _write_fixture(tmp_path)

    monkeypatch.chdir(tmp_path)
    experiment = declare_uniprot_source_experiment(
        request_manifest=_request_input(),
        response_pin_path=Path(pin_path.name),
    )

    stages = experiment.variants["canonical"].stages
    assert set(stages) == {
        "download_uniprot_chunk_000",
        "download_uniprot_chunk_001",
        "index_uniprot_sources",
    }
    index = stages["index_uniprot_sources"].spec
    assert isinstance(index, ComputationDraft)
    assert isinstance(index.config, UniProtSourceConfig)
    assert index.input_roots == "download"
    assert "response_pins" not in index.inputs
    assert index.config.response_pins == load_uniprot_response_pins(pin_path)


def test_publisher_refresh_requires_complete_coverage(tmp_path: Path) -> None:
    """A missing accession would otherwise erase a gene's terms silently."""
    _, requests, _, responses = _write_fixture(tmp_path)
    with pytest.raises(ValueError, match="P00003"):
        build_uniprot_source_index(requests, None, responses)
    path = responses["chunk_001"]
    path.write_text(HEADER + "P00003\t\t\t\t\t\t\n")
    index = build_uniprot_source_index(requests, None, responses)
    assert index.returned_accession_count == 3
    assert index.chunks[1].sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
