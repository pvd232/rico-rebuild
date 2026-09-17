"""Validate pinned UniProt feature responses for the K562 gene catalog."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from rico.cell_types.k562.identifiers import (
    UNIPROT_FIELDS,
    UniProtFeatureRequestManifest,
)

UNIPROT_RESPONSE_COLUMNS = (
    "Entry",
    "Gene Ontology (molecular function)",
    "Gene Ontology (biological process)",
    "Gene Ontology (cellular component)",
    "Keywords",
    "Pfam",
    "InterPro",
)


class UniProtSourceModel(BaseModel):
    """Reject unknown fields in retained UniProt source records."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class UniProtResponseChunkPin(UniProtSourceModel):
    """Pin the exact body returned for one catalog-derived request chunk."""

    request_id: str = Field(
        pattern=r"^chunk_\d{3}$",
        description="Request chunk whose exact response body is pinned.",
    )
    url: HttpUrl = Field(
        description="Complete UniProt request URL used for this chunk."
    )
    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the complete TSV response body.",
    )
    bytes: int = Field(
        gt=0,
        description="Byte count of the complete TSV response body.",
    )


class UniProtResponsePinManifest(UniProtSourceModel):
    """Bind immutable UniProt response bodies to one identity request manifest."""

    schema_version: Literal[1] = 1
    request_manifest_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the exact identity-produced request manifest bytes.",
    )
    catalog_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Gene-catalog digest copied from the request manifest.",
    )
    accession_list_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Requested-accession digest copied from the request manifest.",
    )
    fields: tuple[str, ...] = Field(
        description="Ordered UniProt fields requested from every response chunk.",
    )
    chunks: tuple[UniProtResponseChunkPin, ...] = Field(
        min_length=1,
        description="Response bodies ordered by their request chunk.",
    )

    @model_validator(mode="after")
    def validate_chunks(self) -> Self:
        """Require the fixed fields and one consecutive response pin per chunk."""
        if self.fields != UNIPROT_FIELDS:
            raise ValueError("response-pin fields differ from the identity contract")
        expected_ids = tuple(f"chunk_{index:03d}" for index in range(len(self.chunks)))
        if tuple(chunk.request_id for chunk in self.chunks) != expected_ids:
            raise ValueError("response pins must have consecutive ordered request IDs")
        return self


class UniProtResponseChunkIndex(UniProtSourceModel):
    """Record the accession coverage observed in one verified response body."""

    request_id: str = Field(pattern=r"^chunk_\d{3}$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(gt=0)
    requested_accessions: tuple[str, ...]
    returned_accessions: tuple[str, ...]
    missing_accessions: tuple[str, ...]


class UniProtFeatureSourceIndex(UniProtSourceModel):
    """Summarize the exact UniProt source collection and its accession coverage."""

    schema_version: Literal[1] = 1
    request_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    catalog_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    accession_list_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    requested_accession_count: int = Field(gt=0)
    returned_accession_count: int = Field(ge=0)
    missing_accessions: tuple[str, ...]
    chunks: tuple[UniProtResponseChunkIndex, ...] = Field(min_length=1)


def load_uniprot_response_pins(path: Path) -> UniProtResponsePinManifest:
    """Load and validate one machine-readable UniProt response-pin manifest."""
    return UniProtResponsePinManifest.model_validate_json(path.read_text("utf-8"))


def build_uniprot_source_index(
    request_manifest_path: Path,
    response_pin_path: Path,
    response_paths: Mapping[str, Path],
) -> UniProtFeatureSourceIndex:
    """Validate all response bodies against one identity-produced request set."""
    request_bytes = request_manifest_path.read_bytes()
    request_manifest = UniProtFeatureRequestManifest.model_validate_json(request_bytes)
    pins = load_uniprot_response_pins(response_pin_path)
    request_digest = hashlib.sha256(request_bytes).hexdigest()
    if pins.request_manifest_sha256 != request_digest:
        raise ValueError("response pins belong to a different request manifest")
    if pins.catalog_sha256 != request_manifest.catalog_sha256:
        raise ValueError("response pins belong to a different gene catalog")
    if pins.accession_list_sha256 != request_manifest.accession_list_sha256:
        raise ValueError("response pins belong to a different accession universe")
    if len(pins.chunks) != len(request_manifest.chunks):
        raise ValueError("response-pin count differs from request chunk count")
    if set(response_paths) != {chunk.request_id for chunk in request_manifest.chunks}:
        raise ValueError("response paths do not exactly cover the request chunks")

    indexed_chunks: list[UniProtResponseChunkIndex] = []
    all_returned: list[str] = []
    all_missing: list[str] = []
    for request, pin in zip(request_manifest.chunks, pins.chunks, strict=True):
        if pin.request_id != request.request_id or pin.url != request.url:
            raise ValueError(f"response pin differs from request {request.request_id}")
        response_path = response_paths[request.request_id]
        response_bytes = response_path.read_bytes()
        if len(response_bytes) != pin.bytes:
            raise ValueError(f"response byte count changed for {request.request_id}")
        if hashlib.sha256(response_bytes).hexdigest() != pin.sha256:
            raise ValueError(f"response SHA-256 changed for {request.request_id}")
        returned = _read_response_accessions(response_path)
        extras = sorted(set(returned).difference(request.accessions))
        if extras:
            raise ValueError(
                f"response {request.request_id} returned unrequested accessions: {extras}"
            )
        missing = tuple(sorted(set(request.accessions).difference(returned)))
        indexed_chunks.append(
            UniProtResponseChunkIndex(
                request_id=request.request_id,
                sha256=pin.sha256,
                bytes=pin.bytes,
                requested_accessions=request.accessions,
                returned_accessions=returned,
                missing_accessions=missing,
            )
        )
        all_returned.extend(returned)
        all_missing.extend(missing)

    if len(all_returned) != len(set(all_returned)):
        raise ValueError("one UniProt accession was returned by multiple chunks")
    return UniProtFeatureSourceIndex(
        request_manifest_sha256=request_digest,
        catalog_sha256=request_manifest.catalog_sha256,
        accession_list_sha256=request_manifest.accession_list_sha256,
        requested_accession_count=len(request_manifest.accessions),
        returned_accession_count=len(all_returned),
        missing_accessions=tuple(sorted(all_missing)),
        chunks=tuple(indexed_chunks),
    )


def canonical_json_bytes(model: BaseModel) -> bytes:
    """Serialize one source record with stable key order and a final newline."""
    payload = json.dumps(model.model_dump(mode="json"), indent=2, sort_keys=True)
    return (payload + "\n").encode("utf-8")


def _read_response_accessions(path: Path) -> tuple[str, ...]:
    """Read primary accessions and reject malformed or duplicate TSV rows."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != list(UNIPROT_RESPONSE_COLUMNS):
            raise ValueError(
                f"UniProt response has unexpected columns: {reader.fieldnames}"
            )
        accessions = tuple(row["Entry"].strip() for row in reader)
    if any(not accession for accession in accessions):
        raise ValueError("UniProt response contains an empty accession")
    if len(accessions) != len(set(accessions)):
        raise ValueError("UniProt response repeats an accession")
    return tuple(sorted(accessions))
