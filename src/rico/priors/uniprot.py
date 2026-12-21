"""Validate pinned UniProt feature responses for the K562 gene catalog."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    field_validator,
    model_validator,
)

from rico.domain.identifiers import (
    UNIPROT_FIELDS,
    UniProtFeatureRequestManifest,
    UniProtRequestChunk,
)
from rico.files import BinaryInput
from rico.hashing import sha256_bytes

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
    archive_url: HttpUrl | None = Field(
        default=None,
        description="Stored copy of the exact TSV returned by the provider.",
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

    request_id: str = Field(
        pattern=r"^chunk_\d{3}$",
        description="Request chunk summarized by this coverage record.",
    )
    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the verified TSV response body.",
    )
    bytes: int = Field(
        gt=0,
        description="Byte count of the verified TSV response body.",
    )
    requested_accessions: tuple[str, ...] = Field(
        description="Accessions included in this request chunk.",
    )
    returned_accessions: tuple[str, ...] = Field(
        description="Requested accessions returned by this response body.",
    )
    missing_accessions: tuple[str, ...] = Field(
        description="Requested accessions absent from this response body.",
    )


class UniProtFeatureSourceIndex(UniProtSourceModel):
    """Summarize the exact UniProt source collection and its accession coverage."""

    schema_version: Literal[1] = Field(
        default=1,
        description="Serialization version of the UniProt source-index schema.",
    )
    request_manifest_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the identity-produced request manifest.",
    )
    catalog_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Gene-catalog digest inherited from the request manifest.",
    )
    accession_list_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the complete requested accession universe.",
    )
    requested_accession_count: int = Field(
        gt=0,
        description="Number of distinct accessions submitted to UniProt.",
    )
    returned_accession_count: int = Field(
        ge=0,
        description="Number of distinct requested accessions returned by UniProt.",
    )
    missing_accessions: tuple[str, ...] = Field(
        description="Complete sorted set of requested accessions not returned.",
    )
    chunks: tuple[UniProtResponseChunkIndex, ...] = Field(
        min_length=1,
        description="Coverage records ordered by request chunk.",
    )


class UniProtFeatureRow(UniProtSourceModel):
    """Represent the seven catalog-requested fields for one UniProt accession."""

    accession: str = Field(
        min_length=1,
        description="Primary UniProt accession returned for this feature row.",
    )
    molecular_functions: tuple[str, ...] = Field(
        description="Sorted molecular-function Gene Ontology annotations.",
    )
    biological_processes: tuple[str, ...] = Field(
        description="Sorted biological-process Gene Ontology annotations.",
    )
    cellular_components: tuple[str, ...] = Field(
        description="Sorted cellular-component Gene Ontology annotations.",
    )
    keywords: tuple[str, ...] = Field(
        description="Sorted UniProt keywords assigned to the accession.",
    )
    pfam_ids: tuple[str, ...] = Field(
        description="Sorted Pfam identifiers assigned to the accession.",
    )
    interpro_ids: tuple[str, ...] = Field(
        description="Sorted InterPro identifiers assigned to the accession.",
    )

    @field_validator(
        "molecular_functions",
        "biological_processes",
        "cellular_components",
        "keywords",
        "pfam_ids",
        "interpro_ids",
    )
    @classmethod
    def validate_ordered_values(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        """Require normalized, sorted, unique response values."""
        if values != tuple(sorted(set(values))):
            raise ValueError("UniProt feature values must be sorted and unique")
        if any(not value or value != value.strip() for value in values):
            raise ValueError("UniProt feature values must be non-empty and unpadded")
        return values

    @model_validator(mode="after")
    def validate_domain_identifiers(self) -> Self:
        """Reject malformed Pfam and InterPro identifiers at ingestion."""
        if any(re.fullmatch(r"PF\d{5}", value) is None for value in self.pfam_ids):
            raise ValueError("UniProt Pfam identifiers must match PF plus five digits")
        if any(re.fullmatch(r"IPR\d{6}", value) is None for value in self.interpro_ids):
            raise ValueError(
                "UniProt InterPro identifiers must match IPR plus six digits"
            )
        return self


def load_uniprot_response_pins(path: Path) -> UniProtResponsePinManifest:
    """Load and validate one machine-readable UniProt response-pin manifest."""
    return UniProtResponsePinManifest.model_validate_json(path.read_text("utf-8"))


def build_uniprot_source_index(
    request_manifest_path: Path | BinaryInput,
    pins: UniProtResponsePinManifest | None,
    response_paths: Mapping[str, Path | BinaryInput],
) -> UniProtFeatureSourceIndex:
    """Index complete publisher downloads or reproduce a pinned release.

    VIPER records the bytes of each fresh download. Require every requested
    accession before accepting that snapshot. A historical snapshot may
    document omissions and must match the original file digests exactly.
    """
    request_bytes = request_manifest_path.read_bytes()
    request_manifest = UniProtFeatureRequestManifest.model_validate_json(request_bytes)
    request_digest = sha256_bytes(request_bytes)
    if set(response_paths) != {chunk.request_id for chunk in request_manifest.chunks}:
        raise ValueError("response paths do not exactly cover the request chunks")
    if pins is not None:
        _validate_response_pins(request_manifest, pins, request_digest)
    indexed_chunks = tuple(
        _index_response_chunk(
            request,
            pins.chunks[i] if pins is not None else None,
            response_paths[request.request_id],
        )
        for i, request in enumerate(request_manifest.chunks)
    )
    all_returned = tuple(
        accession for chunk in indexed_chunks for accession in chunk.returned_accessions
    )
    if len(all_returned) != len(set(all_returned)):
        raise ValueError("one UniProt accession was returned by multiple chunks")
    all_missing = tuple(
        accession for chunk in indexed_chunks for accession in chunk.missing_accessions
    )
    if pins is None and all_missing:
        raise ValueError(f"UniProt omitted requested accessions: {all_missing}")
    return UniProtFeatureSourceIndex(
        request_manifest_sha256=request_digest,
        catalog_sha256=request_manifest.catalog_sha256,
        accession_list_sha256=request_manifest.accession_list_sha256,
        requested_accession_count=len(request_manifest.accessions),
        returned_accession_count=len(all_returned),
        missing_accessions=tuple(sorted(all_missing)),
        chunks=indexed_chunks,
    )


def _validate_response_pins(
    request_manifest: UniProtFeatureRequestManifest,
    pins: UniProtResponsePinManifest,
    request_digest: str,
) -> None:
    """Require response pins to cover one exact request manifest."""
    if pins.request_manifest_sha256 != request_digest:
        raise ValueError("response pins belong to a different request manifest")
    if pins.catalog_sha256 != request_manifest.catalog_sha256:
        raise ValueError("response pins belong to a different gene catalog")
    if pins.accession_list_sha256 != request_manifest.accession_list_sha256:
        raise ValueError("response pins belong to a different accession universe")
    if len(pins.chunks) != len(request_manifest.chunks):
        raise ValueError("response-pin count differs from request chunk count")


def _index_response_chunk(
    request: UniProtRequestChunk,
    pin: UniProtResponseChunkPin | None,
    response_path: Path | BinaryInput,
) -> UniProtResponseChunkIndex:
    """Measure the exact bytes parsed for this group of accessions."""
    response_bytes = response_path.read_bytes()
    digest = sha256_bytes(response_bytes)
    if pin is not None:
        if pin.request_id != request.request_id or pin.url != request.url:
            raise ValueError(f"response pin differs from request {request.request_id}")
        if len(response_bytes) != pin.bytes:
            raise ValueError(f"response byte count changed for {request.request_id}")
        if digest != pin.sha256:
            raise ValueError(f"response SHA-256 changed for {request.request_id}")
    returned = tuple(
        row.accession for row in parse_uniprot_feature_rows(response_bytes)
    )
    extras = sorted(set(returned).difference(request.accessions))
    if extras:
        raise ValueError(
            f"response {request.request_id} returned unrequested accessions: {extras}"
        )
    return UniProtResponseChunkIndex(
        request_id=request.request_id,
        sha256=digest,
        bytes=len(response_bytes),
        requested_accessions=request.accessions,
        returned_accessions=returned,
        missing_accessions=tuple(sorted(set(request.accessions).difference(returned))),
    )


def read_uniprot_feature_rows(path: Path) -> tuple[UniProtFeatureRow, ...]:
    """Parse one verified response body into normalized accession features."""
    return parse_uniprot_feature_rows(path.read_bytes())


def parse_uniprot_feature_rows(body: bytes) -> tuple[UniProtFeatureRow, ...]:
    """Parse the exact TSV bytes whose length and digest the caller checked."""
    with io.StringIO(body.decode("utf-8"), newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != list(UNIPROT_RESPONSE_COLUMNS):
            raise ValueError(
                f"UniProt response has unexpected columns: {reader.fieldnames}"
            )
        rows = tuple(
            UniProtFeatureRow(
                accession=row["Entry"].strip(),
                molecular_functions=_split_values(
                    row["Gene Ontology (molecular function)"]
                ),
                biological_processes=_split_values(
                    row["Gene Ontology (biological process)"]
                ),
                cellular_components=_split_values(
                    row["Gene Ontology (cellular component)"]
                ),
                keywords=_split_values(row["Keywords"]),
                pfam_ids=_split_values(row["Pfam"]),
                interpro_ids=_split_values(row["InterPro"]),
            )
            for row in reader
        )
    accessions = tuple(row.accession for row in rows)
    if len(accessions) != len(set(accessions)):
        raise ValueError("UniProt response repeats an accession")
    return tuple(sorted(rows, key=lambda row: row.accession))


def _split_values(raw: str) -> tuple[str, ...]:
    """Split one semicolon-delimited UniProt field into stable values."""
    return tuple(sorted({value.strip() for value in raw.split(";") if value.strip()}))
