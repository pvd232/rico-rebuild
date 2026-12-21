"""Resolve the K562 perturbation universe to current HGNC gene identities."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple, Self
from urllib.parse import urlencode

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from rico.data.fast_h5ad import FastH5ADLoader
from rico.files import FileSource, open_binary
from rico.hashing import sha256_bytes
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.serialization import canonical_model_json_bytes

TARGET_GENE_COUNT = 2_057
UNIPROT_CHUNK_SIZE = 64
UNIPROT_FIELDS = (
    "accession",
    "go_f",
    "go_p",
    "go_c",
    "keyword",
    "xref_pfam",
    "xref_interpro",
)
UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"


class ReviewedIdentity(NamedTuple):
    """What HGNC must report for a reviewed atlas symbol and Ensembl ID.

    The current ID belongs to the perturbation target. The owners are the
    HGNC records that now carry the Ensembl ID printed in the atlas.
    """

    hgnc_id: str
    current_ensembl: str | None
    atlas_id_owners: frozenset[str] = frozenset()


# Six atlas IDs are absent from the pinned HGNC release. The seventh
# belongs to MSANTD7, although the atlas names HSPA14 as the target.
REVIEWED_IDENTITIES = {
    ("ARHGAP11B", "ENSG00000284906"): ReviewedIdentity("HGNC:15782", "ENSG00000285077"),
    ("F8A1", "ENSG00000277203"): ReviewedIdentity("HGNC:3547", "ENSG00000288722"),
    ("HIST2H2AA3", "ENSG00000203812"): ReviewedIdentity("HGNC:4736", "ENSG00000288825"),
    ("HSPA14", "ENSG00000284024"): ReviewedIdentity(
        "HGNC:29526", "ENSG00000187522", frozenset({"HGNC:56248"})
    ),
    ("MTRNR2L1", "ENSG00000256618"): ReviewedIdentity("HGNC:37155", None),
    ("SOD2", "ENSG00000112096"): ReviewedIdentity("HGNC:11180", "ENSG00000291237"),
    ("TBCE", "ENSG00000285053"): ReviewedIdentity("HGNC:11582", "ENSG00000284770"),
}

ResolutionRoute = Literal[
    "approved_symbol",
    "previous_symbol",
    "alias_symbol",
    "ensembl_disambiguated",
]
SourceEnsemblStatus = Literal["current", "historical", "reviewed_override"]
HgncRecord = Mapping[str, object]


class K562IdentifierModel(BaseModel):
    """Reject unknown fields in retained K562 identity records."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PerturbationIdentityResolution(K562IdentifierModel):
    """Connect one source perturbation label to its canonical HGNC gene."""

    source_label: str = Field(
        min_length=1,
        description="Perturbation label stored on the K562 atlas cell axis.",
    )
    source_ensembl_gene_id: str = Field(
        pattern=r"^ENSG\d{11}$",
        description="Versionless Ensembl gene identifier stored beside the label.",
    )
    hgnc_id: str = Field(
        pattern=r"^HGNC:\d+$",
        description="Stable HGNC identifier selected for the perturbation.",
    )
    symbol: str = Field(
        min_length=1,
        description="Current HGNC-approved symbol selected for the perturbation.",
    )
    ensembl_gene_id: str | None = Field(
        default=None,
        pattern=r"^ENSG\d{11}$",
        description="Current versionless Ensembl gene identifier reported by HGNC.",
    )
    resolution_route: ResolutionRoute = Field(
        description="HGNC field that established or disambiguated the identity.",
    )
    source_ensembl_status: SourceEnsemblStatus = Field(
        description="Relationship between the atlas and current HGNC Ensembl IDs.",
    )


class K562PerturbationIdentityMap(K562IdentifierModel):
    """Retain the complete source-to-canonical join for K562 perturbations."""

    schema_version: Literal[1] = Field(
        default=1,
        description="Serialization version of the K562 identity-map schema.",
    )
    excluded_control_label: Literal["non-targeting"] = Field(
        default="non-targeting",
        description="Atlas control label excluded from the gene catalog.",
    )
    records: tuple[PerturbationIdentityResolution, ...] = Field(
        min_length=TARGET_GENE_COUNT,
        max_length=TARGET_GENE_COUNT,
        description="Perturbation identities ordered by source label.",
    )

    @model_validator(mode="after")
    def validate_complete_map(self) -> Self:
        """Require one source label, Ensembl ID, and HGNC gene per record."""
        labels = tuple(record.source_label for record in self.records)
        source_ids = tuple(record.source_ensembl_gene_id for record in self.records)
        hgnc_ids = tuple(record.hgnc_id for record in self.records)
        if labels != tuple(sorted(labels)):
            raise ValueError("perturbation identities must be ordered by source label")
        for name, values in (
            ("source label", labels),
            ("source Ensembl ID", source_ids),
            ("HGNC ID", hgnc_ids),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"identity map repeats a {name}")
        return self


class ProteinGeneAccessions(K562IdentifierModel):
    """Associate one protein-coding HGNC gene with its UniProt accessions."""

    hgnc_id: str = Field(
        pattern=r"^HGNC:\d+$",
        description="HGNC gene whose current record supplies the accessions.",
    )
    accessions: tuple[str, ...] = Field(
        min_length=1,
        description="Sorted unique UniProt accessions assigned by HGNC.",
    )

    @model_validator(mode="after")
    def validate_accessions(self) -> Self:
        """Require normalized, deterministically ordered accessions."""
        if self.accessions != tuple(sorted(set(self.accessions))):
            raise ValueError("UniProt accessions must be sorted and unique")
        if any(not value or value != value.strip() for value in self.accessions):
            raise ValueError("UniProt accessions must be non-empty and unpadded")
        return self


class ExcludedProteinGene(K562IdentifierModel):
    """Record one catalog gene excluded from protein-derived requests."""

    hgnc_id: str = Field(
        pattern=r"^HGNC:\d+$",
        description="Stable HGNC identifier of the excluded gene.",
    )
    symbol: str = Field(
        min_length=1,
        description="Current HGNC-approved symbol of the excluded gene.",
    )
    biotype: str = Field(
        min_length=1,
        description="HGNC locus type that makes the gene ineligible.",
    )


class UniProtRequestChunk(K562IdentifierModel):
    """Define one deterministic UniProt feature request."""

    chunk_index: int = Field(
        ge=0,
        description="Zero-based position of this request in the collection.",
    )
    request_id: str = Field(
        pattern=r"^chunk_\d{3}$",
        description="Stable request name used by the later VIPER download stage.",
    )
    accessions: tuple[str, ...] = Field(
        min_length=1,
        max_length=UNIPROT_CHUNK_SIZE,
        description="Sorted UniProt accessions included in this request.",
    )
    query: str = Field(
        min_length=1,
        description="Exact UniProt accession query before URL encoding.",
    )
    url: HttpUrl = Field(
        description="Complete deterministic UniProt search URL for this chunk.",
    )
    fields: tuple[str, ...] = Field(
        description="Ordered UniProt response fields requested for every accession.",
    )
    size: int = Field(
        ge=1,
        le=UNIPROT_CHUNK_SIZE,
        description="Maximum response rows requested from UniProt.",
    )


class UniProtFeatureRequestManifest(K562IdentifierModel):
    """Retain protein eligibility and one shared UniProt feature request set."""

    schema_version: Literal[1] = Field(
        default=1,
        description="Serialization version of the UniProt request manifest.",
    )
    catalog_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the canonical GeneCatalog JSON bytes.",
    )
    catalog_gene_count: Literal[2057] = Field(
        default=TARGET_GENE_COUNT,
        description="Number of canonical K562 perturbation genes inspected.",
    )
    protein_gene_count: int = Field(
        ge=1,
        description="Number of genes whose HGNC locus type is protein-producing.",
    )
    gene_accessions: tuple[ProteinGeneAccessions, ...] = Field(
        min_length=1,
        description="Protein-eligible HGNC genes and their UniProt accessions.",
    )
    excluded_genes: tuple[ExcludedProteinGene, ...] = Field(
        description="Non-protein genes omitted from every UniProt request.",
    )
    accessions: tuple[str, ...] = Field(
        min_length=1,
        description="Complete sorted unique UniProt request universe.",
    )
    accession_list_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of one accession per line with a trailing newline.",
    )
    chunks: tuple[UniProtRequestChunk, ...] = Field(
        min_length=1,
        description="Ordered requests that partition the accession universe.",
    )

    @model_validator(mode="after")
    def validate_request_partition(self) -> Self:
        """Require exact gene ownership, digest identity, and chunk partitioning."""
        _validate_protein_gene_partition(
            self.gene_accessions,
            self.excluded_genes,
            self.protein_gene_count,
            self.catalog_gene_count,
        )
        _validate_accession_universe(
            self.gene_accessions,
            self.accessions,
            self.accession_list_sha256,
        )
        _validate_request_chunks(self.chunks, self.accessions)
        return self


def _validate_protein_gene_partition(
    assignments: tuple[ProteinGeneAccessions, ...],
    excluded: tuple[ExcludedProteinGene, ...],
    protein_gene_count: int,
    catalog_gene_count: int,
) -> None:
    """Require disjoint ordered records covering the complete gene catalog."""
    hgnc_ids = tuple(record.hgnc_id for record in assignments)
    if hgnc_ids != tuple(sorted(set(hgnc_ids))):
        raise ValueError("protein gene accessions must have unique ordered HGNC IDs")
    if protein_gene_count != len(assignments):
        raise ValueError("protein gene count differs from accession records")
    excluded_ids = tuple(record.hgnc_id for record in excluded)
    if excluded_ids != tuple(sorted(set(excluded_ids))):
        raise ValueError("excluded genes must have unique ordered HGNC IDs")
    if set(hgnc_ids) & set(excluded_ids):
        raise ValueError("one HGNC gene is both protein-eligible and excluded")
    if protein_gene_count + len(excluded) != catalog_gene_count:
        raise ValueError("protein eligibility does not partition the gene catalog")


def _validate_accession_universe(
    assignments: tuple[ProteinGeneAccessions, ...],
    accessions: tuple[str, ...],
    expected_sha256: str,
) -> None:
    """Require the accession axis and its digest to match gene assignments."""
    assigned = tuple(
        sorted({accession for record in assignments for accession in record.accessions})
    )
    if accessions != assigned:
        raise ValueError("request accessions differ from gene assignments")
    accession_bytes = ("\n".join(accessions) + "\n").encode()
    if sha256_bytes(accession_bytes) != expected_sha256:
        raise ValueError("accession-list digest does not match its bytes")


def _validate_request_chunks(
    chunks: tuple[UniProtRequestChunk, ...],
    accessions: tuple[str, ...],
) -> None:
    """Require consecutive chunks to partition and faithfully encode accessions."""
    if tuple(chunk.chunk_index for chunk in chunks) != tuple(range(len(chunks))):
        raise ValueError("request chunks must have consecutive indexes")
    if (
        tuple(accession for chunk in chunks for accession in chunk.accessions)
        != accessions
    ):
        raise ValueError("request chunks do not partition the accession universe")
    for chunk in chunks:
        expected_query = "accession:(" + " OR ".join(chunk.accessions) + ")"
        if chunk.request_id != f"chunk_{chunk.chunk_index:03d}":
            raise ValueError("request ID differs from its chunk index")
        if chunk.size != len(chunk.accessions):
            raise ValueError("request size differs from its accession count")
        if chunk.fields != UNIPROT_FIELDS:
            raise ValueError("request fields differ from the shared feature contract")
        if chunk.query != expected_query:
            raise ValueError("request query differs from its accessions")
        if chunk.url != _request_url(expected_query, chunk.size):
            raise ValueError("request URL differs from its query and fields")


def build_k562_gene_catalog(
    raw_h5ad: FileSource,
    hgnc_json: FileSource,
) -> tuple[
    GeneCatalog,
    K562PerturbationIdentityMap,
    UniProtFeatureRequestManifest,
]:
    """Build canonical identities and protein requests from raw atlas cell labels and HGNC records."""
    target_pairs = _read_target_pairs(raw_h5ad)
    records = _read_hgnc_records(hgnc_json)
    approved, previous, aliases, by_ensembl = _index_hgnc_records(records)

    genes: list[GeneIdentity] = []
    resolutions: list[PerturbationIdentityResolution] = []
    resolved_records: dict[str, HgncRecord] = {}
    used_mismatches: set[tuple[str, str]] = set()
    for source_label, source_ensembl in target_pairs:
        record, route = _resolve_hgnc_record(
            source_label,
            source_ensembl,
            approved=approved,
            previous=previous,
            aliases=aliases,
        )
        hgnc_id = _required_scalar(record, "hgnc_id")
        symbol = _required_scalar(record, "symbol")
        ensembl_gene_id = _optional_single(record, "ensembl_gene_id")
        source_status = _source_ensembl_status(
            source_label,
            source_ensembl,
            hgnc_id,
            ensembl_gene_id,
            by_ensembl,
            used_mismatches,
        )
        aliases_for_gene = () if source_label == symbol else (source_label,)
        gene = GeneIdentity(
            hgnc_id=hgnc_id,
            symbol=symbol,
            ensembl_gene_id=ensembl_gene_id,
            entrez_gene_id=_optional_single(record, "entrez_id"),
            biotype=_required_scalar(record, "locus_type"),
            aliases=aliases_for_gene,
        )
        genes.append(gene)
        resolved_records[hgnc_id] = record
        resolutions.append(
            PerturbationIdentityResolution(
                source_label=source_label,
                source_ensembl_gene_id=source_ensembl,
                hgnc_id=hgnc_id,
                symbol=symbol,
                ensembl_gene_id=ensembl_gene_id,
                resolution_route=route,
                source_ensembl_status=source_status,
            )
        )

    if used_mismatches != REVIEWED_IDENTITIES.keys():
        missing = sorted(REVIEWED_IDENTITIES.keys() - used_mismatches)
        raise ValueError(f"reviewed Ensembl mismatches were not exercised: {missing}")

    catalog = GeneCatalog(genes=tuple(genes))
    identity_map = K562PerturbationIdentityMap(records=tuple(resolutions))
    request_manifest = _build_uniprot_manifest(catalog, resolved_records)
    return catalog, identity_map, request_manifest


def _read_target_pairs(raw_h5ad: FileSource) -> tuple[tuple[str, str], ...]:
    """Read and validate the unique perturbation identities from the raw atlas."""
    with open_binary(raw_h5ad) as stream, FastH5ADLoader(stream) as atlas:
        source_labels = tuple(str(value) for value in atlas.read_obs_column("gene"))
        source_ensembl_ids = tuple(
            str(value).split(".", maxsplit=1)[0]
            for value in atlas.read_obs_column("gene_id")
        )
    if len(source_labels) != len(source_ensembl_ids):
        raise ValueError("atlas perturbation labels and Ensembl IDs differ in length")
    unique_pairs = set(zip(source_labels, source_ensembl_ids, strict=True))
    control_pairs = {pair for pair in unique_pairs if pair[0] == "non-targeting"}
    if len(control_pairs) != 1:
        raise ValueError("atlas must contain exactly one non-targeting identity")
    target_pairs = tuple(sorted(unique_pairs.difference(control_pairs)))
    if len(target_pairs) != TARGET_GENE_COUNT:
        raise ValueError(
            f"atlas must contain exactly {TARGET_GENE_COUNT} target identities"
        )
    labels = tuple(pair[0] for pair in target_pairs)
    source_ids = tuple(pair[1] for pair in target_pairs)
    if len(labels) != len(set(labels)):
        raise ValueError("one perturbation label maps to multiple Ensembl IDs")
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("one source Ensembl ID maps to multiple perturbation labels")
    if any(re.fullmatch(r"ENSG\d{11}", value) is None for value in source_ids):
        raise ValueError("atlas target identities require versionless Ensembl gene IDs")
    return target_pairs


def _read_hgnc_records(hgnc_json: FileSource) -> tuple[HgncRecord, ...]:
    """Read the HGNC response documents from one verified complete-set body."""
    with open_binary(hgnc_json) as stream:
        payload = json.load(stream)
    response = payload.get("response")
    if not isinstance(response, dict):
        raise ValueError("HGNC complete set lacks a response object")
    documents = response.get("docs")
    if not isinstance(documents, list) or not documents:
        raise ValueError("HGNC complete set lacks response documents")
    if any(not isinstance(document, dict) for document in documents):
        raise ValueError("HGNC response documents must be JSON objects")
    return tuple(documents)


def _index_hgnc_records(
    records: Sequence[HgncRecord],
) -> tuple[
    dict[str, HgncRecord],
    dict[str, tuple[HgncRecord, ...]],
    dict[str, tuple[HgncRecord, ...]],
    dict[str, tuple[HgncRecord, ...]],
]:
    """Index approved symbols, historical labels, and current Ensembl IDs."""
    approved: dict[str, HgncRecord] = {}
    previous_lists: dict[str, list[HgncRecord]] = {}
    alias_lists: dict[str, list[HgncRecord]] = {}
    ensembl_lists: dict[str, list[HgncRecord]] = {}
    seen_ids: set[str] = set()
    for record in records:
        hgnc_id = _required_scalar(record, "hgnc_id")
        if record.get("status") != "Approved":
            raise ValueError(f"HGNC record {hgnc_id} lacks approved status")
        if hgnc_id in seen_ids:
            raise ValueError(f"HGNC complete set repeats ID {hgnc_id}")
        seen_ids.add(hgnc_id)
        symbol = _required_scalar(record, "symbol")
        if symbol in approved:
            raise ValueError(f"HGNC complete set repeats approved symbol {symbol!r}")
        approved[symbol] = record
        for value in _field_values(record, "prev_symbol"):
            previous_lists.setdefault(value, []).append(record)
        for value in _field_values(record, "alias_symbol"):
            alias_lists.setdefault(value, []).append(record)
        for value in _field_values(record, "ensembl_gene_id"):
            versionless = value.split(".", maxsplit=1)[0]
            ensembl_lists.setdefault(versionless, []).append(record)
    return (
        approved,
        _freeze_index(previous_lists),
        _freeze_index(alias_lists),
        _freeze_index(ensembl_lists),
    )


def _resolve_hgnc_record(
    source_label: str,
    source_ensembl: str,
    *,
    approved: Mapping[str, HgncRecord],
    previous: Mapping[str, tuple[HgncRecord, ...]],
    aliases: Mapping[str, tuple[HgncRecord, ...]],
) -> tuple[HgncRecord, ResolutionRoute]:
    """Resolve one label and reject ambiguous HGNC candidates."""
    direct = approved.get(source_label)
    if direct is not None:
        return direct, "approved_symbol"
    indexed_routes: tuple[
        tuple[Mapping[str, tuple[HgncRecord, ...]], ResolutionRoute], ...
    ] = (
        (previous, "previous_symbol"),
        (aliases, "alias_symbol"),
    )
    for index, route in indexed_routes:
        candidates = index.get(source_label, ())
        if len(candidates) == 1:
            return candidates[0], route
        if len(candidates) > 1:
            matching = tuple(
                record
                for record in candidates
                if source_ensembl in _versionless_ensembl_ids(record)
            )
            if len(matching) == 1:
                return matching[0], "ensembl_disambiguated"
            raise ValueError(
                f"HGNC label {source_label!r} is ambiguous for {source_ensembl}"
            )
    raise ValueError(f"HGNC cannot resolve perturbation label {source_label!r}")


def _source_ensembl_status(
    source_label: str,
    source_ensembl: str,
    hgnc_id: str,
    canonical_ensembl: str | None,
    by_ensembl: Mapping[str, tuple[HgncRecord, ...]],
    used_mismatches: set[tuple[str, str]],
) -> SourceEnsemblStatus:
    """Accept a unique HGNC match or the exact assignments reviewed for K562.

    Checking both IDs catches a reassigned historical ID even when the
    perturbation symbol still resolves to the same gene.
    """
    owners = frozenset(
        _required_scalar(record, "hgnc_id")
        for record in by_ensembl.get(source_ensembl, ())
    )
    if source_ensembl == canonical_ensembl and owners == {hgnc_id}:
        return "current"
    key = (source_label, source_ensembl)
    observed = ReviewedIdentity(hgnc_id, canonical_ensembl, owners)
    if REVIEWED_IDENTITIES.get(key) != observed:
        raise ValueError(
            f"Atlas {source_label} ({source_ensembl}) has owners {sorted(owners)}. "
            f"Found no reviewed override for {hgnc_id} ({canonical_ensembl})"
        )
    used_mismatches.add(key)
    return "reviewed_override" if owners else "historical"


def _build_uniprot_manifest(
    catalog: GeneCatalog,
    records_by_hgnc: Mapping[str, HgncRecord],
) -> UniProtFeatureRequestManifest:
    """Project protein-producing catalog genes into deterministic UniProt queries."""
    assignments: list[ProteinGeneAccessions] = []
    excluded: list[ExcludedProteinGene] = []
    for gene in catalog.genes:
        record = records_by_hgnc[gene.hgnc_id]
        if gene.biotype != "gene with protein product":
            excluded.append(
                ExcludedProteinGene(
                    hgnc_id=gene.hgnc_id,
                    symbol=gene.symbol,
                    biotype=gene.biotype,
                )
            )
            continue
        accessions = tuple(sorted(set(_field_values(record, "uniprot_ids"))))
        if not accessions:
            raise ValueError(f"protein-producing gene {gene.hgnc_id} lacks UniProt IDs")
        assignments.append(
            ProteinGeneAccessions(hgnc_id=gene.hgnc_id, accessions=accessions)
        )
    assignments.sort(key=lambda value: value.hgnc_id)
    excluded.sort(key=lambda value: value.hgnc_id)
    accessions = tuple(
        sorted(
            {
                accession
                for assignment in assignments
                for accession in assignment.accessions
            }
        )
    )
    accession_bytes = ("\n".join(accessions) + "\n").encode("utf-8")
    chunks = tuple(
        _request_chunk(index, accessions[start : start + UNIPROT_CHUNK_SIZE])
        for index, start in enumerate(range(0, len(accessions), UNIPROT_CHUNK_SIZE))
    )
    return UniProtFeatureRequestManifest(
        catalog_sha256=sha256_bytes(canonical_model_json_bytes(catalog)),
        protein_gene_count=len(assignments),
        gene_accessions=tuple(assignments),
        excluded_genes=tuple(excluded),
        accessions=accessions,
        accession_list_sha256=sha256_bytes(accession_bytes),
        chunks=chunks,
    )


def _request_chunk(index: int, accessions: tuple[str, ...]) -> UniProtRequestChunk:
    """Construct one ordered UniProt request from an accession slice."""
    query = "accession:(" + " OR ".join(accessions) + ")"
    size = len(accessions)
    return UniProtRequestChunk(
        chunk_index=index,
        request_id=f"chunk_{index:03d}",
        accessions=accessions,
        query=query,
        url=_request_url(query, size),
        fields=UNIPROT_FIELDS,
        size=size,
    )


def _request_url(query: str, size: int) -> HttpUrl:
    """Encode one UniProt query through the manifest's fixed parameter order."""
    parameters = urlencode(
        {
            "query": query,
            "format": "tsv",
            "fields": ",".join(UNIPROT_FIELDS),
            "size": str(size),
        }
    )
    return HttpUrl(f"{UNIPROT_SEARCH_URL}?{parameters}")


def _field_values(record: HgncRecord, field_name: str) -> tuple[str, ...]:
    """Return one HGNC scalar-or-list field as distinct non-empty strings."""
    raw = record.get(field_name)
    if raw is None:
        return ()
    values = (raw,) if isinstance(raw, str | int) else raw
    if not isinstance(values, Sequence):
        raise ValueError(f"HGNC field {field_name!r} must be a scalar or list")
    normalized = tuple(str(value).strip() for value in values if str(value).strip())
    return tuple(sorted(set(normalized)))


def _required_scalar(record: HgncRecord, field_name: str) -> str:
    """Return one required HGNC scalar field."""
    values = _field_values(record, field_name)
    if len(values) != 1:
        raise ValueError(f"HGNC field {field_name!r} must contain exactly one value")
    return values[0]


def _optional_single(record: HgncRecord, field_name: str) -> str | None:
    """Return one optional HGNC scalar field and reject multiple assignments."""
    values = _field_values(record, field_name)
    if len(values) > 1:
        raise ValueError(f"HGNC field {field_name!r} contains multiple values")
    return values[0] if values else None


def _versionless_ensembl_ids(record: HgncRecord) -> tuple[str, ...]:
    """Return versionless current HGNC Ensembl IDs."""
    return tuple(
        value.split(".", maxsplit=1)[0]
        for value in _field_values(record, "ensembl_gene_id")
    )


def _freeze_index(
    values: Mapping[str, list[HgncRecord]],
) -> dict[str, tuple[HgncRecord, ...]]:
    """Freeze lookup candidates in stable HGNC-ID order."""
    return {
        key: tuple(
            sorted(records, key=lambda record: _required_scalar(record, "hgnc_id"))
        )
        for key, records in values.items()
    }
