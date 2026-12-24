"""Audit historical biological-prior assertions without changing model inputs."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from rico.files import FileSource, open_binary
from rico.identifiers import GeneCatalog


class AuditRecord(BaseModel):
    """Reject unknown fields and make audit records immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceFileExpectation(AuditRecord):
    """Describe one historical source payload and its reviewed identity."""

    source_id: str = Field(min_length=1)
    source_release: str = Field(min_length=1)
    input_name: str = Field(min_length=1)
    expected_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_bytes: int = Field(ge=0)
    locator: str = Field(min_length=1)
    archive_member: str | None = None
    license: str | None = None
    evidence_lineage: str = Field(min_length=1)


class SourceVerification(AuditRecord):
    """Record whether the exact expected bytes were available and unchanged."""

    source_id: str
    source_release: str
    input_name: str
    expected_sha256: str
    expected_bytes: int
    observed_sha256: str | None
    observed_bytes: int | None
    locator: str
    archive_member: str | None
    license: str | None
    evidence_lineage: str
    status: Literal["verified", "unavailable", "size_mismatch", "digest_mismatch"]


MappingStatus = Literal[
    "unique", "ambiguous", "unmapped", "outside_partition", "rejected"
]
IdentifierNamespace = Literal["hgnc", "ensembl", "entrez", "uniprot", "symbol"]
ResolutionRoute = Literal[
    "hgnc_id",
    "ensembl_current",
    "entrez",
    "uniprot_unique",
    "approved_symbol",
    "alias_symbol",
    "reviewed_override",
    "none",
]


class MappingRecord(AuditRecord):
    """Preserve one source identifier and every catalog candidate it produced."""

    mapping_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    source_release: str = Field(min_length=1)
    witness_id: str = Field(min_length=1)
    endpoint_role: str = Field(min_length=1)
    raw_identifier: str
    declared_namespace: str = Field(min_length=1)
    normalized_identifier: str
    normalization_steps: tuple[str, ...] = ()
    candidate_hgnc_ids: tuple[str, ...] = ()
    status: MappingStatus
    resolution_route: ResolutionRoute
    reason: str = Field(min_length=1)


class AssertionWitness(AuditRecord):
    """Locate the exact source record supporting one assertion occurrence."""

    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    archive_member: str | None = None
    record_locator: str = Field(min_length=1)
    record_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_layer: Literal[
        "raw_source", "historical_compiled_witness", "derived_relation"
    ] = "raw_source"
    raw_source_input: str | None = None
    raw_source_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    raw_payload_verified: bool | None = None
    derived_from_inputs: tuple[str, ...] = ()
    derivation_note: str | None = None


class AssertionParticipant(AuditRecord):
    """Keep a role-labeled raw endpoint and its optional resolved identity."""

    role: str = Field(min_length=1)
    raw_identifier: str = Field(min_length=1)
    mapping_id: str = Field(min_length=1)
    hgnc_id: str | None = Field(default=None, pattern=r"^HGNC:\d+$")


class AssertionContext(AuditRecord):
    """Retain the biological and assay context needed to compare claims."""

    organism: str | None = None
    cell_line: str | None = None
    assay: str | None = None


RelationClass = Literal[
    "process_membership",
    "annotation_membership",
    "complex_membership",
    "molecular_activity",
    "physical_binding",
    "genomic_binding",
    "transcriptional_regulation",
    "functional_association",
    "coessentiality",
]
CausalSign = Literal["activation", "inhibition", "unknown", "not_applicable"]


class AssertionOccurrence(AuditRecord):
    """Represent one witnessed record without collapsing cross-source evidence."""

    occurrence_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    source_release: str = Field(min_length=1)
    witness: AssertionWitness
    relation_class: RelationClass
    topology: Literal["unary", "binary", "nary"]
    participants: tuple[AssertionParticipant, ...] = Field(min_length=1)
    container_id: str | None = None
    direction: Literal["directed", "undirected", "not_applicable"]
    causal_sign: CausalSign
    association_polarity: Literal[
        "positive", "negative", "unknown", "not_applicable"
    ] = "not_applicable"
    negated: bool = False
    context: AssertionContext = Field(default_factory=AssertionContext)
    evidence_codes: tuple[str, ...] = ()
    publications: tuple[str, ...] = ()
    providers: tuple[str, ...] = ()
    mapping_status: MappingStatus
    record_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    claim_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")


def canonical_json_bytes(value: object) -> bytes:
    """Serialize records deterministically for fingerprints and outputs."""
    serializable = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    return (
        json.dumps(
            serializable,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        + b"\n"
    )


def sha256_bytes(value: bytes) -> str:
    """Return the lowercase SHA-256 digest of complete bytes."""
    return hashlib.sha256(value).hexdigest()


def _file_identity(source: FileSource) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with open_binary(source) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def sha256_file(source: FileSource) -> str:
    """Hash one local or declared input without exposing its storage path."""
    return _file_identity(source)[1]


def verify_source_files(
    expectations: Sequence[SourceFileExpectation],
    available: Mapping[str, FileSource],
) -> tuple[SourceVerification, ...]:
    """Verify available payloads and explicitly retain unavailable records."""
    if len({item.input_name for item in expectations}) != len(expectations):
        raise ValueError("Source input names repeat")
    results: list[SourceVerification] = []
    for expected in sorted(expectations, key=lambda item: item.input_name):
        source = available.get(expected.input_name)
        identity = _file_identity(source) if source is not None else None
        observed_bytes = identity[0] if identity is not None else None
        observed_sha256 = identity[1] if identity is not None else None
        if observed_bytes is None:
            status = "unavailable"
        elif observed_bytes != expected.expected_bytes:
            status = "size_mismatch"
        elif observed_sha256 != expected.expected_sha256:
            status = "digest_mismatch"
        else:
            status = "verified"
        results.append(
            SourceVerification(
                **expected.model_dump(),
                observed_sha256=observed_sha256,
                observed_bytes=observed_bytes,
                status=status,
            )
        )
    return tuple(results)


class IdentifierResolver:
    """Resolve only identifiers in their declared namespace against one catalog."""

    def __init__(
        self,
        catalog: GeneCatalog,
        *,
        uniprot_to_hgnc: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        self._hgnc = {gene.hgnc_id: gene.hgnc_id for gene in catalog.genes}
        self._ensembl = {
            gene.ensembl_gene_id: gene.hgnc_id
            for gene in catalog.genes
            if gene.ensembl_gene_id is not None
        }
        self._entrez = {
            gene.entrez_gene_id: gene.hgnc_id
            for gene in catalog.genes
            if gene.entrez_gene_id is not None
        }
        self._approved = {
            gene.symbol.casefold(): gene.hgnc_id for gene in catalog.genes
        }
        self._aliases = {
            alias.casefold(): gene.hgnc_id
            for gene in catalog.genes
            for alias in gene.aliases
        }
        self._uniprot = {
            key.upper(): tuple(sorted(set(values) & self._hgnc.keys()))
            for key, values in (uniprot_to_hgnc or {}).items()
        }
        self._records: list[MappingRecord] = []

    @property
    def records(self) -> tuple[MappingRecord, ...]:
        """Return every inspected endpoint, including unsuccessful resolutions."""
        return tuple(self._records)

    def _remember(self, record: MappingRecord) -> MappingRecord:
        self._records.append(record)
        return record

    def _candidates(
        self,
        namespace: IdentifierNamespace,
        raw: str,
    ) -> tuple[str, tuple[str, ...], ResolutionRoute, tuple[str, ...]]:
        if namespace == "hgnc":
            values = (self._hgnc[raw],) if raw in self._hgnc else ()
            return raw, values, "hgnc_id", ()
        if namespace == "ensembl":
            normalized = raw.split(".", 1)[0]
            value = self._ensembl.get(normalized)
            steps = ("strip_ensembl_version",) if normalized != raw else ()
            return normalized, (value,) if value is not None else (), "ensembl_current", steps
        if namespace == "entrez":
            value = self._entrez.get(raw)
            return raw, (value,) if value is not None else (), "entrez", ()
        if namespace == "uniprot":
            normalized = raw.upper()
            steps = ("uppercase_uniprot",) if normalized != raw else ()
            return normalized, self._uniprot.get(normalized, ()), "uniprot_unique", steps
        normalized = raw.casefold()
        steps = ("casefold_symbol",) if normalized != raw else ()
        approved = self._approved.get(normalized)
        if approved is not None:
            return normalized, (approved,), "approved_symbol", steps
        alias = self._aliases.get(normalized)
        if alias is not None:
            return normalized, (alias,), "alias_symbol", steps
        return normalized, (), "none", steps

    def resolve(
        self,
        *,
        mapping_id: str,
        source_id: str,
        source_release: str,
        witness_id: str,
        endpoint_role: str,
        raw_identifier: str,
        declared_namespace: IdentifierNamespace,
    ) -> MappingRecord:
        """Resolve one identifier without trying a different namespace on failure."""
        raw = raw_identifier.strip()
        steps: tuple[str, ...] = (
            ("strip_surrounding_whitespace",) if raw != raw_identifier else ()
        )
        if not raw:
            return self._remember(MappingRecord(
                mapping_id=mapping_id,
                source_id=source_id,
                source_release=source_release,
                witness_id=witness_id,
                endpoint_role=endpoint_role,
                raw_identifier=raw_identifier,
                declared_namespace=declared_namespace,
                normalized_identifier=raw,
                normalization_steps=steps,
                status="rejected",
                resolution_route="none",
                reason="identifier is blank after declared normalization",
            ))
        normalized, candidates, route, namespace_steps = self._candidates(
            declared_namespace, raw
        )
        steps = (*steps, *namespace_steps)
        if len(candidates) == 1:
            status: MappingStatus = "unique"
            reason = "exactly one catalog owner in the declared namespace"
        elif candidates:
            status = "ambiguous"
            reason = "multiple catalog owners in the declared namespace"
            route = "none"
        else:
            status = "unmapped"
            reason = "no catalog owner in the declared namespace"
            route = "none"
        return self._remember(MappingRecord(
            mapping_id=mapping_id,
            source_id=source_id,
            source_release=source_release,
            witness_id=witness_id,
            endpoint_role=endpoint_role,
            raw_identifier=raw_identifier,
            declared_namespace=declared_namespace,
            normalized_identifier=normalized,
            normalization_steps=steps,
            candidate_hgnc_ids=candidates,
            status=status,
            resolution_route=route,
            reason=reason,
        ))


def _participant_key(
    participant: AssertionParticipant,
) -> tuple[str, str, str, str]:
    return (
        participant.role,
        participant.hgnc_id or "",
        participant.raw_identifier,
        participant.mapping_id,
    )


def build_assertion(
    *,
    source_id: str,
    source_release: str,
    witness: AssertionWitness,
    relation_class: RelationClass,
    participants: Sequence[AssertionParticipant],
    container_id: str | None,
    direction: Literal["directed", "undirected", "not_applicable"],
    causal_sign: CausalSign,
    association_polarity: Literal[
        "positive", "negative", "unknown", "not_applicable"
    ] = "not_applicable",
    negated: bool = False,
    context: AssertionContext | None = None,
    evidence_codes: Iterable[str] = (),
    publications: Iterable[str] = (),
    providers: Iterable[str] = (),
) -> AssertionOccurrence:
    """Create one assertion with separate raw-record and claim keys."""
    ordered = tuple(sorted(participants, key=_participant_key))
    if len(ordered) == 1:
        topology: Literal["unary", "binary", "nary"] = "unary"
    elif len(ordered) == 2:
        topology = "binary"
    else:
        topology = "nary"
    mapping_status: MappingStatus = (
        "unique" if all(item.hgnc_id is not None for item in ordered) else "unmapped"
    )
    current_context = context or AssertionContext()
    record_payload = {
        "source_id": source_id,
        "source_release": source_release,
        "archive_member": witness.archive_member,
        "record_sha256": witness.record_sha256,
    }
    claim_payload = {
        "relation_class": relation_class,
        "topology": topology,
        "participants": [
            {"role": item.role, "identity": item.hgnc_id or item.raw_identifier}
            for item in ordered
        ],
        "container_id": container_id,
        "direction": direction,
        "causal_sign": causal_sign,
        "association_polarity": association_polarity,
        "negated": negated,
        "context": current_context.model_dump(mode="json"),
    }
    record_fingerprint = sha256_bytes(canonical_json_bytes(record_payload))
    claim_fingerprint = sha256_bytes(canonical_json_bytes(claim_payload))
    occurrence_payload = {
        **record_payload,
        "record_locator": witness.record_locator,
        "claim_fingerprint": claim_fingerprint,
    }
    return AssertionOccurrence(
        occurrence_id=sha256_bytes(canonical_json_bytes(occurrence_payload)),
        source_id=source_id,
        source_release=source_release,
        witness=witness,
        relation_class=relation_class,
        topology=topology,
        participants=ordered,
        container_id=container_id,
        direction=direction,
        causal_sign=causal_sign,
        association_polarity=association_polarity,
        negated=negated,
        context=current_context,
        evidence_codes=tuple(sorted(set(evidence_codes))),
        publications=tuple(sorted(set(publications))),
        providers=tuple(sorted(set(providers))),
        mapping_status=mapping_status,
        record_fingerprint=record_fingerprint,
        claim_fingerprint=claim_fingerprint,
    )


def _contradiction_key(assertion: AssertionOccurrence) -> bytes:
    return canonical_json_bytes(
        {
            "relation_class": assertion.relation_class,
            "topology": assertion.topology,
            "participants": [
                {"role": item.role, "identity": item.hgnc_id or item.raw_identifier}
                for item in assertion.participants
            ],
            "container_id": assertion.container_id,
            "direction": assertion.direction,
            "negated": assertion.negated,
            "context": assertion.context.model_dump(mode="json"),
        }
    )


def contradiction_groups(
    assertions: Iterable[AssertionOccurrence],
) -> tuple[tuple[str, ...], ...]:
    """Flag only comparable assertions with explicit opposite causal signs."""
    grouped: dict[bytes, dict[CausalSign, list[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for assertion in assertions:
        if assertion.causal_sign in {"activation", "inhibition"}:
            grouped[_contradiction_key(assertion)][assertion.causal_sign].append(
                assertion.occurrence_id
            )
    contradictions = []
    for signs in grouped.values():
        if signs["activation"] and signs["inhibition"]:
            contradictions.append(
                tuple(sorted((*signs["activation"], *signs["inhibition"])))
            )
    return tuple(sorted(contradictions))


def _read_gzip_jsonl(source: FileSource) -> Iterable[tuple[int, dict[str, Any]]]:
    with open_binary(source) as raw:
        with gzip.GzipFile(fileobj=raw, mode="rb") as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if line.strip():
                        yield line_number, json.loads(line)


def read_eclip_assertions(
    path: FileSource,
    *,
    source_release: str,
    source_sha256: str,
    raw_source_sha256: str | None = None,
) -> tuple[AssertionOccurrence, ...]:
    """Read a historical compiled witness, never re-derive raw eCLIP."""
    assertions = []
    for line_number, row in _read_gzip_jsonl(path):
        raw = canonical_json_bytes(row)
        witness = row.get("witness", {})
        participants = tuple(
            AssertionParticipant(
                role=role,
                raw_identifier=row[key],
                mapping_id=f"eclip:{line_number}:{role}",
                hgnc_id=row[key],
            )
            for role, key in (
                ("binding_protein", "source"),
                ("bound_gene", "target"),
            )
        )
        assertions.append(
            build_assertion(
                source_id="encode_eclip_k562",
                source_release=source_release,
                witness=AssertionWitness(
                    source_sha256=source_sha256,
                    archive_member=str(witness.get("file", "unknown")),
                    record_locator=f"jsonl:{line_number}",
                    record_sha256=sha256_bytes(raw),
                    evidence_layer="historical_compiled_witness",
                    raw_source_input="eclip_archive",
                    raw_source_sha256=raw_source_sha256,
                    raw_payload_verified=raw_source_sha256 is not None,
                    derived_from_inputs=("eclip_archive", "gencode_v29"),
                    derivation_note=(
                        "Historical compiled overlap witness; no fresh BED/GTF "
                        "re-derivation was performed by this audit."
                    ),
                ),
                relation_class="genomic_binding",
                participants=participants,
                container_id=str(witness.get("file", "unknown")),
                direction="directed",
                causal_sign="unknown",
                context=AssertionContext(
                    organism="human", cell_line="K562", assay="eCLIP"
                ),
                providers=("ENCODE",),
            )
        )
    return tuple(assertions)


def read_gocam_assertions(
    path: FileSource,
    *,
    source_release: str,
    source_sha256: str,
    raw_source_sha256: str | None = None,
) -> tuple[AssertionOccurrence, ...]:
    """Read a historical compiled witness, never re-derive raw GO-CAM."""
    assertions = []
    for line_number, row in _read_gzip_jsonl(path):
        raw = canonical_json_bytes(row)
        sign: CausalSign
        if row.get("sign") == 1:
            sign = "activation"
        elif row.get("sign") == -1:
            sign = "inhibition"
        else:
            sign = "unknown"
        participants = tuple(
            AssertionParticipant(
                role=role,
                raw_identifier=row[key],
                mapping_id=f"gocam:{line_number}:{role}",
            )
            for role, key in (
                ("upstream_activity", "source"),
                ("downstream_activity", "target"),
            )
        )
        assertions.append(
            build_assertion(
                source_id="go_cam",
                source_release=source_release,
                witness=AssertionWitness(
                    source_sha256=source_sha256,
                    archive_member=row.get("model"),
                    record_locator=f"jsonl:{line_number}",
                    record_sha256=sha256_bytes(raw),
                    evidence_layer="historical_compiled_witness",
                    raw_source_input="gocam_archive",
                    raw_source_sha256=raw_source_sha256,
                    raw_payload_verified=raw_source_sha256 is not None,
                    derived_from_inputs=(
                        "gocam_archive",
                        "historical_mechanism_graph",
                    ),
                    derivation_note=(
                        "Historical compiled activity witness; no fresh RDF "
                        "re-derivation was performed by this audit."
                    ),
                ),
                relation_class="molecular_activity",
                participants=participants,
                container_id=row.get("model"),
                direction="directed",
                causal_sign=sign,
                context=AssertionContext(
                    organism="human", assay="GO-CAM curation"
                ),
                evidence_codes=(str(row.get("predicate", "unknown")),),
                providers=("Gene Ontology Consortium",),
            )
        )
    return tuple(assertions)


def _participant_from_mapping(
    mapping: MappingRecord,
    *,
    role: str,
) -> AssertionParticipant:
    hgnc_id = (
        mapping.candidate_hgnc_ids[0] if mapping.status == "unique" else None
    )
    return AssertionParticipant(
        role=role,
        raw_identifier=mapping.raw_identifier,
        mapping_id=mapping.mapping_id,
        hgnc_id=hgnc_id,
    )


def read_goa_assertions(
    source: FileSource,
    resolver: IdentifierResolver,
    *,
    source_release: str,
    source_sha256: str,
    eligible_hgnc_ids: Collection[str] | None = None,
) -> tuple[AssertionOccurrence, ...]:
    """Read human GOA rows while preserving NOT and evidence qualifiers."""
    assertions: list[AssertionOccurrence] = []
    with open_binary(source) as raw:
        with gzip.GzipFile(fileobj=raw, mode="rb") as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip() or line.startswith("!"):
                        continue
                    columns = line.rstrip("\n").split("\t")
                    if len(columns) < 15 or "taxon:9606" not in columns[12]:
                        continue
                    mapping = resolver.resolve(
                        mapping_id=f"goa:{line_number}:gene",
                        source_id="goa_human",
                        source_release=source_release,
                        witness_id=f"gaf:{line_number}",
                        endpoint_role="annotated_gene",
                        raw_identifier=columns[2],
                        declared_namespace="symbol",
                    )
                    mapped_hgnc_id = (
                        mapping.candidate_hgnc_ids[0]
                        if mapping.status == "unique"
                        else None
                    )
                    if (
                        eligible_hgnc_ids is not None
                        and mapped_hgnc_id not in eligible_hgnc_ids
                    ):
                        continue
                    qualifiers = tuple(
                        sorted(value for value in columns[3].split("|") if value)
                    )
                    record = line.encode("utf-8")
                    assertions.append(
                        build_assertion(
                            source_id="goa_human",
                            source_release=source_release,
                            witness=AssertionWitness(
                                source_sha256=source_sha256,
                                record_locator=f"gaf:{line_number}",
                                record_sha256=sha256_bytes(record),
                            ),
                            relation_class="annotation_membership",
                            participants=(
                                _participant_from_mapping(
                                    mapping, role="annotated_gene"
                                ),
                            ),
                            container_id=columns[4],
                            direction="not_applicable",
                            causal_sign="not_applicable",
                            negated="NOT" in qualifiers,
                            context=AssertionContext(
                                organism="human", assay="GO annotation"
                            ),
                            evidence_codes=(columns[6], *qualifiers),
                            publications=tuple(
                                sorted(
                                    reference
                                    for reference in columns[5].split("|")
                                    if reference
                                )
                            ),
                            providers=(columns[14],),
                        )
                    )
    return tuple(assertions)


def _csv_rows(
    source: FileSource,
    *,
    delimiter: str = ",",
) -> Iterable[tuple[int, list[str], list[str]]]:
    with open_binary(source) as raw:
        stream = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
        try:
            reader = csv.reader(stream, delimiter=delimiter)
            header = next(reader)
            for line_number, row in enumerate(reader, 2):
                yield line_number, header, row
        finally:
            stream.detach()


def _column(header: Sequence[str], *names: str) -> int | None:
    normalized = {value.strip().casefold(): index for index, value in enumerate(header)}
    for name in names:
        index = normalized.get(name.casefold())
        if index is not None:
            return index
    return None


def _epifactors_gene_assertions(
    table: str,
    source: FileSource,
    resolver: IdentifierResolver,
    *,
    source_release: str,
    source_sha256: str,
) -> list[AssertionOccurrence]:
    assertions: list[AssertionOccurrence] = []
    for line_number, header, row in _csv_rows(source):
        symbol_index = _column(
            header, "HGNC_symbol", "HGNC_Symbol", "HGNC approved symbol"
        )
        if symbol_index is None or symbol_index >= len(row):
            raise ValueError(f"EpiFactors {table} lacks its reviewed symbol column")
        symbol = row[symbol_index].strip()
        if not symbol or symbol == "#":
            continue
        mapping = resolver.resolve(
            mapping_id=f"epifactors:{table}:{line_number}:gene",
            source_id="epifactors",
            source_release=source_release,
            witness_id=f"{table}:{line_number}",
            endpoint_role="annotated_gene",
            raw_identifier=symbol,
            declared_namespace="symbol",
        )
        function_index = _column(header, "Function")
        function = (
            row[function_index].strip()
            if function_index is not None and function_index < len(row)
            else ""
        )
        record = canonical_json_bytes(row)
        assertions.append(
            build_assertion(
                source_id="epifactors",
                source_release=source_release,
                witness=AssertionWitness(
                    source_sha256=source_sha256,
                    archive_member=f"EpiGenes_{table}.csv",
                    record_locator=f"csv:{line_number}",
                    record_sha256=sha256_bytes(record),
                ),
                relation_class="annotation_membership",
                participants=(
                    _participant_from_mapping(mapping, role="annotated_gene"),
                ),
                container_id=f"epifactors:{table}:{function or 'unspecified'}",
                direction="not_applicable",
                causal_sign="not_applicable",
                context=AssertionContext(organism="human", assay="curation"),
                providers=("EpiFactors",),
            )
        )
    return assertions


def _complex_component_mapping(
    component: str,
    resolver: IdentifierResolver,
    *,
    mapping_prefix: str,
    source_id: str,
    source_release: str,
    witness_id: str,
) -> MappingRecord | None:
    variants = [
        re.sub(r"\([^)]*\)", "", value).strip()
        for value in component.split("/")
        if value.strip()
    ]
    resolved = [
        resolver.resolve(
            mapping_id=f"{mapping_prefix}:{index}",
            source_id=source_id,
            source_release=source_release,
            witness_id=witness_id,
            endpoint_role="complex_member",
            raw_identifier=variant,
            declared_namespace="symbol",
        )
        for index, variant in enumerate(variants)
    ]
    owners = {
        mapping.candidate_hgnc_ids[0]
        for mapping in resolved
        if mapping.status == "unique"
    }
    if len(owners) != 1:
        return None
    owner = next(iter(owners))
    return next(
        mapping
        for mapping in resolved
        if mapping.candidate_hgnc_ids == (owner,)
    )


def _epifactors_complex_assertions(
    source: FileSource,
    resolver: IdentifierResolver,
    *,
    source_release: str,
    source_sha256: str,
) -> list[AssertionOccurrence]:
    assertions: list[AssertionOccurrence] = []
    for line_number, header, row in _csv_rows(source):
        protein_index = _column(header, "Protein")
        complex_index = _column(header, "Complex_name")
        if protein_index is None or complex_index is None:
            raise ValueError("EpiFactors complexes lack reviewed columns")
        if max(protein_index, complex_index) >= len(row):
            continue
        complex_id = row[complex_index].strip()
        mappings = [
            mapping
            for component_index, component in enumerate(
                row[protein_index].split(",")
            )
            if (
                mapping := _complex_component_mapping(
                    component,
                    resolver,
                    mapping_prefix=(
                        f"epifactors:complexes:{line_number}:{component_index}"
                    ),
                    source_id="epifactors",
                    source_release=source_release,
                    witness_id=f"complexes:{line_number}",
                )
            )
            is not None
        ]
        by_hgnc = {
            mapping.candidate_hgnc_ids[0]: mapping
            for mapping in mappings
            if mapping.status == "unique"
        }
        if not by_hgnc:
            continue
        record = canonical_json_bytes(row)
        assertions.append(
            build_assertion(
                source_id="epifactors",
                source_release=source_release,
                witness=AssertionWitness(
                    source_sha256=source_sha256,
                    archive_member="EpiGenes_complexes.csv",
                    record_locator=f"csv:{line_number}",
                    record_sha256=sha256_bytes(record),
                ),
                relation_class="complex_membership",
                participants=tuple(
                    _participant_from_mapping(
                        by_hgnc[hgnc_id], role="complex_member"
                    )
                    for hgnc_id in sorted(by_hgnc)
                ),
                container_id=f"epifactors:{complex_id}",
                direction="not_applicable",
                causal_sign="not_applicable",
                context=AssertionContext(organism="human", assay="curation"),
                providers=("EpiFactors",),
            )
        )
    return assertions


def read_epifactors_assertions(
    csv_sources: Mapping[str, FileSource],
    resolver: IdentifierResolver,
    *,
    source_release: str,
    source_sha256: Mapping[str, str],
) -> tuple[AssertionOccurrence, ...]:
    """Read the four CSV representations and intentionally ignore XLSX copies."""
    expected = {"main", "complexes", "histones", "lncrnas"}
    if set(csv_sources) != expected or set(source_sha256) != expected:
        raise ValueError("EpiFactors CSV inputs must be main, complexes, histones, lncrnas")
    assertions: list[AssertionOccurrence] = []
    for table in sorted(expected - {"complexes"}):
        assertions.extend(
            _epifactors_gene_assertions(
                table,
                csv_sources[table],
                resolver,
                source_release=source_release,
                source_sha256=source_sha256[table],
            )
        )
    assertions.extend(
        _epifactors_complex_assertions(
            csv_sources["complexes"],
            resolver,
            source_release=source_release,
            source_sha256=source_sha256["complexes"],
        )
    )
    return tuple(sorted(assertions, key=lambda item: item.occurrence_id))


def _complex_portal_tokens(value: str) -> Iterable[str]:
    for part in re.split(r"[|,;]", value):
        token = re.sub(r"\([^)]*\)", "", part).strip()
        token = token.split(":")[-1].strip()
        if token:
            yield token


def read_complex_portal_assertions(
    source: FileSource,
    resolver: IdentifierResolver,
    *,
    source_release: str,
    source_sha256: str,
) -> tuple[AssertionOccurrence, ...]:
    """Keep each human Complex Portal record as one n-ary membership claim."""
    assertions: list[AssertionOccurrence] = []
    for line_number, _header, row in _csv_rows(source, delimiter="\t"):
        if len(row) < 5 or row[3] != "9606":
            continue
        fields = (
            row[1],
            row[2],
            row[4],
            row[9] if len(row) > 9 else "",
            row[16] if len(row) > 16 else "",
        )
        mappings = [
            resolver.resolve(
                mapping_id=f"complex_portal:{line_number}:{index}",
                source_id="complex_portal",
                source_release=source_release,
                witness_id=f"tsv:{line_number}",
                endpoint_role="complex_member",
                raw_identifier=token,
                declared_namespace="symbol",
            )
            for index, token in enumerate(
                token
                for field in fields
                for token in _complex_portal_tokens(field)
            )
        ]
        by_hgnc = {
            mapping.candidate_hgnc_ids[0]: mapping
            for mapping in mappings
            if mapping.status == "unique"
        }
        if not by_hgnc:
            continue
        record = canonical_json_bytes(row)
        assertions.append(
            build_assertion(
                source_id="complex_portal",
                source_release=source_release,
                witness=AssertionWitness(
                    source_sha256=source_sha256,
                    record_locator=f"tsv:{line_number}",
                    record_sha256=sha256_bytes(record),
                ),
                relation_class="complex_membership",
                participants=tuple(
                    _participant_from_mapping(
                        by_hgnc[hgnc_id], role="complex_member"
                    )
                    for hgnc_id in sorted(by_hgnc)
                ),
                container_id=row[0],
                direction="not_applicable",
                causal_sign="not_applicable",
                context=AssertionContext(organism="human", assay="curation"),
                providers=("Complex Portal",),
            )
        )
    return tuple(assertions)


def read_depmap_assertions(
    source: FileSource,
    *,
    source_release: str,
    source_sha256: str,
) -> tuple[AssertionOccurrence, ...]:
    """Read positive coessentiality as association polarity, never causal sign."""
    with open_binary(source) as stream:
        with np.load(stream, allow_pickle=False) as archive:
            hgnc_ids = np.asarray(archive["hgnc_ids"]).astype(str)
            edges = np.asarray(archive["relation_depmap"], dtype=np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("DepMap relation must have shape (2, edges)")
    pairs = sorted(
        {
            tuple(sorted((int(left), int(right))))
            for left, right in edges.T.tolist()
            if left != right
        }
    )
    assertions = []
    for left, right in pairs:
        if min(left, right) < 0 or max(left, right) >= len(hgnc_ids):
            raise ValueError("DepMap relation index is out of range")
        pair = [str(hgnc_ids[left]), str(hgnc_ids[right])]
        record = canonical_json_bytes(pair)
        participants = tuple(
            AssertionParticipant(
                role="associated_gene",
                raw_identifier=hgnc_id,
                mapping_id=f"depmap:{left}:{right}:{index}",
                hgnc_id=hgnc_id,
            )
            for index, hgnc_id in enumerate(pair)
        )
        assertions.append(
            build_assertion(
                source_id="depmap",
                source_release=source_release,
                witness=AssertionWitness(
                    source_sha256=source_sha256,
                    archive_member="relation_depmap",
                    record_locator=f"npz:{left}:{right}",
                    record_sha256=sha256_bytes(record),
                    evidence_layer="derived_relation",
                    derivation_note=(
                        "Pinned DepMap 24Q4 derived coessentiality relation; "
                        "association polarity is not causal sign."
                    ),
                ),
                relation_class="coessentiality",
                participants=participants,
                container_id=None,
                direction="undirected",
                causal_sign="not_applicable",
                association_polarity="positive",
                context=AssertionContext(
                    organism="human", assay="Chronos gene-effect correlation"
                ),
                providers=("DepMap",),
            )
        )
    return tuple(assertions)


def _coverage_record(identifiers: Iterable[str]) -> dict[str, object]:
    values = sorted(set(identifiers))
    return {"count": len(values), "hgnc_ids": values}


def current_comparison_graph_coverage(
    graph: Mapping[str, np.ndarray],
    split_sizes: Mapping[str, int],
    *,
    minimum_fit_peers: int = 3,
) -> dict[str, object]:
    """Audit the pinned current comparison graph using explicit peer semantics."""
    hgnc_ids = np.asarray(graph["hgnc_ids"]).astype(str)
    query = np.asarray(graph["seed_query"], dtype=np.int64)
    node = np.asarray(graph["seed_node"], dtype=np.int64)
    value = np.asarray(graph["seed_value"])
    groups = np.asarray(graph["process_group"], dtype=np.int64)
    if len(hgnc_ids) != sum(split_sizes.values()):
        raise ValueError("Split sizes differ from process graph HGNC axis")
    if len(set(hgnc_ids.tolist())) != len(hgnc_ids):
        raise ValueError("Process graph HGNC identities repeat")
    if not (len(query) == len(node) == len(value)):
        raise ValueError("Process seed arrays differ in length")
    if len(query) and (
        query.min() < 0
        or query.max() >= len(hgnc_ids)
        or node.min() < 0
        or node.max() >= len(groups)
    ):
        raise ValueError("Process seed index is out of range")
    present = value != 0
    direct_rows = set(query[present].tolist())
    supported_rows = set(query[present & (groups[node] >= 0)].tolist())
    fit_count = split_sizes.get("fit")
    if fit_count is None:
        raise ValueError("Process coverage requires a fit split")
    fit_by_process: dict[int, set[int]] = defaultdict(set)
    process_by_query: dict[int, set[int]] = defaultdict(set)
    for row, process in zip(
        query[present].tolist(), node[present].tolist(), strict=True
    ):
        process_by_query[row].add(process)
        if row < fit_count:
            fit_by_process[process].add(row)
    strict_rows = {
        row
        for row, processes in process_by_query.items()
        if any(
            len(fit_by_process[process] - {row}) >= minimum_fit_peers
            for process in processes
        )
    }
    splits: dict[str, object] = {}
    offset = 0
    for name, size in split_sizes.items():
        rows = set(range(offset, offset + size))
        direct = rows & direct_rows
        supported = rows & supported_rows
        strict = rows & strict_rows
        splits[name] = {
            "denominator": size,
            "direct_any": _coverage_record(hgnc_ids[list(direct)]),
            "direct_fit_supported": _coverage_record(hgnc_ids[list(supported)]),
            "direct_fallback_only": _coverage_record(
                hgnc_ids[list(direct - supported)]
            ),
            "strict_self_excluded_fit_peer_support": _coverage_record(
                hgnc_ids[list(strict)]
            ),
        }
        offset += size
    return {
        "schema_version": 2,
        "minimum_fit_peers": minimum_fit_peers,
        "strict_peer_definition": {
            "query_self_excluded": True,
            "peer_split": "fit",
            "minimum_distinct_fit_peers": minimum_fit_peers,
            "requires_nonzero_direct_seed": True,
            "definition": (
                "A query is supported when at least one directly linked process has "
                "the minimum number of distinct nonzero FIT-linked query genes after "
                "removing the query itself when it is in FIT."
            ),
        },
        "splits": splits,
    }


def source_coverage_summary(
    source_genes: Mapping[str, Iterable[str]],
    comparison_graph_genes: Iterable[str],
    split_genes: Mapping[str, Iterable[str]],
) -> dict[str, object]:
    """Report identifier appearance and increments over the current graph."""
    sources = {name: set(values) for name, values in source_genes.items()}
    comparison_graph = set(comparison_graph_genes)
    names = sorted(sources)
    result: dict[str, object] = {}
    for split, values in split_genes.items():
        axis = set(values)
        local = {name: sources[name] & axis for name in names}
        local_comparison = comparison_graph & axis
        union = set().union(*local.values()) if local else set()
        summaries = {}
        for name in names:
            others = set().union(
                *(local[key] for key in names if key != name)
            )
            summaries[name] = {
                "identifier_appearance": _coverage_record(local[name]),
                "current_graph_increment": _coverage_record(
                    local[name] - local_comparison
                ),
                "exclusive_current_graph_increment": _coverage_record(
                    local[name] - local_comparison - others
                ),
            }
        overlaps = {}
        for left_index, left in enumerate(names):
            for right in names[left_index + 1 :]:
                intersection = local[left] & local[right]
                either = local[left] | local[right]
                overlaps[f"{left}|{right}"] = {
                    "intersection": _coverage_record(intersection),
                    "jaccard": len(intersection) / len(either) if either else 0.0,
                }
        result[split] = {
            "denominator": len(axis),
            "sources": summaries,
            "identifier_appearance_union": _coverage_record(union),
            "current_graph_increment_union": _coverage_record(
                union - local_comparison
            ),
            "pairwise_gene_overlap": overlaps,
        }
    return {"schema_version": 2, "splits": result}


def _assertion_stratum(assertion: AssertionOccurrence) -> str:
    if assertion.source_id == "goa_human":
        qualifier = "negated" if assertion.negated else "positive"
        return f"{assertion.relation_class}:{qualifier}"
    return assertion.relation_class


def complete_assertion_coverage_summary(
    assertions: Sequence[AssertionOccurrence],
    split_genes: Mapping[str, Iterable[str]],
) -> dict[str, object]:
    """Stratify complete witnessed claims by relation class and split."""
    complete = [
        assertion
        for assertion in assertions
        if assertion.mapping_status == "unique"
    ]
    strata = sorted({_assertion_stratum(assertion) for assertion in complete})
    result: dict[str, object] = {}
    for split, split_values in split_genes.items():
        axis = set(split_values)
        split_strata: dict[str, object] = {}
        for stratum in strata:
            selected = [
                assertion
                for assertion in complete
                if _assertion_stratum(assertion) == stratum
                and any(
                    participant.hgnc_id in axis
                    for participant in assertion.participants
                )
            ]
            source_names = sorted({item.source_id for item in selected})
            source_claims = {
                source: {
                    item.claim_fingerprint
                    for item in selected
                    if item.source_id == source
                }
                for source in source_names
            }
            source_identifiers = {
                source: {
                    participant.hgnc_id
                    for item in selected
                    if item.source_id == source
                    for participant in item.participants
                    if participant.hgnc_id in axis
                    and participant.hgnc_id is not None
                }
                for source in source_names
            }
            overlaps: dict[str, object] = {}
            for left_index, left in enumerate(source_names):
                for right in source_names[left_index + 1 :]:
                    shared = source_claims[left] & source_claims[right]
                    either = source_claims[left] | source_claims[right]
                    overlaps[f"{left}|{right}"] = {
                        "shared_complete_claim_count": len(shared),
                        "claim_jaccard": len(shared) / len(either) if either else 0.0,
                    }
            split_strata[stratum] = {
                "complete_occurrence_count": len(selected),
                "complete_claim_count": len(
                    {item.claim_fingerprint for item in selected}
                ),
                "identifier_appearance_union": _coverage_record(
                    participant.hgnc_id
                    for item in selected
                    for participant in item.participants
                    if participant.hgnc_id in axis
                    and participant.hgnc_id is not None
                ),
                "sources": {
                    source: {
                        "complete_occurrence_count": sum(
                            item.source_id == source for item in selected
                        ),
                        "complete_claim_count": len(source_claims[source]),
                        "identifier_appearance": _coverage_record(
                            source_identifiers[source]
                        ),
                    }
                    for source in source_names
                },
                "pairwise_complete_claim_overlap": overlaps,
            }
        result[split] = {
            "denominator": len(axis),
            "relation_strata": split_strata,
        }
    return {
        "schema_version": 1,
        "complete_definition": (
            "Every assertion participant has exactly one resolved HGNC identity; "
            "split membership requires at least one participant in that split."
        ),
        "goa_negation_separated": True,
        "splits": result,
    }
