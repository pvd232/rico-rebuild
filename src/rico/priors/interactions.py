"""Build source-attributed interaction priors on the canonical gene axis."""

from __future__ import annotations

import csv
import gzip
import io
import re
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import BinaryIO, Literal, Self
from xml.etree import ElementTree

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.utils.extmath import randomized_svd
from viper.config import BuildConfig

from rico.files import FileSource, open_binary
from rico.hashing import array_bytes_sha256, sha256_bytes, sha256_stream
from rico.identifiers import GeneCatalog
from rico.serialization import compact_canonical_json_bytes

INTERACTION_SOURCES = (
    "biogrid",
    "intact",
    "huri",
    "apid",
    "complex_portal",
    "comppi_interactions",
)
COMPARTMENTS = (
    "cytosol",
    "nucleus",
    "mitochondrion",
    "secretory-pathway",
    "membrane",
    "extracellular",
)
HISTORICAL_INTACT_PREFIX_BYTES = 1_170_222_081


class InteractionModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceIdentity(InteractionModel):
    input_name: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class PpiUnionConfig(BuildConfig):
    sources: tuple[SourceIdentity, ...]

    @model_validator(mode="after")
    def validate_sources(self) -> Self:
        expected = set(INTERACTION_SOURCES) | {"comppi_localizations"}
        observed = {source.source_id for source in self.sources}
        if observed != expected or len(self.sources) != len(expected):
            raise ValueError(f"interaction sources must be exactly {sorted(expected)}")
        input_names = tuple(source.input_name for source in self.sources)
        if len(input_names) != len(set(input_names)):
            raise ValueError("interaction source input names must be unique")
        return self


class CompressionConfig(BuildConfig):
    output_dim: int = Field(default=128, ge=1)
    algorithm: Literal["randomized_centered_svd"] = "randomized_centered_svd"
    seed: int = 0
    power_iterations: int = Field(default=7, ge=0)


class CorumConfig(BuildConfig):
    source: SourceIdentity
    output_dim: int = Field(default=128, ge=1)
    minimum_members: int = Field(default=3, ge=1)
    maximum_members: int = Field(default=200, ge=1)


@dataclass(frozen=True)
class Edge:
    source_index: int
    raw_record_id: int
    row_a: int
    row_b: int
    weight: float
    degree_weight: float


@dataclass(frozen=True)
class _ParserContext:
    """Bind one provider parser to canonical identifier lookups."""

    source_id: str
    source_index: int
    symbols: Mapping[str, int]
    ensembl: Mapping[str, int]
    accessions: Mapping[str, int]


@dataclass(frozen=True)
class _InteractionSourceResult:
    """Carry one provider's matrix columns and normalized edges."""

    adjacency: np.ndarray
    presence: np.ndarray
    degree: np.ndarray
    edges: tuple[Edge, ...]
    rows_read: int


@dataclass(frozen=True)
class ArrayResult:
    matrix: np.ndarray
    mask: np.ndarray
    hgnc_ids: tuple[str, ...]
    metadata: dict[str, object]


@dataclass(frozen=True)
class UnionResult(ArrayResult):
    edges: tuple[Edge, ...]


def row_axis_sha256(catalog: GeneCatalog) -> str:
    return sha256_bytes(
        compact_canonical_json_bytes([gene.hgnc_id for gene in catalog.genes])
    )


@contextmanager
def verified_source(source: FileSource, identity: SourceIdentity) -> Iterator[BinaryIO]:
    """Parse the same bytes that matched the provider file in the source catalog.

    An earlier IntAct download stopped mid-record. Reject that prefix before
    hashing the entire file, even if the manifest also describes the prefix.
    """
    with open_binary(source) as stream:
        size = stream.seek(0, 2)
        if identity.source_id == "intact" and size == HISTORICAL_INTACT_PREFIX_BYTES:
            raise ValueError("IntAct input is the known truncated historical prefix")
        stream.seek(0)
        if size != identity.bytes or sha256_stream(stream) != identity.sha256:
            raise ValueError(
                f"{identity.source_id} bytes do not match the pinned source identity"
            )
        stream.seek(0)
        yield stream


def _lookups(catalog: GeneCatalog) -> tuple[dict[str, int], dict[str, int]]:
    symbols: dict[str, int] = {}
    ensembl: dict[str, int] = {}
    for row, gene in enumerate(catalog.genes):
        for label in (gene.symbol, *gene.aliases):
            symbols[label.casefold()] = row
        if gene.ensembl_gene_id:
            ensembl[gene.ensembl_gene_id] = row
    return symbols, ensembl


def _tokens(value: object) -> Iterable[str]:
    for part in (
        str(value)
        .replace("(", "|")
        .replace(")", "|")
        .replace(",", "|")
        .replace(";", "|")
        .split("|")
    ):
        token = part.strip().split(":")[-1].split("(")[0].strip()
        if token:
            yield token.casefold()


def _resolve(fields: Iterable[object], symbols: Mapping[str, int]) -> int | None:
    for field in fields:
        for token in _tokens(field):
            if token in symbols:
                return symbols[token]
    return None


def _append(
    edges: list[Edge],
    source_index: int,
    record: int,
    a: int | None,
    b: int | None,
    weight: float,
    degree_weight: float | None = None,
) -> None:
    if a is None and b is None:
        return
    edges.append(
        Edge(
            source_index,
            record,
            -1 if a is None else a,
            -1 if b is None else b,
            weight,
            weight if degree_weight is None else degree_weight,
        )
    )


def _parse_tabular(
    stream_bytes: BinaryIO,
    context: _ParserContext,
) -> tuple[list[Edge], int]:
    if context.source_id == "biogrid":
        return _parse_biogrid(stream_bytes, context.symbols, context.source_index)
    edges: list[Edge] = []
    count = 0
    raw = (
        gzip.GzipFile(fileobj=stream_bytes, mode="rb")
        if context.source_id.startswith("comppi_")
        else stream_bytes
    )
    stream = io.TextIOWrapper(raw, encoding="utf-8")
    try:
        reader = csv.reader(stream, delimiter="\t")
        if context.source_id in {"apid", "comppi_interactions"}:
            next(reader, None)
        for count, row in enumerate(reader, 1):
            _append_tabular_row(edges, context, count, row)
    finally:
        # VIPER still needs the borrowed binary stream for verification.
        if raw is stream_bytes:
            stream.detach()
        else:
            stream.close()
    return edges, count


def _parse_biogrid(
    stream_bytes: BinaryIO,
    symbols: Mapping[str, int],
    source_index: int,
) -> tuple[list[Edge], int]:
    """Parse the one physical human-interaction table in a BioGRID archive."""
    edges: list[Edge] = []
    count = 0
    with zipfile.ZipFile(stream_bytes) as archive:
        members = sorted(
            name
            for name in archive.namelist()
            if "Homo_sapiens" in name and name.endswith(".txt")
        )
        if len(members) != 1:
            raise ValueError("BioGRID archive must contain one human interaction table")
        with archive.open(members[0]) as raw:
            reader = csv.DictReader(
                io.TextIOWrapper(raw, encoding="utf-8"), delimiter="\t"
            )
            for count, row in enumerate(reader, 1):
                if (
                    str(row.get("Experimental System Type", "")).casefold()
                    != "physical"
                ):
                    continue
                _append(
                    edges,
                    source_index,
                    count,
                    _resolve((row.get("Official Symbol Interactor A", ""),), symbols),
                    _resolve((row.get("Official Symbol Interactor B", ""),), symbols),
                    1.0,
                )
    return edges, count


def _append_tabular_row(
    edges: list[Edge],
    context: _ParserContext,
    record: int,
    row: list[str],
) -> None:
    """Normalize one provider row into zero or more interaction edges."""
    if context.source_id == "intact":
        if (
            not row
            or row[0].startswith("#")
            or len(row) < 11
            or "taxid:9606" not in row[9]
            or "taxid:9606" not in row[10]
        ):
            return
        _append(
            edges,
            context.source_index,
            record,
            _resolve((row[0], row[2], row[4]), context.symbols),
            _resolve((row[1], row[3], row[5]), context.symbols),
            1.0,
        )
        return
    if context.source_id == "huri":
        if len(row) >= 2:
            _append(
                edges,
                context.source_index,
                record,
                context.ensembl.get(row[0].split(".")[0]),
                context.ensembl.get(row[1].split(".")[0]),
                1.0,
            )
        return
    if context.source_id == "apid":
        _append_apid_row(edges, context, record, row)
        return
    if context.source_id == "comppi_interactions":
        _append_comppi_interaction_row(edges, context, record, row)
        return
    if context.source_id == "complex_portal" and record != 1 and len(row) >= 5:
        if row[3] == "9606":
            _append_complex_portal_edges(
                edges, context.source_index, record, row, context.symbols
            )


def _append_apid_row(
    edges: list[Edge],
    context: _ParserContext,
    record: int,
    row: list[str],
) -> None:
    """Normalize one APID MITAB row."""
    if len(row) < 11 or not _is_human_taxon(row[9]) or not _is_human_taxon(row[10]):
        return
    _append(
        edges,
        context.source_index,
        record,
        _resolve_apid_endpoint(row[4], row[2], row[0], context),
        _resolve_apid_endpoint(row[5], row[3], row[1], context),
        1.0,
    )


def _resolve_apid_endpoint(
    aliases: str, alternative_ids: str, protein_ids: str, context: _ParserContext
) -> int | None:
    """Resolve gene names first, then the typed UniProt protein identifiers."""
    gene = _resolve((aliases, alternative_ids), context.symbols)
    if gene is not None:
        return gene
    for token in _tokens(protein_ids):
        gene = context.accessions.get(token.upper())
        if gene is not None:
            return gene
    return None


def _append_comppi_interaction_row(
    edges: list[Edge],
    context: _ParserContext,
    record: int,
    row: list[str],
) -> None:
    """Normalize one ComPPI interaction row."""
    if len(row) < 9 or row[3] != "9606" or row[7] != "9606":
        return
    _append(
        edges,
        context.source_index,
        record,
        _resolve((row[0], row[2]), context.symbols),
        _resolve((row[4], row[6]), context.symbols),
        max(0.0, float(row[8])),
    )


def _is_human_taxon(value: str) -> bool:
    """Return whether a MITAB taxon field identifies Homo sapiens."""
    return value in {"9606", "taxid:9606"} or value.startswith("taxid:9606(")


def _append_complex_portal_edges(
    edges: list[Edge],
    source_index: int,
    record: int,
    row: list[str],
    symbols: Mapping[str, int],
) -> None:
    """Expand one complex into node-presence and undirected pair edges."""
    resolved = {
        row_index
        for field in (
            row[1],
            row[2],
            row[4],
            row[9] if len(row) > 9 else "",
            row[16] if len(row) > 16 else "",
        )
        for token in _tokens(field)
        if (row_index := _resolve((token,), symbols)) is not None
    }
    rows = sorted(resolved)
    for row_index in rows:
        _append(edges, source_index, record, row_index, None, 0.0, 0.0)
    for index, row_a in enumerate(rows):
        for row_b in rows[index + 1 :]:
            _append(edges, source_index, record, row_a, row_b, 1.0, 2.0)


def build_ppi_union(
    catalog: GeneCatalog,
    accession_by_hgnc: Mapping[str, tuple[str, ...]],
    paths: Mapping[str, FileSource],
    config: PpiUnionConfig,
) -> UnionResult:
    """Build provider blocks using gene symbols and HGNC-assigned UniProt IDs."""
    symbols, ensembl = _lookups(catalog)
    row_by_hgnc = {gene.hgnc_id: row for row, gene in enumerate(catalog.genes)}
    accessions = {
        accession: row_by_hgnc[identity]
        for identity, assigned in accession_by_hgnc.items()
        if identity in row_by_hgnc
        for accession in assigned
    }
    n = len(catalog.genes)
    matrices: list[np.ndarray] = []
    presences: list[np.ndarray] = []
    degrees: list[np.ndarray] = []
    all_edges: list[Edge] = []
    source_metadata: list[dict[str, object]] = []
    identities = {source.source_id: source for source in config.sources}
    for source_index, source_id in enumerate(INTERACTION_SOURCES):
        identity = identities[source_id]
        result = _build_interaction_source(
            paths[identity.input_name],
            identity,
            _ParserContext(source_id, source_index, symbols, ensembl, accessions),
            n,
        )
        matrices.append(result.adjacency)
        presences.append(result.presence[:, None])
        degrees.append(np.log1p(result.degree)[:, None])
        all_edges.extend(result.edges)
        source_metadata.append(
            {
                **identity.model_dump(),
                "rows_read": result.rows_read,
                "accepted_edges": len(result.edges),
            }
        )
    loc_identity = identities["comppi_localizations"]
    loc_path = paths[loc_identity.input_name]
    with verified_source(loc_path, loc_identity) as stream:
        localization, rows_read = _build_localization_matrix(stream, symbols, n)
    source_metadata.append({**loc_identity.model_dump(), "rows_read": rows_read})
    matrix = np.concatenate([*matrices, *presences, *degrees, localization], axis=1)
    mask = np.any(matrix != 0, axis=1)
    hgnc_ids = tuple(gene.hgnc_id for gene in catalog.genes)
    metadata: dict[str, object] = {
        "schema_version": "ppi_union.v1",
        "algorithm": "source_specific_adjacency_presence_degree_localization",
        "source_order": INTERACTION_SOURCES,
        "sources": source_metadata,
        "row_axis_sha256": row_axis_sha256(catalog),
        "matrix_sha256": array_bytes_sha256(matrix),
        "mask_sha256": array_bytes_sha256(mask),
        "parity_classification": "historical_comparison_unavailable",
    }
    return UnionResult(matrix, mask, hgnc_ids, metadata, tuple(all_edges))


def _build_interaction_source(
    path: FileSource,
    identity: SourceIdentity,
    context: _ParserContext,
    gene_count: int,
) -> _InteractionSourceResult:
    """Verify, parse, and tensorize one interaction provider."""
    with verified_source(path, identity) as stream:
        edges, rows_read = _parse_tabular(stream, context)
    adjacency = np.zeros((gene_count, gene_count), dtype=np.float32)
    presence = np.zeros(gene_count, dtype=np.float32)
    degree = np.zeros(gene_count, dtype=np.float32)
    for edge in edges:
        for row in (edge.row_a, edge.row_b):
            if row >= 0:
                presence[row] = 1
                degree[row] += edge.degree_weight
        if edge.row_a >= 0 and edge.row_b >= 0 and edge.row_a != edge.row_b:
            adjacency[edge.row_a, edge.row_b] += edge.weight
            adjacency[edge.row_b, edge.row_a] += edge.weight
    return _InteractionSourceResult(
        adjacency=adjacency,
        presence=presence,
        degree=degree,
        edges=tuple(edges),
        rows_read=rows_read,
    )


def _build_localization_matrix(
    stream_bytes: BinaryIO,
    symbols: Mapping[str, int],
    gene_count: int,
) -> tuple[np.ndarray, int]:
    """Build deterministic ComPPI localization columns."""
    matrix = np.zeros((gene_count, len(COMPARTMENTS)), dtype=np.float32)
    rows_read = 0
    with gzip.open(stream_bytes, "rt", encoding="utf-8") as stream:
        reader = csv.reader(stream, delimiter="\t")
        next(reader, None)
        for rows_read, row in enumerate(reader, 1):
            if len(row) < 9 or row[8] != "9606":
                continue
            gene = _resolve((row[0], row[2]), symbols)
            if gene is None:
                continue
            for token in row[3].split("|"):
                if ":" not in token:
                    continue
                name, score = token.split(":", 1)
                normalized_name = name.casefold()
                if normalized_name in COMPARTMENTS:
                    column = COMPARTMENTS.index(normalized_name)
                    matrix[gene, column] = max(matrix[gene, column], float(score))
    return matrix, rows_read


def compress_ppi_spectral(union: UnionResult, config: CompressionConfig) -> ArrayResult:
    covered_input = union.matrix[union.mask].astype(np.float32)
    centered = covered_input - covered_input.mean(axis=0, keepdims=True)
    width = min(config.output_dim, min(centered.shape))
    # scikit-learn accepts an integer n_iter, but its installed stub declares str.
    u, singular, _ = randomized_svd(
        centered,
        n_components=width,
        n_iter=config.power_iterations,  # pyright: ignore[reportArgumentType]
        random_state=config.seed,
        flip_sign=True,
    )
    covered = (u[:, :width] * singular[:width]).astype(np.float32)
    for column in range(width):
        pivot = int(np.argmax(np.abs(covered[:, column])))
        if covered[pivot, column] < 0:
            covered[:, column] *= -1
    matrix = np.zeros((union.matrix.shape[0], config.output_dim), dtype=np.float32)
    matrix[union.mask, :width] = covered
    metadata = {
        "schema_version": "ppi_spectral.v1",
        "algorithm": config.algorithm,
        "output_dim": config.output_dim,
        "seed": config.seed,
        "power_iterations": config.power_iterations,
        "input_matrix_sha256": union.metadata["matrix_sha256"],
        "row_axis_sha256": union.metadata["row_axis_sha256"],
        "matrix_sha256": array_bytes_sha256(matrix),
        "mask_sha256": array_bytes_sha256(union.mask),
        "parity_classification": "historical_comparison_unavailable",
    }
    return ArrayResult(matrix, union.mask.copy(), union.hgnc_ids, metadata)


def complex_members[T](
    identifier: str,
    direct_rows: Mapping[str, set[T]],
    references: Mapping[str, set[str]],
) -> set[T]:
    """Collect genes from a CORUM complex and its referenced subcomplexes."""
    pending = [identifier]
    seen = set()
    members: set[T] = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        members.update(direct_rows.get(current, ()))
        pending.extend(references.get(current, ()))
    return members


def build_corum(
    catalog: GeneCatalog,
    accession_by_hgnc: Mapping[str, tuple[str, ...]],
    source_path: FileSource,
    ppi_union_metadata: Mapping[str, object],
    config: CorumConfig,
) -> ArrayResult:
    with (
        verified_source(source_path, config.source) as stream,
        gzip.open(stream, "rb") as source,
    ):
        payload = source.read()
    accession_to_rows = {
        accession: row
        for row, gene in enumerate(catalog.genes)
        for accession in accession_by_hgnc.get(gene.hgnc_id, ())
    }
    root = ElementTree.fromstring(payload)
    rdf_id = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}ID"
    rdf_about = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about"
    rdf_resource = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"
    elements: dict[str, ElementTree.Element] = {}
    for element in root.iter():
        identifier = element.attrib.get(rdf_id) or element.attrib.get(rdf_about)
        if identifier:
            elements[identifier.removeprefix("#")] = element
    accession_pattern = re.compile(r"(?<![A-Z0-9])([A-Z0-9]{6,10})(?![A-Z0-9])")
    direct_rows: dict[str, set[int]] = {}
    references: dict[str, set[str]] = {}
    for identifier, element in elements.items():
        serialized = ElementTree.tostring(element, encoding="unicode")
        direct_rows[identifier] = {
            accession_to_rows[accession]
            for accession in accession_pattern.findall(serialized)
            if accession in accession_to_rows
        }
        references[identifier] = {
            target.removeprefix("#")
            for node in element.iter()
            if (target := node.attrib.get(rdf_resource)) is not None
        }

    complexes = {
        identifier: complex_members(identifier, direct_rows, references)
        for identifier, element in elements.items()
        if element.tag.rsplit("}", 1)[-1] == "Complex"
    }
    selected = sorted(
        (
            (members, name)
            for name, members in complexes.items()
            if config.minimum_members <= len(members) <= config.maximum_members
        ),
        key=lambda item: (len(item[0]), item[1]),
    )
    selected = selected[: config.output_dim]
    matrix = np.zeros((len(catalog.genes), config.output_dim), dtype=np.float32)
    for column, (members, _) in enumerate(selected):
        matrix[list(members), column] = 1.0
    mask = np.any(matrix != 0, axis=1)
    if ppi_union_metadata.get("row_axis_sha256") != row_axis_sha256(catalog):
        raise ValueError("CORUM and ppi_union row axes differ")
    metadata = {
        "schema_version": "corum.v1",
        "algorithm": "deterministic_complex_membership",
        "config": config.model_dump(mode="json"),
        "ppi_union_matrix_sha256": ppi_union_metadata["matrix_sha256"],
        "row_axis_sha256": row_axis_sha256(catalog),
        "matrix_sha256": array_bytes_sha256(matrix),
        "mask_sha256": array_bytes_sha256(mask),
        "parity_classification": "historical_comparison_unavailable",
    }
    return ArrayResult(
        matrix, mask, tuple(gene.hgnc_id for gene in catalog.genes), metadata
    )
