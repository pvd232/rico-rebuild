"""Build canonical K562 protein-domain features from verified UniProt rows."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rico.cell_types.k562.identifiers import (
    UniProtFeatureRequestManifest,
    UniProtRequestChunk,
)
from rico.config import ProteinDomainConfig
from rico.identifiers import GeneCatalog
from rico.priors.uniprot import (
    UniProtFeatureRow,
    UniProtFeatureSourceIndex,
    UniProtResponseChunkIndex,
    read_uniprot_feature_rows,
)
from rico.serialization import canonical_model_json_bytes


class ProteinDomainMetadata(BaseModel):
    """Retain the inputs, row axis, vocabulary, and coverage of one build."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = Field(
        default=1,
        description="Serialization version of the protein-domain metadata schema.",
    )
    catalog_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the canonical GeneCatalog JSON bytes.",
    )
    request_manifest_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the UniProt request manifest JSON bytes.",
    )
    accession_list_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the complete catalog-derived accession universe.",
    )
    hgnc_ids: tuple[str, ...] = Field(
        min_length=1,
        description="Canonical matrix row axis in GeneCatalog order.",
    )
    vocabulary: tuple[str, ...] = Field(
        min_length=1,
        description="Retained protein domains in matrix-column order.",
    )
    document_frequencies: tuple[int, ...] = Field(
        min_length=1,
        description="Catalog gene count associated with each vocabulary domain.",
    )
    inverse_document_frequencies: tuple[float, ...] = Field(
        min_length=1,
        description="Smoothed inverse frequency associated with each domain.",
    )
    maximum_document_count: int = Field(
        gt=0,
        description="Largest gene count allowed for one retained domain.",
    )
    maximum_dimensions: int = Field(
        gt=0,
        description="Configured upper bound on retained vocabulary size.",
    )
    maximum_active_per_gene: int = Field(
        gt=0,
        description="Configured upper bound on active domains in one row.",
    )
    covered_gene_count: int = Field(
        ge=0,
        description="Number of catalog genes with at least one retained domain.",
    )
    coverage: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction of catalog genes with at least one retained domain.",
    )
    duplicate_row_count: int = Field(
        ge=0,
        description="Covered rows duplicating another row's active domains.",
    )
    duplicate_row_rate: float = Field(
        ge=0.0,
        le=1.0,
        description="Duplicate count divided by covered gene count.",
    )
    missing_accessions: tuple[str, ...] = Field(
        description="Requested accessions missing from the verified UniProt responses.",
    )
    row_identity: Literal["hgnc_id"] = Field(
        default="hgnc_id",
        description="Canonical identifier stored on the matrix row axis.",
    )
    selection_policy: Literal["rarest_then_lexical"] = Field(
        default="rarest_then_lexical",
        description="Stable tie rule used to select and order retained domains.",
    )
    matrix_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the row-major float32 matrix bytes.",
    )
    mask_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the boolean coverage-mask bytes.",
    )

    @model_validator(mode="after")
    def validate_axes(self) -> Self:
        """Keep parallel vocabulary arrays and row coverage internally consistent."""
        width = len(self.vocabulary)
        if len(self.document_frequencies) != width:
            raise ValueError("document frequencies differ from vocabulary width")
        if len(self.inverse_document_frequencies) != width:
            raise ValueError("inverse frequencies differ from vocabulary width")
        if len(self.hgnc_ids) != len(set(self.hgnc_ids)):
            raise ValueError("protein-domain row axis repeats an HGNC identifier")
        expected_coverage = self.covered_gene_count / len(self.hgnc_ids)
        if not math.isclose(self.coverage, expected_coverage, abs_tol=1e-12):
            raise ValueError("protein-domain coverage differs from its row counts")
        return self


@dataclass(frozen=True)
class ProteinDomainBuild:
    """Hold the arrays and metadata written by one protein-domain stage."""

    matrix: np.ndarray
    mask: np.ndarray
    hgnc_ids: tuple[str, ...]
    metadata: ProteinDomainMetadata


class ProteinDomainBaselineReference(BaseModel):
    """Describe the retained output that a new protein-domain build must match."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = Field(
        default=1,
        description="Serialization version of the baseline-reference schema.",
    )
    name: str = Field(
        min_length=1,
        description="Stable name of the retained protein-domain baseline.",
    )
    row_count: int = Field(
        gt=0,
        description="Number of gene rows in the retained matrix.",
    )
    dimension_count: int = Field(
        gt=0,
        description="Number of domain columns in the retained matrix.",
    )
    covered_gene_count: int = Field(
        ge=0,
        description="Number of retained rows with at least one active domain.",
    )
    matrix_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the retained row-major float32 matrix bytes.",
    )
    mask_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the retained boolean coverage-mask bytes.",
    )
    row_identity: Literal["symbol", "hgnc_id"] = Field(
        description="Identifier kind stored on the retained matrix row axis.",
    )
    selection_policy: Literal["legacy_numpy_argsort", "rarest_then_lexical"] = Field(
        description="Tie and ordering rule used to choose retained domains."
    )

    @model_validator(mode="after")
    def validate_coverage(self) -> Self:
        """Reject a covered-gene count larger than the retained row axis."""
        if self.covered_gene_count > self.row_count:
            raise ValueError("covered gene count exceeds protein-domain row count")
        return self


class ProteinDomainComparisonReport(BaseModel):
    """Classify one repeatable modern build against a retained baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = Field(
        default=1,
        description="Serialization version of the comparison-report schema.",
    )
    classification: Literal["exact_reference", "repeated_modern_baseline"] = Field(
        description="Whether the repeated modern build exactly matches the reference."
    )
    reference: ProteinDomainBaselineReference = Field(
        description="Retained baseline used for the comparison."
    )
    modern_metadata_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the shared canonical metadata for both modern builds.",
    )
    modern_row_count: int = Field(
        gt=0,
        description="Number of gene rows in both modern builds.",
    )
    modern_dimension_count: int = Field(
        gt=0,
        description="Number of domain columns in both modern builds.",
    )
    modern_covered_gene_count: int = Field(
        ge=0,
        description="Number of modern rows with at least one active domain.",
    )
    modern_matrix_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 shared by both modern matrix arrays.",
    )
    modern_mask_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 shared by both modern coverage masks.",
    )
    modern_row_identity: Literal["hgnc_id"] = Field(
        description="Identifier kind stored on both modern row axes."
    )
    modern_selection_policy: Literal["rarest_then_lexical"] = Field(
        description="Tie and ordering rule used by both modern builds."
    )
    repeat_count: Literal[2] = Field(
        default=2,
        description="Number of independently computed modern builds compared.",
    )
    differences: tuple[str, ...] = Field(
        description="Sorted reference properties that differ from the modern build."
    )

    @model_validator(mode="after")
    def validate_classification(self) -> Self:
        """Derive the required differences and classification from recorded values."""
        if self.modern_covered_gene_count > self.modern_row_count:
            raise ValueError("modern covered gene count exceeds its row count")
        expected_differences = _protein_domain_differences(
            self.reference,
            row_count=self.modern_row_count,
            dimension_count=self.modern_dimension_count,
            covered_gene_count=self.modern_covered_gene_count,
            matrix_sha256=self.modern_matrix_sha256,
            mask_sha256=self.modern_mask_sha256,
            row_identity=self.modern_row_identity,
            selection_policy=self.modern_selection_policy,
        )
        if self.differences != expected_differences:
            raise ValueError("protein-domain differences do not match recorded values")
        expected_classification = (
            "repeated_modern_baseline" if expected_differences else "exact_reference"
        )
        if self.classification != expected_classification:
            raise ValueError("protein-domain classification does not match differences")
        return self


def load_protein_domain_inputs(
    gene_catalog_path: Path,
    request_manifest_path: Path,
    source_index_path: Path,
    response_paths: Mapping[str, Path],
) -> tuple[
    GeneCatalog,
    UniProtFeatureRequestManifest,
    UniProtFeatureSourceIndex,
    tuple[UniProtFeatureRow, ...],
]:
    """Load and cross-check the retained catalog, request, index, and responses."""
    catalog_bytes = gene_catalog_path.read_bytes()
    request_bytes = request_manifest_path.read_bytes()
    catalog = GeneCatalog.model_validate_json(catalog_bytes)
    requests = UniProtFeatureRequestManifest.model_validate_json(request_bytes)
    source_index = UniProtFeatureSourceIndex.model_validate_json(
        source_index_path.read_bytes()
    )
    _validate_source_bindings(
        catalog_bytes, request_bytes, catalog, requests, source_index
    )
    index_by_request = {chunk.request_id: chunk for chunk in source_index.chunks}
    expected_ids = {chunk.request_id for chunk in requests.chunks}
    if set(response_paths) != expected_ids:
        raise ValueError("UniProt responses do not exactly cover the request chunks")
    if set(index_by_request) != expected_ids:
        raise ValueError("source index does not exactly cover the request chunks")
    rows = tuple(
        row
        for request in requests.chunks
        for row in _load_feature_chunk(
            request,
            index_by_request[request.request_id],
            response_paths[request.request_id],
        )
    )
    _validate_feature_rows(rows, source_index)
    return catalog, requests, source_index, rows


def _validate_source_bindings(
    catalog_bytes: bytes,
    request_bytes: bytes,
    catalog: GeneCatalog,
    requests: UniProtFeatureRequestManifest,
    source_index: UniProtFeatureSourceIndex,
) -> None:
    """Require catalog, request manifest, and source index to share one identity."""
    if hashlib.sha256(catalog_bytes).hexdigest() != requests.catalog_sha256:
        raise ValueError("request manifest belongs to a different gene catalog")
    if (
        hashlib.sha256(request_bytes).hexdigest()
        != source_index.request_manifest_sha256
    ):
        raise ValueError("source index belongs to a different request manifest")
    if requests.catalog_sha256 != source_index.catalog_sha256:
        raise ValueError("source index belongs to a different gene catalog")
    if requests.accession_list_sha256 != source_index.accession_list_sha256:
        raise ValueError("source index belongs to a different accession universe")
    catalog_ids = {gene.hgnc_id for gene in catalog.genes}
    request_ids = {
        *(assignment.hgnc_id for assignment in requests.gene_accessions),
        *(gene.hgnc_id for gene in requests.excluded_genes),
    }
    if request_ids != catalog_ids:
        raise ValueError("UniProt eligibility does not exactly cover the gene catalog")


def _load_feature_chunk(
    request: UniProtRequestChunk,
    indexed: UniProtResponseChunkIndex,
    path: Path,
) -> tuple[UniProtFeatureRow, ...]:
    """Verify and parse one indexed UniProt response chunk."""
    raw = path.read_bytes()
    if len(raw) != indexed.bytes:
        raise ValueError(
            f"UniProt response byte count changed for {request.request_id}"
        )
    if hashlib.sha256(raw).hexdigest() != indexed.sha256:
        raise ValueError(f"UniProt response SHA-256 changed for {request.request_id}")
    rows = read_uniprot_feature_rows(path)
    returned = tuple(row.accession for row in rows)
    if returned != indexed.returned_accessions:
        raise ValueError(f"UniProt response rows changed for {request.request_id}")
    missing = tuple(sorted(set(request.accessions).difference(returned)))
    if missing != indexed.missing_accessions:
        raise ValueError(f"UniProt missing accessions changed for {request.request_id}")
    return rows


def _validate_feature_rows(
    rows: tuple[UniProtFeatureRow, ...],
    source_index: UniProtFeatureSourceIndex,
) -> None:
    """Require unique collected rows to equal the verified source index."""
    accessions = tuple(row.accession for row in rows)
    if len(accessions) != len(set(accessions)):
        raise ValueError("one accession appears in multiple UniProt response chunks")
    indexed_accessions = tuple(
        sorted(
            accession
            for chunk in source_index.chunks
            for accession in chunk.returned_accessions
        )
    )
    if tuple(sorted(accessions)) != indexed_accessions:
        raise ValueError("UniProt response rows differ from the verified source index")


def build_protein_domains(
    catalog: GeneCatalog,
    requests: UniProtFeatureRequestManifest,
    source_index: UniProtFeatureSourceIndex,
    rows: tuple[UniProtFeatureRow, ...],
    config: ProteinDomainConfig,
) -> ProteinDomainBuild:
    """Construct deterministic binary protein-domain rows in catalog order."""
    row_by_accession = {row.accession: row for row in rows}
    if len(row_by_accession) != len(rows):
        raise ValueError("UniProt feature rows repeat an accession")
    requested = set(requests.accessions)
    extras = sorted(set(row_by_accession).difference(requested))
    if extras:
        raise ValueError(
            f"UniProt feature rows contain unrequested accessions: {extras}"
        )

    accessions_by_gene = {
        assignment.hgnc_id: assignment.accessions
        for assignment in requests.gene_accessions
    }
    memberships: list[set[str]] = []
    for gene in catalog.genes:
        domains: set[str] = set()
        for accession in accessions_by_gene.get(gene.hgnc_id, ()):
            row = row_by_accession.get(accession)
            if row is None:
                continue
            domains.update(f"PFAM:{value}" for value in row.pfam_ids)
            domains.update(f"IPR:{value}" for value in row.interpro_ids)
        memberships.append(domains)

    document_frequencies = Counter(
        domain for domains in memberships for domain in domains
    )
    maximum_document_count = math.floor(
        config.maximum_document_fraction * len(catalog.genes)
    )
    candidates = tuple(
        domain
        for domain, count in document_frequencies.items()
        if 1 <= count <= maximum_document_count
    )
    if not candidates:
        raise ValueError("protein-domain vocabulary is empty after frequency filtering")
    ranked = tuple(
        sorted(candidates, key=lambda domain: (document_frequencies[domain], domain))
    )
    vocabulary = ranked[: config.maximum_dimensions]
    vocabulary_set = set(vocabulary)
    retained_memberships = tuple(
        tuple(
            sorted(
                domains.intersection(vocabulary_set),
                key=lambda domain: (document_frequencies[domain], domain),
            )[: config.maximum_active_per_gene]
        )
        for domains in memberships
    )
    matrix = np.zeros((len(catalog.genes), len(vocabulary)), dtype=np.float32)
    column_by_domain = {domain: index for index, domain in enumerate(vocabulary)}
    for row_index, row_domains in enumerate(retained_memberships):
        for domain in row_domains:
            matrix[row_index, column_by_domain[domain]] = 1.0
    mask = np.any(matrix != 0.0, axis=1)
    covered_rows = tuple(
        tuple(np.flatnonzero(matrix[index]).tolist())
        for index in range(len(catalog.genes))
        if mask[index]
    )
    duplicate_rows = len(covered_rows) - len(set(covered_rows))
    duplicate_rate = duplicate_rows / max(len(covered_rows), 1)
    if duplicate_rate > config.maximum_duplicate_rate:
        raise ValueError(
            f"protein-domain duplicate row rate {duplicate_rate:.6f} exceeds "
            f"{config.maximum_duplicate_rate:.6f}"
        )
    document_frequency_values = tuple(
        document_frequencies[domain] for domain in vocabulary
    )
    inverse_document_frequencies = tuple(
        math.log((len(catalog.genes) + 1.0) / (count + 1.0))
        for count in document_frequency_values
    )
    hgnc_ids = tuple(gene.hgnc_id for gene in catalog.genes)
    metadata = ProteinDomainMetadata(
        catalog_sha256=requests.catalog_sha256,
        request_manifest_sha256=source_index.request_manifest_sha256,
        accession_list_sha256=requests.accession_list_sha256,
        hgnc_ids=hgnc_ids,
        vocabulary=vocabulary,
        document_frequencies=document_frequency_values,
        inverse_document_frequencies=inverse_document_frequencies,
        maximum_document_count=maximum_document_count,
        maximum_dimensions=config.maximum_dimensions,
        maximum_active_per_gene=config.maximum_active_per_gene,
        covered_gene_count=int(mask.sum()),
        coverage=float(mask.mean()),
        duplicate_row_count=duplicate_rows,
        duplicate_row_rate=duplicate_rate,
        missing_accessions=source_index.missing_accessions,
        matrix_sha256=hashlib.sha256(matrix.tobytes(order="C")).hexdigest(),
        mask_sha256=hashlib.sha256(mask.tobytes(order="C")).hexdigest(),
    )
    return ProteinDomainBuild(
        matrix=matrix,
        mask=mask,
        hgnc_ids=hgnc_ids,
        metadata=metadata,
    )


def compare_protein_domain_baseline(
    first: ProteinDomainBuild,
    repeated: ProteinDomainBuild,
    reference: ProteinDomainBaselineReference,
) -> ProteinDomainComparisonReport:
    """Require a repeated modern build, then classify it against one reference."""
    _validate_protein_domain_build(first)
    _validate_protein_domain_build(repeated)
    if (
        first.metadata != repeated.metadata
        or first.hgnc_ids != repeated.hgnc_ids
        or not np.array_equal(first.matrix, repeated.matrix)
        or not np.array_equal(first.mask, repeated.mask)
    ):
        raise ValueError("repeated modern protein-domain builds differ")

    differences = _protein_domain_differences(
        reference,
        row_count=first.matrix.shape[0],
        dimension_count=first.matrix.shape[1],
        covered_gene_count=first.metadata.covered_gene_count,
        matrix_sha256=first.metadata.matrix_sha256,
        mask_sha256=first.metadata.mask_sha256,
        row_identity=first.metadata.row_identity,
        selection_policy=first.metadata.selection_policy,
    )
    return ProteinDomainComparisonReport(
        classification=(
            "repeated_modern_baseline" if differences else "exact_reference"
        ),
        reference=reference,
        modern_metadata_sha256=hashlib.sha256(
            canonical_model_json_bytes(first.metadata)
        ).hexdigest(),
        modern_row_count=first.matrix.shape[0],
        modern_dimension_count=first.matrix.shape[1],
        modern_covered_gene_count=first.metadata.covered_gene_count,
        modern_matrix_sha256=first.metadata.matrix_sha256,
        modern_mask_sha256=first.metadata.mask_sha256,
        modern_row_identity=first.metadata.row_identity,
        modern_selection_policy=first.metadata.selection_policy,
        differences=differences,
    )


def _protein_domain_differences(
    reference: ProteinDomainBaselineReference,
    *,
    row_count: int,
    dimension_count: int,
    covered_gene_count: int,
    matrix_sha256: str,
    mask_sha256: str,
    row_identity: str,
    selection_policy: str,
) -> tuple[str, ...]:
    """Return the sorted reference fields changed by one modern build."""
    comparisons = {
        "covered_gene_count": (reference.covered_gene_count, covered_gene_count),
        "dimension_count": (reference.dimension_count, dimension_count),
        "mask_sha256": (reference.mask_sha256, mask_sha256),
        "matrix_sha256": (reference.matrix_sha256, matrix_sha256),
        "row_count": (reference.row_count, row_count),
        "row_identity": (reference.row_identity, row_identity),
        "selection_policy": (reference.selection_policy, selection_policy),
    }
    return tuple(
        sorted(
            name
            for name, (expected, observed) in comparisons.items()
            if expected != observed
        )
    )


def _validate_protein_domain_build(build: ProteinDomainBuild) -> None:
    """Verify that one in-memory build agrees with its retained metadata."""
    if build.matrix.dtype != np.float32 or build.matrix.ndim != 2:
        raise ValueError(
            "protein-domain matrix must be a two-dimensional float32 array"
        )
    if build.mask.dtype != np.bool_ or build.mask.shape != (build.matrix.shape[0],):
        raise ValueError("protein-domain mask does not match the matrix row axis")
    if build.hgnc_ids != build.metadata.hgnc_ids:
        raise ValueError("protein-domain build and metadata row axes differ")
    if len(build.hgnc_ids) != build.matrix.shape[0]:
        raise ValueError("protein-domain row identifiers do not match the matrix")
    if len(build.metadata.vocabulary) != build.matrix.shape[1]:
        raise ValueError("protein-domain vocabulary does not match the matrix")
    matrix_sha256 = hashlib.sha256(build.matrix.tobytes(order="C")).hexdigest()
    if matrix_sha256 != build.metadata.matrix_sha256:
        raise ValueError("protein-domain matrix differs from its metadata digest")
    mask_sha256 = hashlib.sha256(build.mask.tobytes(order="C")).hexdigest()
    if mask_sha256 != build.metadata.mask_sha256:
        raise ValueError("protein-domain mask differs from its metadata digest")
