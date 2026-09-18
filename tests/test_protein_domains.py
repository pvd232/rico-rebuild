"""Verify deterministic protein-domain construction from UniProt sources."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pytest
from pydantic import HttpUrl, TypeAdapter, ValidationError
from viper.artifacts import StageArtifactRef
from viper.authoring import BuildSpecDraft, run_artifact
from viper.references import LocalFileRef, ResolvedRunRef

from rico.cell_types.k562.identifiers import (
    UNIPROT_FIELDS,
    ExcludedProteinGene,
    ProteinGeneAccessions,
    UniProtFeatureRequestManifest,
    UniProtRequestChunk,
)
from rico.cell_types.k562.identifiers import (
    canonical_json_bytes as identity_json_bytes,
)
from rico.config import ProteinDomainConfig
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.plans.priors.protein_domains import declare_protein_domain_experiment
from rico.priors.protein_domains import (
    ProteinDomainBaselineReference,
    build_protein_domains,
    compare_protein_domain_baseline,
    load_protein_domain_inputs,
)
from rico.priors.uniprot import (
    UniProtFeatureRow,
    UniProtFeatureSourceIndex,
    UniProtResponseChunkIndex,
    read_uniprot_feature_rows,
)
from rico.priors.uniprot import (
    canonical_json_bytes as source_json_bytes,
)

HTTP_URL = TypeAdapter(HttpUrl)


def _inputs():
    genes = tuple(
        GeneIdentity(
            hgnc_id=f"HGNC:{index}",
            symbol=f"G{index}",
            ensembl_gene_id=f"ENSG{index:011d}",
            entrez_gene_id=str(index),
            biotype=(
                "gene with protein product" if index <= 2 else "RNA, long non-coding"
            ),
        )
        for index in range(1, 2058)
    )
    catalog = GeneCatalog(genes=genes)
    accessions = ("A1", "A2", "A3")
    query = "accession:(A1 OR A2 OR A3)"
    url = HTTP_URL.validate_python(
        "https://rest.uniprot.org/uniprotkb/search?"
        + urlencode(
            {
                "query": query,
                "format": "tsv",
                "fields": ",".join(UNIPROT_FIELDS),
                "size": "3",
            }
        )
    )
    request_bytes = ("\n".join(accessions) + "\n").encode()
    requests = UniProtFeatureRequestManifest(
        catalog_sha256="a" * 64,
        protein_gene_count=2,
        gene_accessions=(
            ProteinGeneAccessions(hgnc_id="HGNC:1", accessions=("A1", "A3")),
            ProteinGeneAccessions(hgnc_id="HGNC:2", accessions=("A2",)),
        ),
        excluded_genes=tuple(
            sorted(
                (
                    ExcludedProteinGene(
                        hgnc_id=f"HGNC:{index}",
                        symbol=f"G{index}",
                        biotype="RNA, long non-coding",
                    )
                    for index in range(3, 2058)
                ),
                key=lambda gene: gene.hgnc_id,
            )
        ),
        accessions=accessions,
        accession_list_sha256=hashlib.sha256(request_bytes).hexdigest(),
        chunks=(
            UniProtRequestChunk(
                chunk_index=0,
                request_id="chunk_000",
                accessions=accessions,
                query=query,
                url=url,
                fields=UNIPROT_FIELDS,
                size=3,
            ),
        ),
    )
    source_index = UniProtFeatureSourceIndex(
        request_manifest_sha256="b" * 64,
        catalog_sha256=requests.catalog_sha256,
        accession_list_sha256=requests.accession_list_sha256,
        requested_accession_count=3,
        returned_accession_count=3,
        missing_accessions=(),
        chunks=(
            UniProtResponseChunkIndex(
                request_id="chunk_000",
                sha256="c" * 64,
                bytes=1,
                requested_accessions=accessions,
                returned_accessions=accessions,
                missing_accessions=(),
            ),
        ),
    )
    rows = (
        UniProtFeatureRow(
            accession="A1",
            molecular_functions=(),
            biological_processes=(),
            cellular_components=(),
            keywords=(),
            pfam_ids=("PF00001", "PF00002"),
            interpro_ids=(),
        ),
        UniProtFeatureRow(
            accession="A2",
            molecular_functions=(),
            biological_processes=(),
            cellular_components=(),
            keywords=(),
            pfam_ids=("PF00002", "PF00003"),
            interpro_ids=(),
        ),
        UniProtFeatureRow(
            accession="A3",
            molecular_functions=(),
            biological_processes=(),
            cellular_components=(),
            keywords=(),
            pfam_ids=(),
            interpro_ids=("IPR000001",),
        ),
    )
    return catalog, requests, source_index, rows


def _artifact(tmp_path: Path, name: str):
    return run_artifact(
        ResolvedRunRef(
            sha256="d" * 64,
            bytes=1,
            stored_at=LocalFileRef(
                workspace=tmp_path.resolve(),
                store_id="e" * 32,
                commit="f" * 64,
                path=f"experiments/{name}/runs/canonical/run/resolved.yaml",
            ),
        ),
        StageArtifactRef(stage_id=f"build_{name}", artifact_name=name),
        path=f"inputs/{name}",
        data_role="training",
    )


def test_reader_normalizes_all_requested_uniprot_fields(tmp_path: Path) -> None:
    """Parse the shared response once for domain and later gene-family consumers."""
    source = tmp_path / "chunk.tsv"
    source.write_text(
        "Entry\tGene Ontology (molecular function)\t"
        "Gene Ontology (biological process)\t"
        "Gene Ontology (cellular component)\tKeywords\tPfam\tInterPro\n"
        "A1\tDNA binding [GO:1]; RNA binding [GO:2]\tSignal [GO:3]\t"
        "Nucleus [GO:4]\tActivator; Disease\tPF00002;PF00001;\tIPR000001;\n",
        encoding="utf-8",
    )

    rows = read_uniprot_feature_rows(source)

    assert rows[0].molecular_functions == (
        "DNA binding [GO:1]",
        "RNA binding [GO:2]",
    )
    assert rows[0].pfam_ids == ("PF00001", "PF00002")
    assert rows[0].interpro_ids == ("IPR000001",)


def test_reader_rejects_malformed_domain_identifiers(tmp_path: Path) -> None:
    """Stop prefix-shaped junk before it can enter a domain vocabulary."""
    source = tmp_path / "chunk.tsv"
    source.write_text(
        "Entry\tGene Ontology (molecular function)\t"
        "Gene Ontology (biological process)\t"
        "Gene Ontology (cellular component)\tKeywords\tPfam\tInterPro\n"
        "A1\t\t\t\t\tPFjunk\tIPRjunk\n",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="five digits"):
        read_uniprot_feature_rows(source)


def test_builder_unions_accessions_and_preserves_catalog_rows() -> None:
    """Union every accession for a gene without dropping uncovered catalog rows."""
    catalog, requests, source_index, rows = _inputs()

    result = build_protein_domains(
        catalog,
        requests,
        source_index,
        rows,
        ProteinDomainConfig(
            maximum_document_fraction=1.0,
            maximum_dimensions=4,
            maximum_active_per_gene=4,
            maximum_duplicate_rate=1.0,
        ),
    )

    assert result.matrix.dtype == np.float32
    assert result.matrix.shape == (2057, 4)
    assert result.metadata.vocabulary == (
        "IPR:IPR000001",
        "PFAM:PF00001",
        "PFAM:PF00003",
        "PFAM:PF00002",
    )
    assert result.matrix[0].tolist() == [1.0, 1.0, 0.0, 1.0]
    assert result.matrix[1].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert result.mask[:3].tolist() == [True, True, False]
    assert result.hgnc_ids[:3] == ("HGNC:1", "HGNC:2", "HGNC:3")


def test_builder_uses_lexical_ties_at_the_dimension_boundary() -> None:
    """Make equal-frequency top-width selection independent of NumPy sort behavior."""
    catalog, requests, source_index, rows = _inputs()

    result = build_protein_domains(
        catalog,
        requests,
        source_index,
        rows,
        ProteinDomainConfig(
            maximum_document_fraction=1.0,
            maximum_dimensions=2,
            maximum_active_per_gene=2,
            maximum_duplicate_rate=1.0,
        ),
    )

    assert result.metadata.vocabulary == ("IPR:IPR000001", "PFAM:PF00001")


def test_comparison_pins_a_repeated_modern_baseline_for_legacy_mismatch() -> None:
    """Accept repeatable modern bytes without mislabeling them as legacy parity."""
    catalog, requests, source_index, rows = _inputs()
    config = ProteinDomainConfig(
        maximum_document_fraction=1.0,
        maximum_dimensions=4,
        maximum_active_per_gene=4,
        maximum_duplicate_rate=1.0,
    )

    first = build_protein_domains(catalog, requests, source_index, rows, config)
    repeated = build_protein_domains(catalog, requests, source_index, rows, config)
    report = compare_protein_domain_baseline(
        first,
        repeated,
        ProteinDomainBaselineReference(
            name="legacy_v542c",
            row_count=2057,
            dimension_count=512,
            covered_gene_count=408,
            matrix_sha256=(
                "ab3e9aff4d33122d62dc0af86ffe1d6b85316bec1489d536017d962512970e19"
            ),
            mask_sha256=(
                "35e8a8c85293d2f9c9fb3c6f0ba2f00218c14b4e51c33ba40e471e0eccb8584a"
            ),
            row_identity="symbol",
            selection_policy="legacy_numpy_argsort",
        ),
    )

    assert report.classification == "repeated_modern_baseline"
    assert report.modern_matrix_sha256 == first.metadata.matrix_sha256
    assert report.modern_covered_gene_count == first.metadata.covered_gene_count
    assert report.differences == (
        "covered_gene_count",
        "dimension_count",
        "mask_sha256",
        "matrix_sha256",
        "row_identity",
        "selection_policy",
    )


def test_comparison_rejects_nonrepeatable_modern_builds() -> None:
    """Refuse baseline promotion when a repeated build changes one output byte."""
    catalog, requests, source_index, rows = _inputs()
    config = ProteinDomainConfig(
        maximum_document_fraction=1.0,
        maximum_dimensions=4,
        maximum_active_per_gene=4,
        maximum_duplicate_rate=1.0,
    )
    first = build_protein_domains(catalog, requests, source_index, rows, config)
    repeated = build_protein_domains(catalog, requests, source_index, rows, config)
    repeated.matrix[0, 0] = 0.0
    reference = ProteinDomainBaselineReference(
        name="legacy_v542c",
        row_count=2057,
        dimension_count=512,
        covered_gene_count=408,
        matrix_sha256="a" * 64,
        mask_sha256="b" * 64,
        row_identity="symbol",
        selection_policy="legacy_numpy_argsort",
    )

    with pytest.raises(ValueError, match="matrix differs from its metadata digest"):
        compare_protein_domain_baseline(first, repeated, reference)


def test_loader_rejects_changed_features_with_the_same_accessions(
    tmp_path: Path,
) -> None:
    """Bind derived features to the verified bytes, not only their row labels."""
    catalog, requests, _, _ = _inputs()
    catalog_path = tmp_path / "catalog.json"
    catalog_bytes = (
        json.dumps(catalog.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    ).encode()
    catalog_path.write_bytes(catalog_bytes)
    requests = requests.model_copy(
        update={"catalog_sha256": hashlib.sha256(catalog_bytes).hexdigest()}
    )
    request_path = tmp_path / "requests.json"
    request_bytes = identity_json_bytes(requests)
    request_path.write_bytes(request_bytes)
    response_path = tmp_path / "chunk_000.tsv"
    response_path.write_text(
        "Entry\tGene Ontology (molecular function)\t"
        "Gene Ontology (biological process)\t"
        "Gene Ontology (cellular component)\tKeywords\tPfam\tInterPro\n"
        "A1\t\t\t\t\tPF00001\t\n"
        "A2\t\t\t\t\tPF00002\t\n"
        "A3\t\t\t\t\t\tIPR000001\n",
        encoding="utf-8",
    )
    response_bytes = response_path.read_bytes()
    source_index = UniProtFeatureSourceIndex(
        request_manifest_sha256=hashlib.sha256(request_bytes).hexdigest(),
        catalog_sha256=requests.catalog_sha256,
        accession_list_sha256=requests.accession_list_sha256,
        requested_accession_count=3,
        returned_accession_count=3,
        missing_accessions=(),
        chunks=(
            UniProtResponseChunkIndex(
                request_id="chunk_000",
                sha256=hashlib.sha256(response_bytes).hexdigest(),
                bytes=len(response_bytes),
                requested_accessions=("A1", "A2", "A3"),
                returned_accessions=("A1", "A2", "A3"),
                missing_accessions=(),
            ),
        ),
    )
    index_path = tmp_path / "index.json"
    index_path.write_bytes(source_json_bytes(source_index))
    response_path.write_text(
        response_path.read_text(encoding="utf-8").replace("PF00001", "PF99999"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="SHA-256 changed"):
        load_protein_domain_inputs(
            catalog_path,
            request_path,
            index_path,
            {"chunk_000": response_path},
        )


def test_plan_binds_every_response_chunk(tmp_path: Path) -> None:
    """Keep all UniProt bodies visible in the protein-domain stage inputs."""
    experiment = declare_protein_domain_experiment(
        gene_catalog=_artifact(tmp_path, "gene_catalog"),
        request_manifest=_artifact(tmp_path, "request_manifest"),
        source_index=_artifact(tmp_path, "source_index"),
        response_chunks={
            "chunk_000": _artifact(tmp_path, "chunk_000"),
            "chunk_001": _artifact(tmp_path, "chunk_001"),
        },
    )

    stage = experiment.variants["canonical"].stages["build_protein_domains"]
    assert isinstance(stage.spec, BuildSpecDraft)
    assert set(stage.spec.inputs) == {
        "gene_catalog",
        "request_manifest",
        "source_index",
        "response_chunk_000",
        "response_chunk_001",
    }
