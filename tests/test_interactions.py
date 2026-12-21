"""Verify the interaction-family source, axis, and repeatability guarantees."""

from __future__ import annotations

import gzip
import hashlib
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest

from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors.interactions import (
    CompressionConfig,
    CorumConfig,
    PpiUnionConfig,
    SourceIdentity,
    build_corum,
    build_ppi_union,
    compress_ppi_spectral,
    verified_source,
)
from tests.stage_inputs import LocalInput


def _catalog() -> GeneCatalog:
    return GeneCatalog(
        genes=(
            GeneIdentity(
                hgnc_id="HGNC:1",
                symbol="A",
                ensembl_gene_id="ENSG00000000001",
                biotype="gene with protein product",
            ),
            GeneIdentity(
                hgnc_id="HGNC:2",
                symbol="B",
                ensembl_gene_id="ENSG00000000002",
                biotype="gene with protein product",
            ),
            GeneIdentity(
                hgnc_id="HGNC:3",
                symbol="C",
                ensembl_gene_id="ENSG00000000003",
                biotype="gene with protein product",
            ),
        )
    )


def _identity(name: str, path: Path) -> SourceIdentity:
    return SourceIdentity(
        input_name=name,
        source_id=name,
        bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def _accessions() -> dict[str, tuple[str, ...]]:
    return {"HGNC:1": ("P00001",), "HGNC:2": ("P00002",), "HGNC:3": ("P00003",)}


def _sources(tmp_path: Path) -> tuple[dict[str, Path], PpiUnionConfig]:
    paths: dict[str, Path] = {}
    biogrid = tmp_path / "biogrid.zip"
    data = "Experimental System Type\tOfficial Symbol Interactor A\tOfficial Symbol Interactor B\nphysical\tA\tB\n"
    with zipfile.ZipFile(biogrid, "w") as archive:
        archive.writestr("BIOGRID-Homo_sapiens.txt", data)
    paths["biogrid"] = biogrid
    text_sources = {
        "intact": "uniprot:A\tuniprot:B\tA\tB\tA\tB\t-\t-\t-\ttaxid:9606\ttaxid:9606\n",
        "huri": "ENSG00000000001\tENSG00000000003\n",
        "apid": (
            "#ID Interactor A\tID Interactor B\tAlt IDs Interactor A\t"
            "Alt IDs Interactor B\tAliases Interactor A\tAliases Interactor B\t"
            "Interaction Detection Method\tPublication 1st Author\t"
            "Publication Identifiers\tTaxid Interactor A\tTaxid Interactor B\t"
            "Interaction Types\tSource Database\tInteraction Identifiers\tConfidence\n"
            "uniprotkb:P00001\tuniprotkb:P00002\t-\t-\t"
            "uniprotkb:A(gene_name)\tuniprotkb:B(gene_name)\t"
            'psi-mi:"MI:0401"(biochemical)\tAuthor et al.(2026)\tpubmed:1\t'
            "taxid:9606(Homo sapiens)\ttaxid:9606(Homo sapiens)\t-\t"
            'psi-mi:"MI:0468"(hprd)\thprd:1\t-\n'
        ),
        "complex_portal": "header\nCPX\tA|B|C\t\t9606\t\n",
    }
    for name, content in text_sources.items():
        path = tmp_path / f"{name}.tsv"
        path.write_text(content)
        paths[name] = path
    interaction = tmp_path / "comppi_interactions.tsv.gz"
    with gzip.open(interaction, "wt") as stream:
        stream.write("h\th\th\th\th\th\th\th\th\nA\tx\tA\t9606\tB\tx\tB\t9606\t0.75\n")
    paths["comppi_interactions"] = interaction
    localization = tmp_path / "comppi_localizations.tsv.gz"
    with gzip.open(localization, "wt") as stream:
        stream.write(
            "h\th\th\th\th\th\th\th\th\nA\tx\tA\tnucleus:0.9\tx\tx\tx\tx\t9606\n"
        )
    paths["comppi_localizations"] = localization
    identities = tuple(_identity(name, path) for name, path in sorted(paths.items()))
    return paths, PpiUnionConfig(sources=identities)


def test_union_leaves_input_open_for_verification(tmp_path: Path) -> None:
    """VIPER checks the stream after the parser returns."""

    class CheckedInput:
        def __init__(self, path: Path) -> None:
            self.path = path

        def read_bytes(self) -> bytes:
            return self.path.read_bytes()

        @contextmanager
        def open(self) -> Iterator[BinaryIO]:
            with self.path.open("rb") as stream:
                yield stream
                stream.seek(0)
                assert stream.read() == self.read_bytes()

    paths, config = _sources(tmp_path)
    inputs = {name: CheckedInput(path) for name, path in paths.items()}
    build_ppi_union(_catalog(), _accessions(), inputs, config)


def test_rebuilds_interactions_from_complete_sources_repeatably(tmp_path: Path) -> None:
    paths, config = _sources(tmp_path)
    first = build_ppi_union(_catalog(), _accessions(), paths, config)
    second = build_ppi_union(
        _catalog(),
        _accessions(),
        {name: LocalInput(path) for name, path in paths.items()},
        config,
    )

    assert np.array_equal(first.matrix, second.matrix)
    assert first.metadata["matrix_sha256"] == second.metadata["matrix_sha256"]
    assert {edge.source_index for edge in first.edges} == set(range(6))
    assert first.matrix.shape == (3, 36)
    assert tuple(first.hgnc_ids) == ("HGNC:1", "HGNC:2", "HGNC:3")


def test_rejects_historical_intact_prefix(tmp_path: Path) -> None:
    source = tmp_path / "intact.tsv"
    with source.open("wb") as stream:
        stream.truncate(1_170_222_081)
    identity = SourceIdentity(
        input_name="intact",
        source_id="intact",
        bytes=source.stat().st_size,
        sha256="0" * 64,
    )

    with (
        pytest.raises(ValueError, match="truncated historical prefix"),
        verified_source(source, identity),
    ):
        pass


def test_ppi_spectral_preserves_axis_and_is_repeatable(tmp_path: Path) -> None:
    paths, config = _sources(tmp_path)
    union = build_ppi_union(_catalog(), _accessions(), paths, config)
    compression = CompressionConfig(output_dim=2)

    first = compress_ppi_spectral(union, compression)
    second = compress_ppi_spectral(union, compression)

    assert np.array_equal(first.matrix, second.matrix)
    assert first.hgnc_ids == union.hgnc_ids
    assert first.metadata["input_matrix_sha256"] == union.metadata["matrix_sha256"]


def test_corum_binds_source_and_union_axis(tmp_path: Path) -> None:
    source = tmp_path / "corum.xml.gz"
    payload = """<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
      xmlns:bp="http://www.biopax.org/release/biopax-level3.owl#">
      <bp:Protein rdf:ID="P1_entity"><bp:name>AAAAA1</bp:name></bp:Protein>
      <bp:Protein rdf:ID="P2_entity"><bp:name>BBBBB2</bp:name></bp:Protein>
      <bp:Complex rdf:ID="C1">
        <bp:component rdf:resource="#P1_entity"/>
        <bp:component rdf:resource="#P2_entity"/>
      </bp:Complex>
    </rdf:RDF>"""
    with gzip.open(source, "wb") as stream:
        stream.write(payload.encode())
    identity = _identity("corum", source)
    catalog = _catalog()
    paths, union_config = _sources(tmp_path)
    union = build_ppi_union(catalog, _accessions(), paths, union_config)

    result = build_corum(
        catalog,
        {"HGNC:1": ("AAAAA1",), "HGNC:2": ("BBBBB2",)},
        LocalInput(source),
        union.metadata,
        CorumConfig(source=identity, output_dim=2, minimum_members=1),
    )

    assert result.matrix.shape == (3, 2)
    assert result.metadata["ppi_union_matrix_sha256"] == union.metadata["matrix_sha256"]
    config = result.metadata["config"]
    assert isinstance(config, dict)
    source_metadata = config["source"]
    assert isinstance(source_metadata, dict)
    assert source_metadata["sha256"] == identity.sha256


def test_apid_resolves_accession_only_endpoints_without_losing_row_zero(
    tmp_path: Path,
) -> None:
    paths, config = _sources(tmp_path)
    apid = paths["apid"]
    apid.write_text(
        "#ID Interactor A\tID Interactor B\n"
        "uniprotkb:P00001\tuniprotkb:P00003\t-\t-\t-\t-\t-\t-\t-\t"
        "taxid:9606\ttaxid:9606\n"
        "uniprotkb:P00003\tuniprotkb:P00002\t-\t-\tA\tB\t-\t-\t-\t"
        "taxid:9606\ttaxid:9606\n"
        "uniprotkb:P00001\tuniprotkb:P00003\t-\t-\t-\t-\t-\t-\t-\t"
        "taxid:10090\ttaxid:10090\n"
    )
    config = config.model_copy(
        update={
            "sources": tuple(
                _identity(name, path) for name, path in sorted(paths.items())
            )
        }
    )
    union = build_ppi_union(_catalog(), _accessions(), paths, config)
    apid_edges = [edge for edge in union.edges if edge.source_index == 3]
    assert [(edge.row_a, edge.row_b) for edge in apid_edges] == [(0, 2), (0, 1)]
    assert union.matrix[0, 9 + 2] == 1.0
