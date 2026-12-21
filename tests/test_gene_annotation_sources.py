"""Check complete source memberships and retention of common keywords."""

from __future__ import annotations

import json

import numpy as np
import pytest

from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors.gene_annotations import GeneAnnotations
from rico.priors.uniprot import UniProtFeatureRow


def _catalog() -> GeneCatalog:
    return GeneCatalog(
        genes=tuple(
            GeneIdentity(
                hgnc_id=f"HGNC:{index}", symbol=f"G{index}", biotype="protein-coding"
            )
            for index in range(1, 11)
        )
    )


def _hgnc() -> bytes:
    return json.dumps(
        {
            "response": {
                "docs": [
                    {
                        "hgnc_id": f"HGNC:{index}",
                        "gene_group_id": [index],
                        "gene_group": [f"Group {index}"],
                    }
                    for index in range(1, 11)
                ]
            }
        }
    ).encode()


def _row(accession: str, keywords: tuple[str, ...]) -> UniProtFeatureRow:
    return UniProtFeatureRow(
        accession=accession,
        molecular_functions=("Activity [GO:0000002]", "Binding [GO:0000001]"),
        biological_processes=("Process [GO:0000003]",),
        cellular_components=("Site [GO:0000004]",),
        keywords=tuple(sorted(keywords)),
        pfam_ids=(),
        interpro_ids=(),
    )


def test_source_annotations_preserve_groups_go_and_isoform_memberships() -> None:
    rows = tuple(_row(f"P{index:05d}", ("Common", "Boundary")) for index in range(1, 4))
    rows += (_row("P00004", ("Common",)), _row("P00011", ("Rare",)))
    accessions: dict[str, tuple[str, ...]] = {
        f"HGNC:{index}": (f"P{index:05d}",) for index in range(1, 5)
    }
    accessions["HGNC:1"] = ("P00001", "P00011")
    result = GeneAnnotations.from_sources(
        _catalog(), _hgnc(), accessions, rows, {"hgnc": "a" * 64}
    )
    assert "KW:Common" in result.columns
    assert result.matrix[:, result.columns.index("KW:Common")].sum() == 4
    assert "KW:Boundary" in result.columns
    assert "KW:Rare" in result.columns
    first = {
        term
        for term, present in zip(result.columns, result.matrix[0], strict=True)
        if present
    }
    assert first == {
        "HGNC_GROUP:1",
        "GO:0000001",
        "GO:0000002",
        "GO:0000003",
        "GO:0000004",
        "KW:Boundary",
        "KW:Common",
        "KW:Rare",
    }
    last = {
        term
        for term, present in zip(result.columns, result.matrix[-1], strict=True)
        if present
    }
    assert last == {"HGNC_GROUP:10"}
    np.testing.assert_array_equal(
        result.rows_for(["HGNC:10", "HGNC:1"]), result.matrix[[-1, 0]]
    )
    assert result.matrix.dtype == np.bool_
    assert result.source_hashes == {"hgnc": "a" * 64}


def test_source_annotations_reject_duplicate_source_identities() -> None:
    payload = json.loads(_hgnc())
    payload["response"]["docs"].append(payload["response"]["docs"][0])
    with pytest.raises(ValueError, match="HGNC source repeats"):
        GeneAnnotations.from_sources(
            _catalog(), json.dumps(payload).encode(), {}, (), {}
        )
    row = _row("P00001", ())
    with pytest.raises(ValueError, match="UniProt source repeats"):
        GeneAnnotations.from_sources(_catalog(), _hgnc(), {}, (row, row), {})


def test_perturbation_order_does_not_change_gene_membership() -> None:
    """HGNC IDs recover the same annotations after the catalog rows move."""
    catalog = _catalog()
    permuted = GeneCatalog(genes=catalog.genes[3:] + catalog.genes[:3])
    accessions = {"HGNC:1": ("P00001",)}
    rows = (_row("P00001", ("Kinase",)),)
    first = GeneAnnotations.from_sources(catalog, _hgnc(), accessions, rows, {})
    second = GeneAnnotations.from_sources(permuted, _hgnc(), accessions, rows, {})
    assert first.columns == second.columns
    assert not np.array_equal(first.matrix, second.matrix)
    ids = [gene.hgnc_id for gene in catalog.genes]
    np.testing.assert_array_equal(first.matrix, second.rows_for(ids))


def test_annotation_axes_follow_actual_terms() -> None:
    import pytest

    from rico.priors.gene_annotations import validate_memberships

    terms = ("GO:0000001", "KW:Nucleus")
    matrix = np.array([[0, 1]])
    assert validate_memberships(1, terms, matrix) == {
        "HGNC_GROUP:": 0,
        "GO:": 1,
        "KW:": 1,
    }
    for invalid in ((), terms[::-1], terms[:1] * 2, terms[:1]):
        with pytest.raises(ValueError):
            validate_memberships(1, invalid, matrix)
    with pytest.raises(ValueError, match="binary"):
        validate_memberships(1, terms, matrix * 2)
