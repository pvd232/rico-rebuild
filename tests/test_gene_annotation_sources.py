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
    assert result.matrix.dtype == np.float32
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
