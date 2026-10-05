"""Observe source-schema joins used to build the retained regulatory priors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.build_regulatory_activity_graph import _read_curated_relations, sha
from tools.expand_activity_connectivity import _compile_signed_signaling


def test_curated_source_keeps_provider_evidence(tmp_path: Path) -> None:
    """Resolve provider records while retaining signs and unresolved identities."""
    folder = tmp_path / "raw" / "grn"
    folder.mkdir(parents=True)
    records = {
        "signed": [
            {
                "source_gene": "A",
                "target_gene": "B",
                "sign": -1,
                "providers": ["collectri"],
            },
            {"source_gene": "unknown", "target_gene": "B", "sign": 1},
        ],
        "unsigned": [
            {"source_gene": "A", "target_gene": "B", "providers": ["dorothea"]},
        ],
    }
    for label, rows in records.items():
        (folder / f"{label}_edges.json").write_text(json.dumps({"edges": rows}))
    identities = {"A": "HGNC:1", "B": "HGNC:2"}
    authenticated: list[Path] = []

    def authenticate(path: Path, expected: str | None = None) -> None:
        authenticated.append(path)

    evidence, unresolved, signs, sources, targets = _read_curated_relations(
        authenticate, tmp_path, identities.get
    )
    pair = ("HGNC:1", "HGNC:2")
    assert evidence[pair] == {"collectri", "dorothea"}
    assert signs[pair] == {-1}
    assert unresolved == 1 and sources == {"unknown": 1} and not targets
    assert len(authenticated) == 2


def test_signaling_requires_references_and_unambiguous_direction(
    tmp_path: Path,
) -> None:
    """Accept a witnessed signed route and reject a row with no reference."""
    fields = [
        "source",
        "target",
        "source_genesymbol",
        "target_genesymbol",
        "is_directed",
        "consensus_direction",
        "is_stimulation",
        "is_inhibition",
        "references",
        "sources",
    ]
    path = tmp_path / "omnipath_core.tsv"
    row = ["P1", "P2", "A", "B", "1", "1", "1", "0", "1234", "provider"]
    missing_reference = row.copy()
    missing_reference[-2] = ""
    path.write_text(
        "\t".join(fields)
        + "\n"
        + "\t".join(row)
        + "\n"
        + "\t".join(missing_reference)
        + "\n"
    )
    (tmp_path / "source_receipt.json").write_text(json.dumps({"sha256": sha(path)}))
    identities = {"A": "HGNC:1", "B": "HGNC:2"}
    _, rejected, _, signal, _ = _compile_signed_signaling(
        argparse.Namespace(out=tmp_path),
        {"HGNC:1": "A", "HGNC:2": "B"},
        {},
        identities.get,
        {},
    )
    assert signal == [("HGNC:1", "HGNC:2", 1)]
    assert rejected["no_reference"] == 1
