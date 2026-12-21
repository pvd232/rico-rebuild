"""Observe STRING identifier conflicts, confidence thresholds and gene-edge collapse."""

import gzip
import json
from pathlib import Path

import numpy as np

from rico.domain.control_state import PerturbationSplitOrder
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors.string import string_matrix
from tests.stage_inputs import LocalInput


def test_string_mapping_and_gene_edge_confidence(tmp_path: Path) -> None:
    """Exclude ambiguous proteins and weak edges; retain maximum duplicate confidence."""
    catalog = GeneCatalog(
        genes=tuple(
            GeneIdentity(
                hgnc_id=f"HGNC:{i}",
                symbol=f"G{i}",
                biotype="protein",
                aliases=(f"OLD{i}",),
            )
            for i in range(1, 4)
        )
    )
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(catalog.model_dump_json())
    with gzip.open(tmp_path / "9606.protein.aliases.v12.0.txt.gz", "wt") as saved:
        saved.write(
            "protein\talias\tsource\n"
            "p1\tHGNC:1\tEnsembl_HGNC_hgnc_id\n"
            "p1b\tG1\tEnsembl_HGNC_symbol\n"
            "p2\tHGNC:2\tEnsembl_HGNC_hgnc_id\n"
            "p3\tHGNC:3\tEnsembl_HGNC_hgnc_id\n"
            "bad\tHGNC:1\tEnsembl_HGNC_hgnc_id\n"
            "bad\tHGNC:3\tEnsembl_HGNC_hgnc_id\n"
        )
    with gzip.open(tmp_path / "9606.protein.links.v12.0.txt.gz", "wt") as saved:
        saved.write(
            "protein1 protein2 combined_score\n"
            "p1 p2 800\np2 p1b 900\np2 p3 699\nbad p3 999\np1 p1b 999\n"
        )
    output = tmp_path / "graph"
    path = string_matrix(
        LocalInput(tmp_path / "9606.protein.aliases.v12.0.txt.gz"),
        LocalInput(tmp_path / "9606.protein.links.v12.0.txt.gz"),
        catalog_path,
        PerturbationSplitOrder(fit=("G1",), tune=("OLD2",), hold=("G3",)),
        output / "string.npz",
        tmp_path / "metadata" / "string.json",
    )
    with np.load(path) as saved:
        np.testing.assert_allclose(saved["E"], [[0, 0.9, 0], [0.9, 0, 0], [0, 0, 0]])
    receipt = json.loads((tmp_path / "metadata" / "string.json").read_text())
    assert receipt["ambiguous_proteins_excluded"] == 1
    assert receipt["gene_edges"] == 1
    assert receipt["coverage"]["hold"]["mapped"] == 1
    assert receipt["coverage"]["hold"]["without_retained_edge"] == ["G3"]
