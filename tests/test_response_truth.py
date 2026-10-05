"""Verify original-cell HOLD targets against the declared QC control mean."""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from rico.data.response_truth import build_hold_truth
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.response_populations import normalize_original_counts


def test_hold_truth_uses_all_treated_cells_and_exact_control_ids(
    tmp_path: Path,
) -> None:
    """Keep omitted treated cells while excluding controls outside the fitted state."""
    raw = tmp_path / "raw.h5ad"
    slim = tmp_path / "slim.h5ad"
    counts = np.array([[1, 2, 7], [3, 1, 1], [1, 8, 1], [5, 5, 1]], np.float32)
    genes = pd.DataFrame(index=pd.Index(["G1", "G2", "G3"]))
    atlas = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {"gene": ["ctrl", "H", "H", "ctrl"]},
            index=pd.Index(["C1", "H1", "H2", "C2"]),
        ),
        var=genes,
    )
    atlas.write_h5ad(raw)
    normalized = normalize_original_counts(counts)
    atlas.X = normalized
    atlas.write_h5ad(slim)
    state = tmp_path / "state.npz"
    np.savez(
        state,
        cell_ids=np.array(["C1", "H1"]),
        split_labels=np.array(["control", "hold"]),
    )
    populations = tmp_path / "populations.npz"
    np.savez(populations, response_gene_ids=np.array(["G2", "G1"]))
    result = build_hold_truth(
        raw_atlas=raw,
        slim_atlas=slim,
        control_state=state,
        populations=populations,
        partitions=PerturbationSplitOrder(fit=("F",), tune=("T",), hold=("H",)),
    )
    expected = (
        normalized[1:3, [1, 0]].astype(np.float64).mean(0) - normalized[0, [1, 0]]
    ).astype(np.float32)
    np.testing.assert_array_equal(result["historical"], expected[None])
    np.testing.assert_array_equal(result["counts"], [2])
    np.testing.assert_array_equal(result["genes"], ["G2", "G1"])
