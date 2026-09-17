"""Verify the shared FastH5AD reader against AnnData fixtures."""

from pathlib import Path
from typing import Any, cast

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from rico.data.fast_h5ad import FastH5ADLoader, read_selected

VALUES = np.asarray(
    [
        [1.0, 0.0, 3.0],
        [0.0, 5.0, 0.0],
        [7.0, 0.0, 9.0],
        [0.0, 11.0, 12.0],
    ],
    dtype=np.float32,
)


def _write_h5ad(path: Path, *, sparse: bool) -> None:
    """Write one fixture with named axes and retained categorical fields."""
    obs = pd.DataFrame(
        {
            "gene": pd.Categorical(["control", "TP53", "BRCA1", "TP53"]),
            "mitopercent": np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        },
        index=pd.Index(["c0", "c1", "c2", "c3"], name="cell_barcode"),
    )
    var = pd.DataFrame(
        {"gene_name": pd.Categorical(["A", "B", "C"])},
        index=pd.Index(["g1", "g2", "g3"], name="gene_id"),
    )
    matrix = sp.csr_matrix(VALUES) if sparse else VALUES
    ad.AnnData(X=matrix, obs=obs, var=var).write_h5ad(path)


def _reference_selection(path: Path) -> np.ndarray:
    """Read the declared fixture request through AnnData."""
    reference = ad.read_h5ad(path)
    values = reference[[3, 1, 3, 0], ["g3", "g1", "g3"]].X
    if hasattr(values, "toarray"):
        values = cast(Any, values).toarray()
    return np.asarray(values, dtype=np.float32)


def test_fast_reader_matches_reference_reader(tmp_path: Path) -> None:
    """Preserve values, dtype, repeats, missing IDs, and schema for dense and CSR."""
    for storage in ("dense", "csr"):
        path = tmp_path / f"{storage}.h5ad"
        _write_h5ad(path, sparse=storage == "csr")
        result = read_selected(
            path,
            row_idx=[3, 1, 3, 0],
            gene_ids=["g3", "missing", "g1", "g3"],
        )

        assert result.row_indices == (3, 1, 3, 0)
        assert result.present_gene_ids == ("g3", "g1", "g3")
        assert result.missing_gene_ids == ("missing",)
        assert result.values.dtype == np.float32
        np.testing.assert_array_equal(result.values, _reference_selection(path))


def test_reads_legacy_anndata_categorical_columns(tmp_path: Path) -> None:
    """Decode integer codes through the pre-0.8 ``__categories`` layout."""
    path = tmp_path / "legacy-categorical.h5ad"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("X", data=np.zeros((3, 2), dtype=np.float32))
        obs_group = handle.create_group("obs")
        obs_group.attrs["_index"] = "_index"
        obs_group.create_dataset("_index", data=np.asarray([b"c0", b"c1", b"c2"]))
        obs_group.create_dataset("TF", data=np.asarray([1, 0, -1], dtype=np.int8))
        categories = obs_group.create_group("__categories")
        categories.create_dataset("TF", data=np.asarray([b"GFP", b"mCherry"]))
        var_group = handle.create_group("var")
        var_group.attrs["_index"] = "_index"
        var_group.create_dataset("_index", data=np.asarray([b"g0", b"g1"]))

    with FastH5ADLoader(path) as loader:
        assert loader.read_obs_column("TF").tolist() == ["mCherry", "GFP", None]


def test_rejects_unsupported_or_misaligned_h5ad(tmp_path: Path) -> None:
    """Reject unsupported CSC storage and axes that do not align with ``X``."""
    csc_path = tmp_path / "csc.h5ad"
    obs = pd.DataFrame(index=pd.Index(["c0", "c1", "c2", "c3"], name="cell"))
    var = pd.DataFrame(index=pd.Index(["g1", "g2", "g3"], name="gene"))
    ad.AnnData(X=sp.csc_matrix(VALUES), obs=obs, var=var).write_h5ad(csc_path)
    with pytest.raises(TypeError, match="unsupported matrix group"):
        FastH5ADLoader(csc_path).open()

    misaligned_path = tmp_path / "misaligned.h5ad"
    with h5py.File(misaligned_path, "w") as handle:
        handle.create_dataset("X", data=np.zeros((2, 2), dtype=np.float32))
        obs_group = handle.create_group("obs")
        obs_group.attrs["_index"] = "cell"
        obs_group.create_dataset("cell", data=np.asarray([b"c0"]))
        var_group = handle.create_group("var")
        var_group.attrs["_index"] = "gene"
        var_group.create_dataset("gene", data=np.asarray([b"g0", b"g1"]))
    with pytest.raises(ValueError, match="does not match"):
        FastH5ADLoader(misaligned_path).open()
