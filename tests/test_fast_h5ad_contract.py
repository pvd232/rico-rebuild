"""Verify fast H5AD selection against the AnnData reference path."""

from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from rico.cell_types.k562.fast_h5ad import compare_fast_h5ad
from rico.data.fast_h5ad import FastH5ADLoader, read_selected
from rico.plans.k562.fast_h5ad import declare_fast_h5ad_experiment
from viper.artifacts import StageArtifactRef
from viper.authoring import run_artifact
from viper.references import LocalFileRef, ResolvedRunRef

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
        values = values.toarray()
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

        report = compare_fast_h5ad(
            path,
            seed=7,
            row_count=4,
            gene_count=4,
            iterations=2,
            missing_gene_id="missing",
        )
        assert report.matrix_storage == storage
        assert report.axis_names_equal is True
        assert report.values_equal is True
        assert report.max_absolute_difference == 0.0
        assert report.repeated_row_count == 1
        assert report.repeated_gene_count == 1
        assert report.missing_gene_ids == ("missing",)
        assert all(field.values_equal for field in report.field_comparisons)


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


def test_declares_canonical_fast_h5ad_comparison(tmp_path: Path) -> None:
    """Connect the accepted slim atlas to one retained benchmark artifact."""
    previous_run = ResolvedRunRef(
        sha256="a" * 64,
        bytes=1,
        stored_at=LocalFileRef(
            workspace=tmp_path.resolve(),
            store_id="b" * 32,
            commit="c" * 64,
            path="experiments/slim/runs/canonical/run/resolved.yaml",
        ),
    )
    slim_atlas = run_artifact(
        previous_run,
        StageArtifactRef(stage_id="build_slim_atlas", artifact_name="slim_atlas"),
        path="inputs/k562/K562_essential_slim_log1p.h5ad",
        data_role="training",
    )

    study = declare_fast_h5ad_experiment(slim_atlas)
    selected = study.variants["canonical"]

    assert study.experiment_id == "k562_fast_h5ad_comparison"
    assert tuple(selected.stages) == ("compare_h5ad_readers",)
    assert (
        selected.stages["compare_h5ad_readers"].spec.inputs["slim_atlas"] == slim_atlas
    )
    assert selected.estimator.output_name == "comparison"
