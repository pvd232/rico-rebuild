import hashlib
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from rico.config import ResponseGeometryConfig
from rico.domain.global_response import half_assignments, project_global_cells
from rico.domain.response_geometry import choose_response_basis
from rico.experiments.fit_strata_diagnostics import split_half


def test_global_projection_uses_exact_cells_and_controls(tmp_path: Path):
    rng = np.random.default_rng(5)
    x = rng.random((14, 5), dtype=np.float32)
    labels = np.array(
        [
            "non-targeting",
            "A",
            "B",
            "A",
            "B",
            "non-targeting",
            "A",
            "B",
            "C",
            "A",
            "B",
            "C",
            "non-targeting",
            "C",
        ]
    )
    bars = np.array([f"cell{r}" for r in range(len(x))])
    genes = np.array([f"g{r}" for r in range(x.shape[1])])
    path = tmp_path / "atlas.h5ad"
    with h5py.File(path, "w") as h:
        h["X"] = x
        h["obs/cell_barcode"] = bars.astype("S")
        categories, codes = np.unique(labels, return_inverse=True)
        h["obs/gene/categories"] = categories.astype("S")
        h["obs/gene/codes"] = codes
        h["var/gene_id"] = genes.astype("S")
        h["uns/rico_slim_atlas/expression_surface"] = b"log1p_cp10k"
    group_rows = [np.flatnonzero(labels == n) for n in ("A", "B", "C")]
    order = np.concatenate(group_rows)
    offsets = np.r_[0, np.cumsum([len(r) for r in group_rows])]
    chosen = np.arange(offsets[2])
    reference = x[labels == "non-targeting"].mean(0, dtype=np.float64)
    residual = (x[order[chosen]] - reference).astype(np.float32)
    response = torch.tensor(np.stack([residual[:4].mean(0), residual[4:].mean(0)]))
    basis1 = torch.eye(5)[:, :2]
    basis2 = torch.eye(5)[:, 2:4]
    first, proof1 = project_global_cells(
        path,
        bars[order],
        labels[order],
        offsets,
        chosen,
        np.array([4, 4]),
        genes,
        response,
        basis1,
        expected_controls=3,
    )
    second, proof2 = project_global_cells(
        path,
        bars[order],
        labels[order],
        offsets,
        chosen,
        np.array([4, 4]),
        genes,
        response,
        basis2,
        expected_controls=3,
    )
    torch.testing.assert_close(first, torch.from_numpy(residual) @ basis1)
    torch.testing.assert_close(second, torch.from_numpy(residual) @ basis2)
    assert proof1["global_residual_sha256"] == proof2["global_residual_sha256"]
    order_in_atlas = np.argsort(order[chosen])
    assert (
        proof1["global_residual_sha256"]
        == hashlib.sha256(residual[order_in_atlas].tobytes()).hexdigest()
    )
    assert proof1["split_half"] == pytest.approx(proof2["split_half"])
    actual_rng = np.random.default_rng(123465)
    expected = [
        split_half(residual[:4], actual_rng, 4),
        split_half(residual[4:], actual_rng, 4),
    ]
    assert proof1["split_half"] == pytest.approx(expected, abs=1e-6)
    with pytest.raises(
        ValueError, match="global residual means differ|Global residual means differ"
    ):
        project_global_cells(
            path,
            bars[order],
            labels[order],
            offsets,
            chosen,
            np.array([4, 4]),
            genes,
            response + 0.1,
            basis1,
            expected_controls=3,
        )


def test_half_draws_respect_skipped_groups():
    offsets = np.array([0, 5, 27, 32, 36])
    selected = np.arange(27, 36)
    assignment = half_assignments(offsets, selected)
    assert assignment.shape == (5, 9)
    assert np.all((assignment[:, :5] == 0).sum(1) == 2)
    assert np.all((assignment[:, :5] == 1).sum(1) == 2)
    assert np.all((assignment[:, 5:] == 0).sum(1) == 2)


def test_basis_override_is_exact():
    response = torch.randn(270, 300)
    config = ResponseGeometryConfig()
    fixed = torch.linalg.qr(torch.randn(300, config.basis_width)).Q
    assert torch.equal(choose_response_basis(response, config, fixed), fixed)
    with pytest.raises(ValueError, match="Fixed response basis"):
        choose_response_basis(response, config, fixed[:, :-1])
