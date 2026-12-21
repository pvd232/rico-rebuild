"""Verify FIT-only response coordinates and cell-pool reconstruction."""

from pathlib import Path

import numpy as np
import pytest
import torch

from rico.config import ResponseGeometryConfig
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.response_geometry import (
    _project_fit_cells,
    build_response_geometry,
    fit_response_basis,
)
from tests.stage_inputs import LocalInput


def test_basis_retains_the_adopted_256_column_construction() -> None:
    """Preserve the published QR convention and an orthonormal 128-column decoder."""
    generator = torch.Generator().manual_seed(7)
    responses = torch.randn(260, 280, generator=generator)
    basis = fit_response_basis(responses)
    values, left = torch.linalg.eigh(responses @ responses.T)
    initial = (
        ((responses.T @ left[:, -256:]) / values[-256:].clamp_min(1e-10).sqrt()[None])
        .flip(1)
        .contiguous()
    )
    full, triangular = torch.linalg.qr(initial, mode="reduced")
    full *= torch.where(triangular.diag() < 0, -1.0, 1.0)[None]
    torch.testing.assert_close(basis, full[:, :128], rtol=0, atol=0)
    torch.testing.assert_close(basis.T @ basis, torch.eye(128), rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="256 FIT rows"):
        fit_response_basis(responses[:128])


def test_geometry_ignores_tune_cells_and_outcomes(tmp_path: Path) -> None:
    """Poison TUNE data while observing identical FIT frames, sampling and reliability."""
    rng = np.random.default_rng(31)
    fit = tuple(f"G{i}" for i in range(260))
    partitions = PerturbationSplitOrder(fit=fit, tune=("T",), hold=("H",))
    means = rng.normal(size=(261, 280)).astype(np.float32)
    cells = np.repeat(means[:260], 2, axis=0) + rng.normal(
        scale=0.01, size=(520, 280)
    ).astype(np.float32)
    cells = np.concatenate((cells, np.zeros((1, 280), np.float32)))
    summaries = tmp_path / "means.npz"
    cell_path = tmp_path / "cells.npy"

    results = []
    for poison in (False, True):
        # The two populations differ only in their TUNE measurements.
        means[-1] = np.nan if poison else 0
        cells[-1] = np.nan if poison else 0
        np.savez(
            summaries,
            perturbation_labels=np.asarray(fit + ("T",)),
            split_labels=np.asarray(["fit"] * 260 + ["tune"]),
            response_gene_ids=np.asarray([f"gene{i}" for i in range(280)]),
            residuals=means,
            residual_cell_perturbation_labels=np.asarray(
                [name for name in fit for _ in range(2)] + ["T"]
            ),
            residual_cell_split_labels=np.asarray(["fit"] * 520 + ["tune"]),
        )
        np.save(cell_path, cells)

        results.append(
            build_response_geometry(
                LocalInput(summaries), LocalInput(cell_path), partitions, device="cpu"
            )
        )
    wider = build_response_geometry(
        summaries,
        cell_path,
        partitions,
        device="cpu",
        config=ResponseGeometryConfig(
            family_width=128, cell_width=32, anchor_width=96, farthest_cells=1
        ),
    )
    assert isinstance(wider.state["family_target"], torch.Tensor)
    assert wider.state["family_target"].shape == (len(fit), 128)
    assert isinstance(wider.state["anchors"], torch.Tensor)
    assert wider.state["anchors"].shape == (len(fit), 96)
    assert wider.cell_values.shape == (520, 32)
    graph = wider.state["graph_values"]
    assert isinstance(graph, torch.Tensor) and graph.shape == (len(fit), 64)
    assert not graph[:, 32:].count_nonzero()
    assert all(len(indices) == 1 for indices in wider.farthest.values())
    first, second = results
    for name, value in first.state.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, second.state[name], rtol=0, atol=0)
    torch.testing.assert_close(first.cell_values, second.cell_values, rtol=0, atol=0)
    assert "control_target" not in first.state
    assert "control_frame" not in first.state
    assert first.cell_values.shape == (520, 64)
    np.testing.assert_array_equal(first.cell_offsets, np.arange(261) * 2)
    for index in first.farthest:
        np.testing.assert_array_equal(first.farthest[index], second.farthest[index])


def test_streamed_cell_projection_preserves_permuted_rows(tmp_path: Path) -> None:
    """A FIT cell can precede or follow a TUNE cell across a block boundary."""
    matrix = np.arange(4100 * 3, dtype=np.float32).reshape(4100, 3)
    rows = np.array([4098, 0, 4095, 10, 4096])
    projection = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    path = tmp_path / "cells.npy"
    np.save(path, matrix)
    result = _project_fit_cells(LocalInput(path), (4100, 3), rows, projection)
    torch.testing.assert_close(result, torch.from_numpy(matrix[rows]) @ projection)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Truncated"):
        _project_fit_cells(LocalInput(path), (4100, 3), rows, projection)
