"""Reconstruct shared MIL and Hopfield responses from original treated cells."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch

from rico.config import (
    ControlStateProjectionConfig,
    MatchedControlTransportConfig,
    ResponseSettings,
)
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.control_state import PerturbationSplitOrder, _load_program_bank
from rico.domain.matched_control_residuals import (
    _load_control_state,
    _pairwise_squared_distances,
    _sinkhorn_plan,
    _whiten_on_controls,
)
from rico.files import BinaryInput, FileSource, open_binary
from rico.solvers.nnls import (
    DenseNNLSKernel,
    prepare_dense_nnls,
    solve_dense_nnls_tensor,
)


def normalize_original_counts(values: np.ndarray) -> np.ndarray:
    """Preserve the original float32 divide-then-scale CP10K normalization."""
    expression = np.asarray(values, dtype=np.float32).copy()
    totals = expression.sum(1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("Original treated cells must have positive library totals")
    expression /= np.maximum(totals, 1e-9)
    expression *= 10_000.0
    np.log1p(expression, out=expression)
    return expression


def population_responses(
    original_means: np.ndarray,
    matched_control_means: np.ndarray,
    global_control_mean: np.ndarray,
) -> dict[str, np.ndarray]:
    """Subtract the chosen reference from training means and score against the global mean."""
    if original_means.shape != matched_control_means.shape:
        raise ValueError("Treated and matched-control population axes differ")
    return {
        "residuals": (original_means - matched_control_means).astype(np.float32),
        "global_control_truth": (original_means - global_control_mean).astype(
            np.float32
        ),
    }


def read_control_expression(
    path: FileSource, rows: np.ndarray, genes: tuple[str, ...]
) -> np.ndarray:
    """Read dense Atlas blocks while preserving requested control and gene order."""
    with open_binary(path) as stream, FastH5ADLoader(stream) as atlas:
        gene_index = {str(name): row for row, name in enumerate(atlas.var_names)}
        columns = np.asarray([gene_index[name] for name in genes], dtype=np.int64)
    result = np.empty((len(rows), len(genes)), dtype=np.float32)
    with open_binary(path) as stream, h5py.File(stream, "r") as archive:
        matrix = archive["X"]
        if isinstance(matrix, h5py.Group):
            with open_binary(path) as stream, FastH5ADLoader(stream) as atlas:
                return atlas.read_selected(row_idx=rows, gene_ids=genes).values
        if not isinstance(matrix, h5py.Dataset):
            raise ValueError("Atlas expression must be a dense dataset or sparse group")
        for start in range(0, matrix.shape[0], 8192):
            stop = min(start + 8192, matrix.shape[0])
            selected = np.flatnonzero((rows >= start) & (rows < stop))
            if len(selected):
                block = np.asarray(matrix[start:stop], dtype=np.float32)
                result[selected] = block[rows[selected] - start][:, columns]
    return result


def _restore_cell_states(
    raw: FastH5ADLoader,
    rows: np.ndarray,
    columns: np.ndarray,
    kernel: DenseNNLSKernel,
    device: str,
    projection: ControlStateProjectionConfig,
) -> tuple[dict[str, np.ndarray], float, float, bool]:
    """Project missing FIT/TUNE cells in batches without admitting HOLD or controls."""
    restored: dict[str, np.ndarray] = {}
    kkt = update = 0.0
    converged = True
    for start in range(0, len(rows), 1024):
        selected = rows[start : start + 1024]
        expression = normalize_original_counts(
            raw.read_selected(row_idx=selected, gene_ids=tuple(raw.var_names)).values
        )
        fitted = solve_dense_nnls_tensor(
            torch.as_tensor(expression[:, columns], device=device),
            kernel,
            max_iterations=projection.max_iterations,
            tolerance=projection.tolerance,
        )
        restored.update(
            zip(
                raw.obs_names[selected].astype(str),
                fitted.coefficients.cpu().numpy(),
                strict=True,
            )
        )
        kkt = max(kkt, float(fitted.maximum_kkt_violation.item()))
        update = max(update, float(fitted.maximum_update.item()))
        converged &= bool(fitted.converged.item())
    return restored, kkt, update, converged


def _match_controls(
    coefficients: np.ndarray,
    control_coefficients: np.ndarray,
    transport: MatchedControlTransportConfig,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each treated cell's control weights and the final maximum scaling update.

    The OT cost is squared distance per control program. Whitening uses
    the control population alone to estimate the covariance.
    """
    joined = np.concatenate((control_coefficients, coefficients))
    if transport.whiten:
        joined = _whiten_on_controls(
            joined,
            np.arange(len(joined)) < len(control_coefficients),
            ridge=transport.whitening_ridge,
        )
    wc = torch.as_tensor(joined[: len(control_coefficients)], device=device)
    wf = torch.as_tensor(joined[len(control_coefficients) :], device=device)
    cost = _pairwise_squared_distances(wf, wc) / float(coefficients.shape[1])
    solution = _sinkhorn_plan(
        cost,
        torch.full((len(coefficients),), 1.0 / len(coefficients), device=device),
        torch.full(
            (len(control_coefficients),), 1.0 / len(control_coefficients), device=device
        ),
        transport,
    )
    plan = solution.plan
    weights = plan / plan.sum(1, keepdim=True).clamp_min(1e-30)
    return weights, solution.maximum_scaling_update


@torch.no_grad()
def build_response_populations(
    *,
    raw_atlas_path: FileSource,
    slim_atlas_path: FileSource,
    control_state_path: FileSource,
    control_state_metadata_path: Path | BinaryInput,
    control_program_bank_path: FileSource,
    control_program_bank_metadata_path: Path | BinaryInput,
    response_gene_ids: tuple[str, ...],
    partitions: PerturbationSplitOrder,
    cell_residuals_destination: Path,
    projection: ControlStateProjectionConfig = ResponseSettings().projection,
    transport: MatchedControlTransportConfig | None = ResponseSettings().transport,
    device: str,
) -> dict[str, np.ndarray]:
    """Estimate a control expression profile for each FIT and TUNE perturbation.

    A null transport uses one global mean and skips matching. In the
    matched arm, treated cells omitted from the slim atlas get
    NNLS coefficients from their original counts. Only FIT cell residuals
    enter the cell matrix used to supervise MIL.
    """
    state = _load_control_state(control_state_path, control_state_metadata_path)
    bank = _load_program_bank(
        control_program_bank_path, control_program_bank_metadata_path
    )
    # A refit can preserve the rank while changing the meaning of every
    # coefficient. Use the same programs for both QC and restored cells.
    if (
        state.metadata.program_bank_sha256 != bank.metadata.programs_sha256
        or tuple(state.gene_ids) != bank.gene_ids
    ):
        raise ValueError("Cell coefficients and control programs have different bases")
    genes = np.asarray(response_gene_ids)
    control_mask = state.split_labels == "control"
    control_ids = state.cell_ids[control_mask]
    with open_binary(slim_atlas_path) as stream, FastH5ADLoader(stream) as slim:
        index = {str(name): row for row, name in enumerate(slim.obs_names)}
        control_rows = np.asarray(
            [index[str(name)] for name in control_ids], dtype=np.int64
        )
    control_values = read_control_expression(
        slim_atlas_path, control_rows, response_gene_ids
    )
    controls = torch.as_tensor(control_values, device=device)
    global_control_mean = control_values.astype(np.float64).mean(0)
    known = {str(name): row for row, name in enumerate(state.cell_ids)}
    means: list[np.ndarray] = []
    anchors: list[np.ndarray] = []
    scaling_updates: list[torch.Tensor] = []
    cell_ids: list[str] = []
    cell_names: list[str] = []
    offsets = [0]
    names = partitions.fit + partitions.tune
    with open_binary(raw_atlas_path) as stream, FastH5ADLoader(stream) as raw:
        raw_labels = raw.read_obs_column("gene").astype(str)
        groups = [np.flatnonzero(raw_labels == name) for name in names]
        if any(len(group) == 0 for group in groups):
            raise ValueError("Original atlas lacks a declared FIT or TUNE perturbation")
        gene_index = {str(name): row for row, name in enumerate(raw.var_names)}
        output_columns = np.asarray(
            [gene_index[name] for name in response_gene_ids], dtype=np.int64
        )
        control_columns = np.asarray(
            [gene_index[name] for name in bank.gene_ids], dtype=np.int64
        )
        missing_rows = np.flatnonzero(
            np.isin(raw_labels, names)
            & np.asarray([str(cell) not in known for cell in raw.obs_names], dtype=bool)
        )
        restored: dict[str, np.ndarray] = {}
        restored_kkt = restored_update = 0.0
        restored_converged = True
        if transport is not None:
            kernel = prepare_dense_nnls(bank.programs, device=device)
            restored, restored_kkt, restored_update, restored_converged = (
                _restore_cell_states(
                    raw, missing_rows, control_columns, kernel, device, projection
                )
            )
        count = sum(len(group) for group in groups[: len(partitions.fit)])
        cells = np.lib.format.open_memmap(
            cell_residuals_destination,
            mode="w+",
            dtype=np.float32,
            shape=(count, len(genes)),
        )
        for group_index, (name, group) in enumerate(zip(names, groups, strict=True)):
            expression = normalize_original_counts(
                raw.read_selected(row_idx=group, gene_ids=tuple(raw.var_names)).values
            )
            output = expression[:, output_columns]
            means.append(output.astype(np.float64).mean(0))
            ids = raw.obs_names[group].astype(str)
            if transport is None:
                anchors.append(global_control_mean)
                reference = torch.as_tensor(global_control_mean, device=device)
            else:
                shared = np.asarray(
                    [known.get(str(cell), -1) for cell in ids], dtype=np.int64
                )
                coefficients = np.empty(
                    (len(group), bank.programs.shape[1]), np.float32
                )
                coefficients[shared >= 0] = state.coefficients[shared[shared >= 0]]
                missing = np.flatnonzero(shared < 0)
                if len(missing):
                    coefficients[missing] = np.asarray(
                        [restored[str(cell)] for cell in ids[missing]]
                    )
                weights, update = _match_controls(
                    coefficients, state.coefficients[control_mask], transport, device
                )
                scaling_updates.append(update)
                anchors.append((weights.mean(0) @ controls).cpu().numpy())
                reference = (
                    weights @ controls if group_index < len(partitions.fit) else None
                )
            if reference is None or group_index >= len(partitions.fit):
                continue
            residual = torch.as_tensor(output, device=device) - reference
            lo = offsets[-1]
            cells[lo : lo + len(group)] = residual.cpu().numpy()
            offsets.append(lo + len(group))
            cell_ids.extend(ids.tolist())
            cell_names.extend([name] * len(group))
        cells.flush()
    result = population_responses(
        np.asarray(means),
        np.asarray(anchors),
        global_control_mean,
    )
    result.update(
        perturbation_labels=np.asarray(names),
        split_labels=np.asarray(
            ["fit"] * len(partitions.fit) + ["tune"] * len(partitions.tune)
        ),
        response_gene_ids=genes,
        control_subtraction=np.asarray(
            "matched" if transport is not None else "global"
        ),
        residual_cell_ids=np.asarray(cell_ids),
        residual_cell_perturbation_labels=np.asarray(cell_names),
        residual_cell_split_labels=np.full(len(cell_ids), "fit"),
        cell_offsets=np.asarray(offsets, dtype=np.int64),
        restored_cell_count=np.asarray(len(restored), dtype=np.int64),
        restored_maximum_kkt_violation=np.asarray(restored_kkt),
        restored_maximum_update=np.asarray(restored_update),
        restored_converged=np.asarray(restored_converged),
    )
    if transport is not None:
        result["matched_control_means"] = np.asarray(anchors)
        # One value per perturbation in FIT then TUNE order. The tolerance
        # describes convergence after the fixed budget and never truncates a fit.
        updates = torch.stack(scaling_updates).cpu().numpy()
        result["transport_maximum_scaling_update"] = updates
        result["transport_convergence_tolerance"] = np.asarray(
            transport.convergence_tolerance
        )
        result["transport_converged"] = updates <= transport.convergence_tolerance
    return result
