"""Reconstruct the distinct MIL and Hopfield populations from original counts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rico.config import MatchedControlTransportConfig
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.control_state import PerturbationSplitOrder, _load_program_bank
from rico.domain.matched_control_residuals import (
    _load_control_state,
    _pairwise_squared_distances,
    _sinkhorn_plan,
    _whiten_on_controls,
)
from rico.solvers.nnls import prepare_dense_nnls, solve_dense_nnls_tensor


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
    historical_means: np.ndarray,
    current_means: np.ndarray,
    matched_control_means: np.ndarray,
    global_control_mean: np.ndarray,
) -> dict[str, np.ndarray]:
    """Keep population means distinct while sharing the current control population."""
    if (
        historical_means.shape != current_means.shape
        or current_means.shape != matched_control_means.shape
    ):
        raise ValueError("Treated and matched-control population axes differ")
    return {
        "residuals": (historical_means - matched_control_means).astype(np.float32),
        "historical_truth": (historical_means - global_control_mean).astype(np.float32),
        "current_truth": (current_means - global_control_mean).astype(np.float32),
        "current_residuals": (current_means - matched_control_means).astype(np.float32),
    }


@torch.no_grad()
def build_response_populations(
    *,
    raw_atlas_path: Path,
    slim_atlas_path: Path,
    control_state_path: Path,
    control_state_metadata_path: Path,
    control_program_bank_path: Path,
    control_program_bank_metadata_path: Path,
    matched_residuals_path: Path,
    partitions: PerturbationSplitOrder,
    cell_residuals_destination: Path,
    device: str,
) -> dict[str, np.ndarray]:
    """Match original FIT cells to current controls, restoring only missing cell states."""
    state = _load_control_state(control_state_path, control_state_metadata_path)
    bank = _load_program_bank(
        control_program_bank_path, control_program_bank_metadata_path
    )
    with np.load(matched_residuals_path, allow_pickle=False) as matched:
        labels = matched["perturbation_labels"].astype(str)
        row_by_name = {str(name): row for row, name in enumerate(labels)}
        rows = np.asarray(
            [row_by_name[name] for name in partitions.fit + partitions.tune]
        )
        genes = matched["response_gene_ids"].astype(str)
        anchors = matched["matched_control_means"][rows].copy()
        current = matched["treated_means"][rows].copy()
    control_mask = state.split_labels == "control"
    control_ids = state.cell_ids[control_mask]
    with FastH5ADLoader(slim_atlas_path) as slim:
        index = {str(name): row for row, name in enumerate(slim.obs_names)}
        control_rows = np.asarray(
            [index[str(name)] for name in control_ids], dtype=np.int64
        )
        control_values = slim.read_selected(
            row_idx=control_rows, gene_ids=tuple(genes)
        ).values
    controls = torch.as_tensor(control_values, device=device)
    global_control_mean = control_values.astype(np.float64).mean(0)
    known = {str(name): row for row, name in enumerate(state.cell_ids)}
    kernel = prepare_dense_nnls(bank.programs, device=device)
    means = []
    cell_ids = []
    cell_names = []
    offsets = [0]
    restored_count = 0
    restored_kkt = 0.0
    restored_update = 0.0
    restored_converged = True
    with FastH5ADLoader(raw_atlas_path) as raw:
        raw_labels = raw.read_obs_column("gene").astype(str)
        groups = [
            np.flatnonzero(raw_labels == name)
            for name in partitions.fit + partitions.tune
        ]
        if any(len(group) == 0 for group in groups):
            raise ValueError("Original atlas lacks a declared FIT or TUNE perturbation")
        gene_index = {str(name): row for row, name in enumerate(raw.var_names)}
        output_columns = np.asarray(
            [gene_index[str(name)] for name in genes], dtype=np.int64
        )
        control_columns = np.asarray(
            [gene_index[name] for name in bank.gene_ids], dtype=np.int64
        )
        count = sum(len(group) for group in groups[: len(partitions.fit)])
        cells = np.lib.format.open_memmap(
            cell_residuals_destination,
            mode="w+",
            dtype=np.float32,
            shape=(count, len(genes)),
        )
        for group_index, (name, group) in enumerate(
            zip(partitions.fit + partitions.tune, groups, strict=True)
        ):
            full = raw.read_selected(
                row_idx=group, gene_ids=tuple(raw.var_names)
            ).values
            expression = normalize_original_counts(full)
            output = expression[:, output_columns]
            means.append(output.astype(np.float64).mean(0))
            if group_index >= len(partitions.fit):
                continue
            ids = raw.obs_names[group].astype(str)
            shared = np.asarray(
                [known.get(str(cell), -1) for cell in ids], dtype=np.int64
            )
            coefficients = np.empty((len(group), bank.programs.shape[1]), np.float32)
            coefficients[shared >= 0] = state.coefficients[shared[shared >= 0]]
            missing = np.flatnonzero(shared < 0)
            if len(missing):
                restored = solve_dense_nnls_tensor(
                    torch.as_tensor(
                        expression[missing][:, control_columns], device=device
                    ),
                    kernel,
                    max_iterations=1500,
                    tolerance=1e-5,
                )
                coefficients[missing] = restored.coefficients.cpu().numpy()
                restored_count += len(missing)
                restored_kkt = max(
                    restored_kkt, float(restored.maximum_kkt_violation.item())
                )
                restored_update = max(
                    restored_update, float(restored.maximum_update.item())
                )
                restored_converged &= bool(restored.converged.item())
            joined = np.concatenate((state.coefficients[control_mask], coefficients))
            whitened = _whiten_on_controls(
                joined, np.arange(len(joined)) < len(control_ids), ridge=1e-4
            )
            wc = torch.as_tensor(whitened[: len(control_ids)], device=device)
            wf = torch.as_tensor(whitened[len(control_ids) :], device=device)
            cost = _pairwise_squared_distances(wf, wc) / float(bank.programs.shape[1])
            transport = _sinkhorn_plan(
                cost,
                torch.full((len(group),), 1.0 / len(group), device=device),
                torch.full((len(control_ids),), 1.0 / len(control_ids), device=device),
                MatchedControlTransportConfig(),
            ).plan
            local = (
                transport / transport.sum(1, keepdim=True).clamp_min(1e-30)
            ) @ controls
            anchor = torch.as_tensor(anchors[group_index], device=device)
            residual = (
                torch.as_tensor(output, device=device)
                - local
                - (anchor - local.mean(0))
            )
            lo = offsets[-1]
            cells[lo : lo + len(group)] = residual.cpu().numpy()
            offsets.append(lo + len(group))
            cell_ids.extend(ids.tolist())
            cell_names.extend([name] * len(group))
        cells.flush()
    result = population_responses(
        np.asarray(means), current, anchors, global_control_mean
    )
    result.update(
        perturbation_labels=np.asarray(partitions.fit + partitions.tune),
        split_labels=np.asarray(
            ["fit"] * len(partitions.fit) + ["tune"] * len(partitions.tune)
        ),
        response_gene_ids=genes,
        residual_cell_ids=np.asarray(cell_ids),
        residual_cell_perturbation_labels=np.asarray(cell_names),
        residual_cell_split_labels=np.full(len(cell_ids), "fit"),
        cell_offsets=np.asarray(offsets, dtype=np.int64),
        restored_cell_count=np.asarray(restored_count, dtype=np.int64),
        restored_maximum_kkt_violation=np.asarray(restored_kkt),
        restored_maximum_update=np.asarray(restored_update),
        restored_converged=np.asarray(restored_converged),
    )
    return result
