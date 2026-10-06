"""Compare all-treated OT anchors with frozen filtered-treated anchors, without Viper."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from rico.config import MatchedControlTransportConfig
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.control_state import PerturbationSplitOrder, _load_program_bank
from rico.domain.matched_control_residuals import (
    _pairwise_squared_distances,
    _sinkhorn_plan,
    _whiten_on_controls,
)
from rico.domain.response_populations import normalize_original_counts
from rico.solvers.nnls import (
    DenseNNLSKernel,
    prepare_dense_nnls,
    solve_dense_nnls_tensor,
)
from rico.stages.hopfield.config import HopfieldTrainConfig
from rico.stages.mil.config import MILTrainConfig
from tools.run_txpert_split import (
    hopfield_inputs,
    mil_inputs,
    shared_inputs,
    train_hopfield,
    train_mil,
    write_json,
)


def replace_anchors(
    values: dict[str, np.ndarray], old: np.ndarray, new: np.ndarray
) -> dict[str, np.ndarray]:
    """Change OT centering while retaining the evaluation truth and cell identities."""
    if old.shape != new.shape or old.shape != values["residuals"].shape:
        raise ValueError("Anchor and response axes differ")
    result = values.copy()
    delta = old.astype(np.float64) - new.astype(np.float64)
    for name in ("residuals", "control_residuals"):
        result[name] = (values[name].astype(np.float64) + delta).astype(np.float32)
    return result


def shift_cells(
    original_path: Path,
    destination: Path,
    values: dict[str, np.ndarray],
    old: np.ndarray,
    new: np.ndarray,
) -> None:
    """Reuse all-cell OT residuals by replacing their perturbation centering constants."""
    original = np.load(original_path, mmap_mode="r")
    cells = np.lib.format.open_memmap(
        destination, mode="w+", dtype=np.float32, shape=original.shape
    )
    offsets = values["cell_offsets"]
    names = values["perturbation_labels"].astype(str)
    for row in range(len(offsets) - 1):
        lo, hi = int(offsets[row]), int(offsets[row + 1])
        if not np.all(
            values["residual_cell_perturbation_labels"][lo:hi].astype(str) == names[row]
        ):
            raise ValueError("Cell offset and perturbation order differ")
        cells[lo:hi] = original[lo:hi] + (old[row] - new[row])
    cells.flush()


def read_control_expression(
    path: Path, rows: np.ndarray, genes: tuple[str, ...]
) -> np.ndarray:
    """Read dense Atlas chunks sequentially while preserving control and gene order."""
    with FastH5ADLoader(path) as atlas:
        gene_index = {str(name): row for row, name in enumerate(atlas.var_names)}
        columns = np.asarray([gene_index[name] for name in genes], dtype=np.int64)
    with h5py.File(path, "r") as archive:
        matrix = archive["X"]
        if not isinstance(matrix, h5py.Dataset):
            raise ValueError("This ablation expects the retained dense slim Atlas")
        result = np.empty((len(rows), len(genes)), np.float32)
        for start in range(0, matrix.shape[0], 8192):
            selected = np.flatnonzero((rows >= start) & (rows < start + 8192))
            if len(selected):
                block = matrix[start : start + 8192]
                result[selected] = block[rows[selected] - start][:, columns]
    return result


def project_excluded_cells(
    raw: FastH5ADLoader,
    names: list[str],
    known: dict[str, int],
    columns: np.ndarray,
    kernel: DenseNNLSKernel,
    output: Path,
) -> dict[str, np.ndarray]:
    """Batch independent 1,500-step projections and save each completed block."""
    labels = raw.read_obs_column("gene").astype(str)
    cell_ids = raw.obs_names.astype(str)
    included = np.isin(labels, names)
    missing = np.asarray([str(cell) not in known for cell in cell_ids], dtype=bool)
    rows = np.flatnonzero(included & missing)
    result = {}
    output.mkdir(exist_ok=True)
    for start in range(0, len(rows), 1024):
        selected = rows[start : start + 1024]
        saved = output / f"{start:05d}.npz"
        if saved.exists():
            with np.load(saved, allow_pickle=False) as archive:
                if not np.array_equal(archive["cell_ids"], cell_ids[selected]):
                    raise ValueError("Saved projection cell order changed")
                states = archive["coefficients"]
        else:
            expression = normalize_original_counts(
                raw.read_selected(
                    row_idx=selected, gene_ids=tuple(raw.var_names)
                ).values
            )
            fitted = solve_dense_nnls_tensor(
                torch.as_tensor(expression[:, columns], device="cuda"),
                kernel,
                max_iterations=1500,
                tolerance=1e-5,
            )
            states = fitted.coefficients.cpu().numpy()
            np.savez(saved, cell_ids=cell_ids[selected], coefficients=states)
        result.update(zip(cell_ids[selected].tolist(), states, strict=True))
    print("PROJECTED_EXCLUDED", len(result), flush=True)
    return result


@torch.no_grad()
def rebuild_anchors(source: dict[str, Any], output: Path) -> dict[str, Any]:
    """Match all FIT/TUNE cells to fixed controls; reuse completed per-gene transport."""
    output.mkdir(parents=True, exist_ok=True)
    population_path = output / "populations.npz"
    cell_path = output / "mil_cells.npy"
    candidate = {
        **source,
        "population_responses": str(population_path),
        "cell_residuals": str(cell_path),
    }
    if (output / "completed.json").exists():
        return candidate
    with np.load(source["population_responses"], allow_pickle=False) as archive:
        values = {name: archive[name] for name in archive.files}
    names = values["perturbation_labels"].astype(str).tolist()
    genes = tuple(values["response_gene_ids"].astype(str).tolist())
    with np.load(source["matched_residuals"], allow_pickle=False) as archive:
        lookup = {
            str(name): row for row, name in enumerate(archive["perturbation_labels"])
        }
        old = archive["matched_control_means"][[lookup[name] for name in names]]
        if not np.array_equal(
            archive["response_gene_ids"].astype(str),
            values["response_gene_ids"].astype(str),
        ):
            raise ValueError("Old anchor gene order differs from response gene order")
    with np.load(source["control_state"], allow_pickle=False) as archive:
        ids = archive["cell_ids"].astype(str)
        coefficients = archive["coefficients"]
        control = archive["split_labels"].astype(str) == "control"
    if int(control.sum()) != 10576:
        raise ValueError("The control population must remain the frozen 10,576 cells")
    bank = _load_program_bank(
        Path(source["program_bank"]), Path(source["program_metadata"])
    )
    kernel = prepare_dense_nnls(bank.programs, device="cuda")
    known = {str(name): row for row, name in enumerate(ids)}
    with FastH5ADLoader(Path(source["slim_atlas"])) as slim:
        index = {str(name): row for row, name in enumerate(slim.obs_names)}
        rows = np.asarray([index[str(name)] for name in ids[control]], dtype=np.int64)
    controls = torch.as_tensor(
        read_control_expression(Path(source["slim_atlas"]), rows, genes), device="cuda"
    )
    anchors = []
    records = []
    tick = time.monotonic()
    with FastH5ADLoader(Path(source["raw_atlas"])) as raw:
        labels = raw.read_obs_column("gene").astype(str)
        gene_index = {str(name): row for row, name in enumerate(raw.var_names)}
        columns = np.asarray(
            [gene_index[name] for name in bank.gene_ids], dtype=np.int64
        )
        restored_states = project_excluded_cells(
            raw, names, known, columns, kernel, output / "projections"
        )
        for number, name in enumerate(names):
            saved = output / "anchors" / f"{number:04d}.npz"
            saved.parent.mkdir(exist_ok=True)
            if saved.exists():
                with np.load(saved, allow_pickle=False) as archive:
                    if str(archive["perturbation"]) != name:
                        raise ValueError("Saved transport perturbation order changed")
                    anchors.append(archive["anchor"])
                    records.append(
                        {
                            "perturbation": name,
                            "cells": int(archive["cells"]),
                            "restored": int(archive["restored"]),
                        }
                    )
                continue
            rows = np.flatnonzero(labels == name)
            if not len(rows):
                raise ValueError(f"No original treated cells for {name}")
            shared = np.asarray(
                [known.get(str(cell), -1) for cell in raw.obs_names[rows]]
            )
            states = np.empty((len(rows), bank.programs.shape[1]), np.float32)
            states[shared >= 0] = coefficients[shared[shared >= 0]]
            missing = np.flatnonzero(shared < 0)
            if len(missing):
                states[missing] = np.asarray(
                    [
                        restored_states[str(cell)]
                        for cell in raw.obs_names[rows[missing]]
                    ]
                )
            joined = np.concatenate((coefficients[control], states))
            whitened = _whiten_on_controls(
                joined, np.arange(len(joined)) < int(control.sum()), ridge=1e-4
            )
            wc = torch.as_tensor(whitened[: int(control.sum())], device="cuda")
            wf = torch.as_tensor(whitened[int(control.sum()) :], device="cuda")
            cost = _pairwise_squared_distances(wf, wc) / float(bank.programs.shape[1])
            plan = _sinkhorn_plan(
                cost,
                torch.full((len(rows),), 1.0 / len(rows), device="cuda"),
                torch.full(
                    (int(control.sum()),), 1.0 / int(control.sum()), device="cuda"
                ),
                MatchedControlTransportConfig(),
            ).plan
            normalized = plan / plan.sum(1, keepdim=True).clamp_min(1e-30)
            anchor = (normalized.mean(0) @ controls).cpu().numpy()
            np.savez(
                saved,
                perturbation=name,
                anchor=anchor,
                cells=len(rows),
                restored=len(missing),
            )
            anchors.append(anchor)
            records.append(
                {"perturbation": name, "cells": len(rows), "restored": len(missing)}
            )
            if number % 100 == 0:
                print(
                    "ANCHORS",
                    number + 1,
                    len(names),
                    round(time.monotonic() - tick, 1),
                    flush=True,
                )
    new = np.asarray(anchors)
    np.savez(population_path, allow_pickle=False, **replace_anchors(values, old, new))
    shift_cells(Path(source["cell_residuals"]), cell_path, values, old, new)
    write_json(
        output / "completed.json",
        {
            "seconds": time.monotonic() - tick,
            "control_cells": int(control.sum()),
            "treated_cells": sum(row["cells"] for row in records),
            "restored_cells": sum(row["restored"] for row in records),
            "anchor_max_abs_change": float(np.max(np.abs(old - new))),
            "groups": records,
        },
    )
    return candidate


def main() -> None:
    """Refit both unchanged model recipes on all-treated anchors and save each score."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.sources.read_text())
    partitions = PerturbationSplitOrder.model_validate_json(
        Path(source["partitions"]).read_bytes()
    )
    if (len(partitions.fit), len(partitions.tune), len(partitions.hold)) != (
        1703,
        82,
        272,
    ):
        raise ValueError("This ablation retains the full 1703/82/272 split")
    source = rebuild_anchors(source, args.output / "artifacts/transport")
    shared_path = args.output / "shared_inputs.json"
    if shared_path.exists():
        shared = {
            name: Path(value)
            for name, value in json.loads(shared_path.read_text()).items()
        }
    else:
        directory = args.output / "artifacts/shared"
        directory.mkdir(parents=True, exist_ok=True)
        shared = shared_inputs(source, directory, partitions)
        write_json(shared_path, {name: str(value) for name, value in shared.items()})
    results_path = args.output / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    directory = args.output / "artifacts/hopfield"
    directory.mkdir(parents=True, exist_ok=True)
    files = hopfield_inputs(shared, directory)
    files.update(
        test=Path(source["benchmark_split"]),
        scoring_truth=Path(source["benchmark_truth"]),
    )
    for seed in (123457, 123458, 123459):
        if any(row["model"] == "hopfield" and row["seed"] == seed for row in results):
            continue
        destination = directory / str(seed)
        destination.mkdir(exist_ok=True)
        config = HopfieldTrainConfig.model_validate(
            {**source["hopfield_config"], "seed": seed}
        )
        result = train_hopfield(files, destination, config)
        results.append(result)
        write_json(results_path, results)
        print("RESULT", json.dumps(result), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    if not any(row["model"] == "mil" for row in results):
        directory = args.output / "artifacts/mil"
        directory.mkdir(parents=True, exist_ok=True)
        files = mil_inputs(source, shared, directory)
        files.update(
            test=Path(source["benchmark_split"]),
            scoring_truth=Path(source["benchmark_truth"]),
        )
        result = train_mil(
            files, directory, MILTrainConfig.model_validate(source["mil_config"])
        )
        results.append(result)
        write_json(results_path, results)
        print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
