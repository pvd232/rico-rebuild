"""Replace OT residuals with global-control differences in a direct model comparison."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.response_populations import (
    normalize_original_counts,
    read_control_expression,
)
from rico.metrics.pearson import pearson_delta_torch
from rico.stages.hopfield.config import HopfieldTrainConfig
from rico.stages.mil.config import MILTrainConfig
from tools.run_full_control_ablation import prepare_shared
from tools.run_txpert_split import (
    hopfield_inputs,
    mil_inputs,
    train_hopfield,
    train_mil,
    write_json,
)


def global_residuals(
    source: dict[str, Any], baseline: Path, means_cache: Path, output: Path
) -> dict[str, Any]:
    """Save all FIT cell differences and population responses around the QC-control mean."""
    output.mkdir(parents=True, exist_ok=True)
    candidate = {
        **source,
        "population_responses": str(output / "populations.npz"),
        "cell_residuals": str(output / "mil_cells.npy"),
    }
    if (output / "completed.json").exists():
        return candidate
    started = time.monotonic()
    with np.load(baseline / "artifacts/shared/populations.npz") as saved:
        population = {name: saved[name] for name in saved.files}
    genes = tuple(population["response_gene_ids"].astype(str).tolist())
    cell_ids = population["residual_cell_ids"].astype(str)
    with np.load(source["control_state"]) as state:
        control_ids = state["cell_ids"][state["split_labels"] == "control"].astype(str)
    with FastH5ADLoader(Path(source["slim_atlas"])) as slim:
        lookup = {str(name): row for row, name in enumerate(slim.obs_names)}
        rows = np.asarray([lookup[name] for name in control_ids], dtype=np.int64)
    control_mean = (
        read_control_expression(Path(source["slim_atlas"]), rows, genes)
        .astype(np.float64)
        .mean(0)
    )
    qc_means = []
    for row, name in enumerate(population["perturbation_labels"].astype(str)):
        with np.load(means_cache / f"{row:04d}.npz") as group:
            if str(group["perturbation"]) != name:
                raise ValueError(
                    "Cached treated means do not match the population order"
                )
            qc_means.append(group["qc_mean"])
    population["residuals"] = population["global_control_truth"].copy()
    population["control_residuals"] = (np.asarray(qc_means) - control_mean).astype(
        np.float32
    )
    population["matched_control_means"] = np.broadcast_to(
        control_mean, population["residuals"].shape
    ).copy()
    np.savez(candidate["population_responses"], **population)
    np.savez(output / "control_reference.npz", ids=control_ids, mean=control_mean)
    with FastH5ADLoader(Path(source["raw_atlas"])) as raw:
        raw_ids = raw.obs_names.astype(str)
        lookup = {name: row for row, name in enumerate(raw_ids)}
        destination = np.full(len(raw_ids), -1, dtype=np.int64)
        destination[[lookup[name] for name in cell_ids]] = np.arange(len(cell_ids))
        columns = {str(name): row for row, name in enumerate(raw.var_names)}
        selected = np.asarray([columns[name] for name in genes], dtype=np.int64)
    cells = np.lib.format.open_memmap(
        candidate["cell_residuals"],
        mode="w+",
        dtype=np.float32,
        shape=(len(cell_ids), len(genes)),
    )
    with h5py.File(source["raw_atlas"], "r") as archive:
        matrix = archive["X"]
        if not isinstance(matrix, h5py.Dataset):
            raise ValueError(
                "This quick pass expects the existing dense original Atlas"
            )
        for start in range(0, len(raw_ids), 8192):
            stop = min(start + 8192, len(raw_ids))
            positions = destination[start:stop]
            keep = positions >= 0
            if keep.any():
                values = normalize_original_counts(
                    np.asarray(matrix[start:stop], dtype=np.float32)[keep]
                )
                cells[positions[keep]] = values[:, selected] - control_mean
            print("GLOBAL_CELLS", stop, len(raw_ids), flush=True)
    cells.flush()
    write_json(
        output / "completed.json",
        {
            "controls": len(control_ids),
            "fit_cells": len(cell_ids),
            "centering": "one QC-selected global-control mean",
            "ot_used": False,
            "seconds": time.monotonic() - started,
        },
    )
    del cells
    gc.collect()
    return candidate


def reuse_control(baseline: Path, destination: Path) -> None:
    """Retain the baseline's separate control family, probabilities and zero correction."""
    destination.mkdir(parents=True, exist_ok=True)
    for name in (
        "control_family.npz",
        "control_family.json",
        "control_distribution.npz",
        "control_distribution.json",
        "control.pt",
    ):
        target = destination / name
        if not target.exists():
            os.link(baseline / "artifacts/shared" / name, target)


def main() -> None:
    """Refit both models around global-control residuals and retain the current baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--means-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    source = json.loads((args.baseline / "sources.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "settings.json",
        {
            "baseline": str(args.baseline),
            "means_cache": str(args.means_cache),
            "centering": "global QC-control mean; no OT",
            "control_program_bank": "fixed",
            "control_state_conditioning": "retained",
            "seeds": {"mil": [123464], "hopfield": [123457, 123458, 123459]},
            "verification": False,
            "viper_execution": False,
        },
    )
    source = global_residuals(
        source, args.baseline, args.means_cache, args.output / "artifacts/global"
    )
    shared_directory = args.output / "artifacts/shared"
    reuse_control(args.baseline, shared_directory)
    shared = prepare_shared(source, args.baseline, shared_directory)
    write_json(
        args.output / "shared_inputs.json",
        {name: str(path) for name, path in shared.items()},
    )
    result_path = args.output / "results.json"
    results = json.loads(result_path.read_text()) if result_path.exists() else []
    hopfield_files: dict[str, Path] | None = None
    for model, seed in (
        ("hopfield", 123457),
        ("hopfield", 123458),
        ("hopfield", 123459),
        ("mil", 123464),
    ):
        if any(row["model"] == model and row["seed"] == seed for row in results):
            continue
        directory = args.output / "artifacts" / model / str(seed)
        directory.mkdir(parents=True, exist_ok=True)
        if model == "mil":
            for name in ("genept.pt", "ppi112.pt", "process.npz", "regulatory.npz"):
                destination = directory / name
                if not destination.exists():
                    os.link(args.baseline / "artifacts/mil" / name, destination)
            files = mil_inputs(source, shared, directory)
        else:
            if hopfield_files is None:
                hopfield_files = hopfield_inputs(shared, directory)
            files = dict(hopfield_files)
        files.update(
            test=Path(source["benchmark_split"]),
            scoring_truth=Path(source["benchmark_truth"]),
        )
        started = time.monotonic()
        result = (
            train_mil(
                files, directory, MILTrainConfig.model_validate(source["mil_config"])
            )
            if model == "mil"
            else train_hopfield(
                files,
                directory,
                HopfieldTrainConfig.model_validate(
                    {**source["hopfield_config"], "seed": seed}
                ),
            )
        )
        result["seconds"] = time.monotonic() - started
        olddir = args.baseline / "artifacts" / model
        if model == "hopfield":
            olddir /= str(seed)
        for split in ("tune", "hold"):
            with (
                np.load(olddir / f"{split}_predictions.npz") as old,
                np.load(directory / f"{split}_predictions.npz") as new,
            ):
                result[split.upper() + "_original_benchmark"] = pearson_delta_torch(
                    new["prediction"], old["target"]
                )
                result["baseline_" + split.upper()] = pearson_delta_torch(
                    old["prediction"], old["target"]
                )
        results.append(result)
        write_json(result_path, results)
        print("RESULT", json.dumps(result), flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
