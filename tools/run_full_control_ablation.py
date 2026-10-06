"""Test all original controls for OT and scoring with a fixed control-program bank."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import torch

from rico.config import MatchedControlTransportConfig, ResponseProgramBankConfig
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.control_predictor import build_control_components
from rico.domain.control_programs import write_deterministic_npz
from rico.domain.control_state import PerturbationSplitOrder, _load_program_bank
from rico.domain.ctrl19_holdout import (
    Ctrl19HoldoutConfig,
    _fit_distribution_mlp,
    _load_family64,
    _mean_cluster_targets_by_perturbation,
)
from rico.domain.matched_control_residuals import (
    _pairwise_squared_distances,
    _sinkhorn_plan,
    _whiten_on_controls,
)
from rico.domain.mil.serialization import save_tensor_file
from rico.domain.response_geometry import build_response_geometry
from rico.domain.response_populations import (
    normalize_original_counts,
    population_responses,
)
from rico.metrics.pearson import pearson_delta_torch
from rico.priors.control import fit_control_family
from rico.solvers.nnls import prepare_dense_nnls, solve_dense_nnls_tensor
from rico.stages.hopfield.config import HopfieldTrainConfig
from rico.stages.hopfield.sources import response_dictionary
from rico.stages.mil.config import MILTrainConfig
from rico.stages.priors.family import fit_annotation_coordinates
from tools.run_txpert_split import (
    hopfield_inputs,
    invoke,
    mil_inputs,
    train_hopfield,
    train_mil,
    write_json,
)


def raw_expression(
    source: dict[str, Any],
    baseline: Path,
    output: Path,
    genes: tuple[str, ...],
    program_genes: tuple[str, ...],
) -> tuple[np.memmap, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize contiguous Atlas blocks once and retain the added controls' program values."""
    with np.load(source["control_state"], allow_pickle=False) as state:
        known = set(state["cell_ids"].astype(str).tolist())
    with FastH5ADLoader(Path(source["raw_atlas"])) as raw:
        ids = raw.obs_names.astype(str)
        labels = raw.read_obs_column("gene").astype(str)
        controls = np.flatnonzero(labels == "non-targeting")
        added = np.asarray(
            [row for row in controls if str(ids[row]) not in known], dtype=np.int64
        )
        columns = {str(name): row for row, name in enumerate(raw.var_names)}
        selected = np.asarray([columns[name] for name in genes], dtype=np.int64)
        projection = np.asarray(
            [columns[name] for name in program_genes], dtype=np.int64
        )
    cache = output / "normalized.npy"
    added_path = output / "added_controls.npz"
    if not (output / "normalized.complete.json").exists():
        values = np.lib.format.open_memmap(
            cache, mode="w+", dtype=np.float32, shape=(len(ids), len(genes))
        )
        added_values = np.empty((len(added), len(program_genes)), dtype=np.float32)
        with h5py.File(source["raw_atlas"], "r") as atlas:
            matrix = atlas["X"]
            if not isinstance(matrix, h5py.Dataset):
                raise ValueError(
                    "This quick pass expects the existing dense original Atlas"
                )
            for start in range(0, len(ids), 8192):
                stop = min(start + 8192, len(ids))
                normalized = normalize_original_counts(
                    np.asarray(matrix[start:stop], dtype=np.float32)
                )
                values[start:stop] = normalized[:, selected]
                within = np.flatnonzero((added >= start) & (added < stop))
                added_values[within] = normalized[added[within] - start][:, projection]
                print("NORMALIZED", stop, len(ids), flush=True)
        values.flush()
        np.savez(added_path, rows=added, values=added_values)
        write_json(
            output / "normalized.complete.json",
            {
                "cells": len(ids),
                "controls": len(controls),
                "added_controls": len(added),
            },
        )
    return np.load(cache, mmap_mode="r"), ids, labels, controls, added


@torch.no_grad()
def rebuild_transport(
    source: dict[str, Any], baseline: Path, output: Path
) -> dict[str, Any]:
    """Match all FIT/TUNE cells to all controls and persist each completed OT group."""
    output.mkdir(parents=True, exist_ok=True)
    candidate = {
        **source,
        "population_responses": str(output / "populations.npz"),
        "cell_residuals": str(output / "mil_cells.npy"),
        "benchmark_truth": str(output / "hold_truth.npz"),
    }
    if (output / "completed.json").exists():
        return candidate
    partitions = PerturbationSplitOrder.model_validate_json(
        Path(source["partitions"]).read_bytes()
    )
    with np.load(
        baseline / "artifacts/shared/populations.npz", allow_pickle=False
    ) as archive:
        original = {name: archive[name] for name in archive.files}
    genes = tuple(original["response_gene_ids"].astype(str).tolist())
    bank = _load_program_bank(
        Path(source["program_bank"]), Path(source["program_metadata"])
    )
    expression, ids, labels, controls, added = raw_expression(
        source, baseline, output, genes, bank.gene_ids
    )
    with np.load(source["control_state"], allow_pickle=False) as state:
        known = dict(
            zip(
                state["cell_ids"].astype(str).tolist(),
                state["coefficients"],
                strict=True,
            )
        )
    for path in sorted((baseline / "artifacts/transport/projections").glob("*.npz")):
        with np.load(path, allow_pickle=False) as saved:
            known.update(
                zip(
                    saved["cell_ids"].astype(str).tolist(),
                    saved["coefficients"],
                    strict=True,
                )
            )
    with np.load(output / "added_controls.npz", allow_pickle=False) as saved:
        kernel = prepare_dense_nnls(bank.programs, device="cuda")
        projected = solve_dense_nnls_tensor(
            torch.as_tensor(saved["values"], device="cuda"),
            kernel,
            max_iterations=1500,
            tolerance=1e-5,
        )
        known.update(
            zip(ids[added].tolist(), projected.coefficients.cpu().numpy(), strict=True)
        )
    control_values = np.asarray(expression[controls])
    control_tensor = torch.as_tensor(control_values, device="cuda")
    control_mean = control_values.astype(np.float64).mean(0)
    states = np.asarray([known[str(cell)] for cell in ids[controls]])
    whitened_controls = _whiten_on_controls(
        states, np.ones(len(states), dtype=bool), ridge=1e-4
    )
    wc = torch.as_tensor(whitened_controls, device="cuda")
    names = partitions.fit + partitions.tune
    group_rows = [np.flatnonzero(labels == name) for name in names]
    fit_count = sum(len(rows) for rows in group_rows[: len(partitions.fit)])
    cell_path = Path(candidate["cell_residuals"])
    cells = np.lib.format.open_memmap(
        cell_path,
        mode="r+" if cell_path.exists() else "w+",
        dtype=np.float32,
        shape=(fit_count, len(genes)),
    )
    offset = 0
    means, qc_means, anchors = [], [], []
    with np.load(source["control_state"], allow_pickle=False) as state:
        qc_ids = set(state["cell_ids"].astype(str).tolist())
    started = time.monotonic()
    for number, (name, rows) in enumerate(zip(names, group_rows, strict=True)):
        saved = output / "groups" / f"{number:04d}.npz"
        saved.parent.mkdir(exist_ok=True)
        if saved.exists():
            with np.load(saved, allow_pickle=False) as group:
                means.append(group["mean"])
                qc_means.append(group["qc_mean"])
                anchors.append(group["anchor"])
        else:
            treated = np.asarray([known[str(cell)] for cell in ids[rows]])
            joined = np.concatenate((states, treated))
            whitened = _whiten_on_controls(
                joined, np.arange(len(joined)) < len(states), ridge=1e-4
            )
            wf = torch.as_tensor(whitened[len(states) :], device="cuda")
            cost = _pairwise_squared_distances(wf, wc) / float(bank.programs.shape[1])
            plan = _sinkhorn_plan(
                cost,
                torch.full((len(rows),), 1.0 / len(rows), device="cuda"),
                torch.full((len(states),), 1.0 / len(states), device="cuda"),
                MatchedControlTransportConfig(),
            ).plan
            weights = plan / plan.sum(1, keepdim=True).clamp_min(1e-30)
            local = weights @ control_tensor
            values = np.asarray(expression[rows])
            mean = values.astype(np.float64).mean(0)
            qc = np.asarray([str(cell) in qc_ids for cell in ids[rows]], dtype=bool)
            qc_mean = values[qc].astype(np.float64).mean(0)
            anchor = (weights.mean(0) @ control_tensor).cpu().numpy()
            if number < len(partitions.fit):
                cells[offset : offset + len(rows)] = (
                    (torch.as_tensor(values, device="cuda") - local).cpu().numpy()
                )
                cells.flush()
            np.savez(
                saved, perturbation=name, mean=mean, qc_mean=qc_mean, anchor=anchor
            )
            means.append(mean)
            qc_means.append(qc_mean)
            anchors.append(anchor)
        if number < len(partitions.fit):
            offset += len(rows)
        if number % 100 == 0:
            print(
                "OT",
                number + 1,
                len(names),
                round(time.monotonic() - started, 1),
                flush=True,
            )
    cells.flush()
    result = {
        **original,
        **population_responses(
            np.asarray(means), np.asarray(qc_means), np.asarray(anchors), control_mean
        ),
        "matched_control_means": np.asarray(anchors),
    }
    np.savez(candidate["population_responses"], **cast(dict[str, Any], result))
    with np.load(source["benchmark_truth"], allow_pickle=False) as archive:
        hold = {name: archive[name] for name in archive.files}
    hold["historical"] = (
        np.asarray(
            [
                np.asarray(expression[np.flatnonzero(labels == name)])
                .astype(np.float64)
                .mean(0)
                for name in partitions.hold
            ]
        )
        - control_mean
    ).astype(np.float32)
    np.savez(candidate["benchmark_truth"], **hold)
    np.savez(output / "control_reference.npz", mean=control_mean, ids=ids[controls])
    write_json(
        output / "completed.json",
        {
            "controls": len(controls),
            "added_controls": len(added),
            "treated_cells": sum(len(rows) for rows in group_rows),
            "seconds": time.monotonic() - started,
            "control_program_bank_refitted": False,
            "control_predictor_treated_population": "unchanged QC-selected FIT/TUNE cells",
        },
    )
    del expression, cells
    (output / "normalized.npy").unlink()
    gc.collect()
    torch.cuda.empty_cache()
    return candidate


def prepare_shared(
    source: dict[str, Any], baseline: Path, output: Path
) -> dict[str, Path]:
    """Refit changed response frames and reuse unchanged treated-cell cluster targets."""
    output.mkdir(parents=True, exist_ok=True)
    partitions = PerturbationSplitOrder.model_validate_json(
        Path(source["partitions"]).read_bytes()
    )
    partition = output / "query_partition.json"
    write_json(partition, partitions.model_dump(mode="json"))
    population = Path(source["population_responses"])
    geometry, pool = output / "geometry.pt", output / "cell_pool.pt"
    if not geometry.exists():
        fitted = build_response_geometry(
            population, Path(source["cell_residuals"]), partitions, device="cuda"
        )
        save_tensor_file(
            geometry,
            {
                "state": fitted.state,
                "gene_ids": fitted.gene_ids,
                "perturbations": fitted.perturbations,
            },
        )
        save_tensor_file(
            pool,
            {
                "values": fitted.cell_values,
                "offsets": fitted.cell_offsets,
                "farthest": fitted.farthest,
            },
        )
        del fitted
        gc.collect()
        torch.cuda.empty_cache()
    family = output / "family.pt"
    if not family.exists():
        save_tensor_file(
            family,
            fit_annotation_coordinates(
                memberships=Path(source["memberships"]),
                annotation_metadata=Path(source["annotation_metadata"]),
                catalog_path=Path(source["catalog"]),
                geometry=geometry,
                partitions=partitions,
                device="cuda",
            ),
        )
    control_family = output / "control_family.npz"
    if not control_family.exists():
        arrays, receipt = fit_control_family(
            catalog_path=Path(source["catalog"]),
            main_family=family,
            geometry=geometry,
            partitions=partitions,
            priors={
                name: Path(value) for name, value in source["control_priors"].items()
            },
            device="cuda",
        )
        write_deterministic_npz(control_family, **arrays)
        write_json(output / "control_family.json", receipt)
    distribution = output / "control_distribution.npz"
    if not distribution.exists():
        with np.load(
            baseline / "artifacts/shared/control_distribution.npz", allow_pickle=False
        ) as archive:
            arrays = {name: archive[name] for name in archive.files}
        with np.load(source["control_state"], allow_pickle=False) as state:
            labels = state["perturbation_labels"].astype(str)
            split = state["split_labels"].astype(str)
        targets = [
            _mean_cluster_targets_by_perturbation(
                arrays["cell_cluster_target_" + split_name],
                labels[split == split_name],
                getattr(partitions, split_name),
            )
            for split_name in ("fit", "tune")
        ]
        features = _load_family64(
            control_family, partitions.fit, partitions.tune, partitions.hold
        )
        probabilities, weights, epoch, tune = _fit_distribution_mlp(
            features,
            targets[0],
            targets[1],
            Ctrl19HoldoutConfig(device="cuda", refit_scope="fit_only"),
        )
        arrays.update(weights)
        for split_name in ("fit", "tune", "hold"):
            arrays["cluster_probability_" + split_name] = probabilities[split_name]
        arrays["ctrl19_hold"] = probabilities["hold"] @ arrays["cluster_decoder"]
        write_deterministic_npz(distribution, **arrays)
        write_json(
            output / "control_distribution.json",
            {
                "selected_epoch": epoch,
                "selected_tune_kl": tune,
                "treated_clusters": "reused unchanged baseline targets and decoder",
            },
        )
    control = output / "control.pt"
    if not control.exists():
        fitted_control = build_control_components(
            family=control_family,
            distribution=distribution,
            populations=population,
            partitions=partitions,
            device="cuda",
        )
        for name in ("shift", "hopfield_shift"):
            shifts = cast(dict[str, torch.Tensor], fitted_control[name])
            fitted_control[name] = {
                split_name: torch.zeros_like(value)
                for split_name, value in shifts.items()
            }
        fitted_control["correction_method"] = "zero"
        save_tensor_file(control, fitted_control)
    dictionary = output / "dictionary.pt"
    invoke(
        response_dictionary,
        {"partitions": partition, "population_responses": population},
        {"dictionary": dictionary},
        ResponseProgramBankConfig(refit_scope="fit_only"),
    )
    return {
        "partitions": partition,
        "population_responses": population,
        "response_geometry": geometry,
        "cell_pool": pool,
        "catalog": Path(source["catalog"]),
        "family": family,
        "control_components": control,
        "dictionary": dictionary,
    }


def main() -> None:
    """Run one seed per model directly and keep the adopted pointers unchanged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    source = json.loads((args.baseline / "sources.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "settings.json",
        {
            "baseline": str(args.baseline),
            "control_program_bank": "fixed",
            "control_reference": "all original non-targeting cells",
            "seeds": {"mil": 123464, "hopfield": 123457},
            "verification": False,
            "viper_execution": False,
        },
    )
    source = rebuild_transport(
        source, args.baseline, args.output / "artifacts/transport"
    )
    shared = prepare_shared(source, args.baseline, args.output / "artifacts/shared")
    write_json(
        args.output / "shared_inputs.json",
        {name: str(path) for name, path in shared.items()},
    )
    result_path = args.output / "results.json"
    results = json.loads(result_path.read_text()) if result_path.exists() else []
    for model in ("hopfield", "mil"):
        if any(row["model"] == model for row in results):
            continue
        directory = args.output / "artifacts" / model
        directory.mkdir(parents=True, exist_ok=True)
        if model == "mil":
            for name in ("genept.pt", "ppi112.pt", "process.npz", "regulatory.npz"):
                destination = directory / name
                if not destination.exists():
                    os.link(args.baseline / "artifacts/mil" / name, destination)
            files = mil_inputs(source, shared, directory)
        else:
            files = hopfield_inputs(shared, directory)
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
                HopfieldTrainConfig.model_validate(source["hopfield_config"]),
            )
        )
        result["seconds"] = time.monotonic() - started
        for split_name in ("tune", "hold"):
            baseline_dir = args.baseline / "artifacts" / model
            if model == "hopfield":
                baseline_dir /= "123457"
            with (
                np.load(
                    baseline_dir / f"{split_name}_predictions.npz", allow_pickle=False
                ) as previous,
                np.load(
                    directory / f"{split_name}_predictions.npz", allow_pickle=False
                ) as current,
            ):
                result[
                    "baseline_" + split_name.upper() + "_same_full_control_truth"
                ] = pearson_delta_torch(previous["prediction"], current["target"])
        results.append(result)
        write_json(result_path, results)
        print("RESULT", json.dumps(result), flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
