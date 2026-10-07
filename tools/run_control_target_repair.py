"""Refit MIL's control predictor on the shared all-treated response target."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from rico.domain.mil.serialization import file_sha256, save_tensor_file
from rico.stages.mil.config import MILTrainConfig
from tools.run_full_control_ablation import prepare_shared
from tools.run_txpert_split import mil_inputs, train_mil, write_json


def reuse_dictionary(baseline_shared: Path, shared_dir: Path, population: Path) -> None:
    """Reuse fitted tensors after checking every retained population array is unchanged."""
    dictionary_path = shared_dir / "dictionary.pt"
    population_hash = file_sha256(population)
    dictionary = torch.load(
        baseline_shared / "dictionary.pt", map_location="cpu", weights_only=True
    )
    with (
        np.load(baseline_shared / "populations.npz", allow_pickle=False) as previous,
        np.load(population, allow_pickle=False) as current,
    ):
        for name in current.files:
            np.testing.assert_array_equal(current[name], previous[name])
    if dictionary_path.exists():
        retained = torch.load(dictionary_path, map_location="cpu", weights_only=True)
    else:
        retained = {}
    if retained.get("population_sha256") != population_hash:
        dictionary["population_sha256"] = population_hash
        temporary = shared_dir / "dictionary.rebound.pt"
        save_tensor_file(temporary, dictionary)
        temporary.replace(dictionary_path)
    write_json(
        shared_dir.parent.parent / "dictionary_reuse.json",
        {
            "numerical_arrays_unchanged": True,
            "removed_population_array": "control_residuals",
            "previous_population_sha256": file_sha256(
                baseline_shared / "populations.npz"
            ),
            "population_sha256": population_hash,
            "dictionary_refitted": False,
        },
    )


def main() -> None:
    """Reuse OT and main geometry, refit control conditioning, then train MIL once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    source = json.loads((args.baseline / "sources.json").read_text())
    shared_dir = args.output / "artifacts/shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    baseline_shared = args.baseline / "artifacts/shared"
    geometry = shared_dir / "geometry.pt"
    if not geometry.exists():
        payload = torch.load(
            baseline_shared / "geometry.pt", map_location="cpu", weights_only=True
        )
        payload["state"].pop("control_target", None)
        payload["state"].pop("control_frame", None)
        save_tensor_file(geometry, payload)
    for name in ("cell_pool.pt", "family.pt"):
        destination = shared_dir / name
        if not destination.exists():
            os.link(baseline_shared / name, destination)
    population = shared_dir / "populations.npz"
    if not population.exists():
        with np.load(baseline_shared / "populations.npz", allow_pickle=False) as saved:
            np.savez(
                population,
                **{
                    name: saved[name]
                    for name in saved.files
                    if name != "control_residuals"
                },
            )
    reuse_dictionary(baseline_shared, shared_dir, population)
    source["population_responses"] = str(population)
    write_json(args.output / "sources.json", source)
    write_json(
        args.output / "settings.json",
        {
            "baseline": str(args.baseline),
            "control_family_target": "shared family_target; all-treated OT responses",
            "control_clusters": "unchanged labels, targets and decoder",
            "correction": "zero",
            "hopfield": "unchanged; does not consume predicted control context",
            "seed": 123464,
            "viper_execution": False,
            "independent_replay": False,
        },
    )
    started = time.monotonic()
    shared = prepare_shared(source, args.baseline, shared_dir)
    write_json(
        args.output / "shared_inputs.json",
        {name: str(path) for name, path in shared.items()},
    )
    control_seconds = time.monotonic() - started
    directory = args.output / "artifacts/mil"
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("genept.pt", "ppi112.pt", "process.npz", "regulatory.npz"):
        destination = directory / name
        if not destination.exists():
            os.link(args.baseline / "artifacts/mil" / name, destination)
    files = mil_inputs(source, shared, directory)
    files.update(
        test=Path(source["benchmark_split"]),
        scoring_truth=Path(source["benchmark_truth"]),
    )
    result_path = args.output / "results.json"
    if not result_path.exists():
        result = train_mil(
            files, directory, MILTrainConfig.model_validate(source["mil_config"])
        )
        result["control_fit_seconds"] = control_seconds
        result["total_seconds"] = time.monotonic() - started
        write_json(result_path, [result])
        print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
