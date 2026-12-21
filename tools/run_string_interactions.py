"""Compare STRING and provider-union interaction features at 112 and 128 coordinates."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import save_tensor_file
from rico.priors.mil_identity import fit_interaction_identity
from rico.priors.string import string_matrix
from rico.stages.mil.config import MILTrainConfig
from tools.run_txpert_split import mil_inputs, train_mil, write_json


def main() -> None:
    """Train three MIL comparisons while keeping repaired control conditioning fixed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    source = json.loads((args.baseline / "sources.json").read_text())
    shared = {
        name: Path(path)
        for name, path in json.loads(
            (args.baseline / "shared_inputs.json").read_text()
        ).items()
    }
    partitions = PerturbationSplitOrder.model_validate_json(
        shared["partitions"].read_bytes()
    )
    graph = string_matrix(
        args.downloads / "9606.protein.aliases.v12.0.txt.gz",
        args.downloads / "9606.protein.links.v12.0.txt.gz",
        shared["catalog"],
        partitions,
        args.output / "graph" / "string.npz",
        args.output / "graph" / "string.json",
    )
    results_path = args.output / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    write_json(args.output / "sources.json", source)
    write_json(
        args.output / "settings.json",
        {
            "baseline": str(args.baseline),
            "changed": "MIL interaction source and/or PCA width",
            "fixed": "all-treated OT, main Family64, control predictor, biological graph sources, training settings and evaluation truth",
            "seed": 123464,
            "viper_execution": False,
            "independent_replay": False,
            "trials": ["string112", "union128", "string128"],
        },
    )
    for name, prior, width in (
        ("string112", graph, 112),
        ("union128", Path(source["ppi_union"]), 128),
        ("string128", graph, 128),
    ):
        if any(row["trial"] == name for row in results):
            continue
        directory = args.output / "artifacts" / name
        directory.mkdir(parents=True, exist_ok=True)
        for reused in ("genept.pt", "process.npz", "regulatory.npz"):
            destination = directory / reused
            if not destination.exists():
                os.link(args.baseline / "artifacts/mil" / reused, destination)
        identity = directory / "ppi112.pt"
        if not identity.exists():
            save_tensor_file(
                identity,
                fit_interaction_identity(
                    prior, shared["catalog"], partitions, device="cuda", width=width
                ),
            )
        files = mil_inputs(source, shared, directory)
        files.update(
            test=Path(source["benchmark_split"]),
            scoring_truth=Path(source["benchmark_truth"]),
        )
        started = time.monotonic()
        result = train_mil(
            files, directory, MILTrainConfig.model_validate(source["mil_config"])
        )
        result.update(
            trial=name,
            interaction_width=width,
            training_seconds=time.monotonic() - started,
        )
        results.append(result)
        write_json(results_path, results)
        print("RESULT", json.dumps(result), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
