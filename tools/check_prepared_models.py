"""Run a development check from a saved control comparison on the current GPU.

The prepared response tensors already contain the fitted annotation coordinates
and matched controls. This command tests model training and checkpoint scoring.
It cannot test the original downloads or the fits that produced those inputs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rico.commands.model_pipeline import TrainingStudy, training_settings
from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.stages.hopfield.config import HopfieldTrainConfig
from rico.stages.mil.config import MILTrainConfig
from tools.run_txpert_split import (
    prepare_hopfield_training,
    train_hopfield,
    train_mil,
    write_json,
)


def hopfield_files(
    prepared: Path, tune: Path, output: Path, config: HopfieldTrainConfig
) -> dict[str, Path]:
    """Bind cached FIT responses and query coordinates to their original TUNE rows."""
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    files = {name: prepared / f"{name}.pt" for name in ("fit_data", "queries")}
    for path in files.values():
        key = f"sensitivity/{prepared.name}/{path.name}"
        if file_sha256(path) != manifest["source_sha256"][key]:
            raise ValueError(f"Control comparison input changed: {path.name}")
    queries = load_tensor_file(files["queries"], device="cpu")
    partitions = json.loads(Path("configs/inputs/model_partition.json").read_bytes())
    for split in ("fit", "tune", "hold"):
        np.testing.assert_array_equal(queries[f"ids_{split}"], partitions[split])
    files["validation"] = output / "validation.pt"
    with np.load(tune, allow_pickle=False) as truth:
        np.testing.assert_array_equal(truth["perts"].astype(str), queries["ids_tune"])
        save_tensor_file(
            files["validation"],
            dict(ids=queries["ids_tune"], truth=torch.from_numpy(truth["historical"])),
        )
    return prepare_hopfield_training(files, output, config)


def main() -> None:
    """Refit the first paper seed for each requested model, or all three seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared",
        type=Path,
        required=True,
        help="Control comparison directory containing manifest.json",
    )
    parser.add_argument(
        "--targets",
        type=Path,
        required=True,
        help="Directory containing TUNE truth and the HOLD split and truth",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for development checkpoints and scores",
    )
    parser.add_argument("--model", choices=("mil", "hopfield"), required=True)
    parser.add_argument("--all-seeds", action="store_true")
    args = parser.parse_args()
    prepared, targets, output = args.prepared, args.targets, args.output
    study = TrainingStudy.model_validate_json(
        Path("configs/studies/paper.json").read_bytes(), extra="forbid"
    )
    _, configs = training_settings(Path.cwd(), args.model, study)
    if not args.all_seeds:
        configs = configs[:1]
    manifest = prepared / "manifest.json"
    tune = targets / "tune_truth.npz"
    if (
        file_sha256(tune)
        != json.loads(manifest.read_bytes())["files"]["tune_truth"]["sha256"]
    ):
        raise ValueError("TUNE truth differs from the control comparison")
    # Each fit helper can reuse existing files. Isolate checks from earlier weights.
    output.mkdir(parents=True, exist_ok=False)
    first = configs[0]
    if isinstance(first, HopfieldTrainConfig):
        files = hopfield_files(prepared, tune, output, first)
    else:
        files = {
            name: prepared / f"{name}.pt"
            for name in ("response_data", "dependency", "cell_pool")
        }
        files.update(manifest=manifest, tune_truth=tune)
    files.update(
        test=targets / "benchmark_split.npz",
        scoring_truth=targets / "benchmark_truth.npz",
    )
    write_json(
        output / "inputs.json",
        {
            "prepared": prepared.name,
            "manifest_sha256": file_sha256(manifest),
            "settings": [cfg.model_dump(mode="json") for cfg in configs],
        },
    )
    for config in configs:
        directory = output / str(config.seed)
        directory.mkdir()
        if isinstance(config, MILTrainConfig):
            score = train_mil(files, directory, config)
        else:
            score = train_hopfield(files, directory, config)
        write_json(directory / "score.json", score)
        print(json.dumps(score), flush=True)


if __name__ == "__main__":
    main()
