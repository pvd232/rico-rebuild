"""Execute the selected Hopfield component plan and its independent benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import get_args

from pydantic import TypeAdapter
from viper import execution
from viper._cloud import ViperCloudDestination
from viper.authoring import plan
from viper.benchmark import RunArtifactDraft
from viper.references import GitFileRef
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.plans.asymmetric_hopfield import declare_hopfield
from rico.plans.model_inputs import load_model_inputs
from rico.repository import git_source_environment, read_git_source
from rico.stages.hopfield.config import HopfieldTrainConfig, Objective


def _load_prepared_inputs(
    path: Path, names: tuple[str, ...]
) -> dict[str, RunArtifactDraft]:
    """Require all saved FIT inputs and separate benchmark split/truth references."""
    acquired = TypeAdapter(dict[str, RunArtifactDraft]).validate_json(path.read_bytes())
    if set(acquired) != set(names) | {"benchmark_split", "benchmark_truth"}:
        raise ValueError("Prepared Hopfield artifact names differ")
    for name, ref in acquired.items():
        role = "validation" if name in names else "benchmark"
        if ref.data_role != role:
            raise ValueError("Prepared Hopfield artifact role differs: " + name)
    return acquired


def execute(
    root: Path,
    experiment_id: str,
    *,
    preset: str = "expanded",
    seed: int = 123457,
    confirm: bool = True,
    training_config: HopfieldTrainConfig | None = None,
    publish_cloud: bool = False,
    model_inputs: Path,
    prepared: bool = False,
) -> dict[str, object]:
    """Train and independently confirm source-assembled or saved prepared inputs."""
    root = Path(root).resolve()
    source = read_git_source(root)
    if preset != "expanded":
        raise ValueError(
            "The published modern Family64 recipe uses the expanded preset"
        )
    training_config = training_config or HopfieldTrainConfig(
        seed=seed, training_temperature=0.075
    )
    if training_config.seed != seed:
        raise ValueError("Training seed differs from experiment seed")
    env = LocalEnvSpec(
        compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
        lockfile=GitFileRef(
            repository=source.repository, commit=source.commit, path="pyproject.toml"
        ),
        python_env=observe_python_env(),
    )
    names = (
        ("fit_data", "queries", "validation", "keys", "teacher", "calibration")
        if prepared
        else ("responses", "queries", "validation", "family", "split", "catalog")
    )
    acquired = (
        _load_prepared_inputs(root / model_inputs, names)
        if prepared
        else load_model_inputs(root / model_inputs, "hopfield")
    )
    study, specification = declare_hopfield(
        experiment_id,
        {name: acquired[name] for name in names},
        acquired["benchmark_split"],
        acquired["benchmark_truth"],
        preset=preset,
        config=training_config,
        prepared=prepared,
    )
    with git_source_environment(source):
        candidate = execution.run(
            plan(experiment=study, source=source, env=env, benchmark=specification),
            repository_root=root,
        )
    if candidate.status != "succeeded":
        raise RuntimeError("Hopfield candidate failed")
    with git_source_environment(source):
        confirmation = (
            execution.benchmark(
                root, candidate.path, root / "benchmarks" / f"{experiment_id}.spec.yaml"
            )
            if confirm
            else None
        )
    result: dict[str, object] = dict(
        candidate=str(candidate.path),
        confirmation=str(confirmation.path) if confirmation else None,
        status=confirmation.status if confirmation else candidate.status,
        independently_verified=bool(confirmation and confirmation.status == "verified"),
    )
    if publish_cloud:
        if not result["independently_verified"]:
            raise RuntimeError(
                "Cloud benchmark publication requires independent verification"
            )

        promoted = execution.promote_run_to_cloud(
            root,
            candidate.path,
            ViperCloudDestination(owner="pvd232", workspace="rico_rebuild"),
        )
        result["cloud_run"] = promoted.model_dump(mode="json")
    (candidate.path.parent / "publication.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result), flush=True)
    if confirmation and confirmation.status != "verified":
        raise RuntimeError("Hopfield benchmark parity failed")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--model-inputs",
        type=Path,
        required=True,
        help="Artifact references from completed original-source reconstruction",
    )
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--preset", choices=("expanded",), default="expanded")
    parser.add_argument("--seed", type=int, default=123457)
    parser.add_argument(
        "--objective",
        choices=get_args(Objective),
        default="calibrated",
        help="Select the FIT loss while retaining the same TUNE selection rule.",
    )
    parser.add_argument(
        "--donor-grid", choices=("standard", "restricted"), default="standard"
    )
    parser.add_argument("--candidate-only", action="store_true")
    parser.add_argument(
        "--prepared",
        action="store_true",
        help="Use saved FIT tensors, keys, teacher and calibration",
    )
    parser.add_argument("--publish-cloud", action="store_true")
    args = parser.parse_args()
    execute(
        args.root,
        args.experiment_id,
        preset=args.preset,
        seed=args.seed,
        training_config=HopfieldTrainConfig(
            seed=args.seed, objective=args.objective, donor_grid=args.donor_grid
        ),
        confirm=not args.candidate_only,
        publish_cloud=args.publish_cloud,
        model_inputs=args.model_inputs,
        prepared=args.prepared,
    )


if __name__ == "__main__":
    main()
