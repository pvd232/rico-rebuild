"""Execute the selected Hopfield component plan and its independent benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper._cloud import ViperCloudDestination
from viper.authoring import plan
from viper.references import GitFileRef
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.plans.asymmetric_hopfield import declare_hopfield
from rico.plans.model_inputs import load_model_inputs
from rico.repository import git_source_environment, read_git_source
from rico.stages.hopfield.config import HopfieldTrainConfig


def execute(
    root: Path,
    experiment_id: str,
    *,
    preset: str = "expanded",
    seed: int = 123457,
    confirm: bool = True,
    training_config: HopfieldTrainConfig | None = None,
    publish_cloud: bool = False,
    model_inputs: Path = Path("configs/inputs/hopfield.json"),
) -> dict[str, object]:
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
    acquired = load_model_inputs(root / model_inputs, "hopfield")
    study, specification = declare_hopfield(
        experiment_id,
        {
            name: acquired[name]
            for name in (
                "responses",
                "queries",
                "validation",
                "family",
                "split",
                "catalog",
            )
        },
        acquired["benchmark_split"],
        acquired["benchmark_truth"],
        preset=preset,
        config=training_config,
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
        default=Path("configs/inputs/hopfield.json"),
        help="Artifact references from completed original-source reconstruction",
    )
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--preset", choices=("expanded",), default="expanded")
    parser.add_argument("--seed", type=int, default=123457)
    parser.add_argument("--candidate-only", action="store_true")
    parser.add_argument("--publish-cloud", action="store_true")
    args = parser.parse_args()
    execute(
        args.root,
        args.experiment_id,
        preset=args.preset,
        seed=args.seed,
        confirm=not args.candidate_only,
        publish_cloud=args.publish_cloud,
        model_inputs=args.model_inputs,
    )


if __name__ == "__main__":
    main()
