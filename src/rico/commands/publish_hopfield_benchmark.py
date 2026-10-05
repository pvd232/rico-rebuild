"""Execute the selected Hopfield component plan and its independent benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from viper import execution
from viper._cloud import ViperCloudDestination
from viper.authoring import plan
from viper.references import GitFileRef
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.commands.acquire_model_inputs import acquire_model_inputs, load_model_inputs
from rico.domain.mil.serialization import file_sha256
from rico.metrics.pearson import pearson_delta_torch
from rico.plans.asymmetric_hopfield import declare_hopfield
from rico.repository import git_source_environment, read_git_source
from rico.stages.hopfield.config import HopfieldTrainConfig


def execute(
    root: Path,
    sources: Path,
    experiment_id: str,
    *,
    preset: str = "expanded",
    seed: int = 123457,
    confirm: bool = True,
    training_config: HopfieldTrainConfig | None = None,
    publish_cloud: bool = False,
    model_inputs: Path | None = None,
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
    acquired = (
        load_model_inputs(root / model_inputs, "hopfield")
        if model_inputs is not None
        else acquire_model_inputs(
            root, "hopfield", experiment_id + "_inputs", sources, seed=seed
        )
    )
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
        scores, digest = verified_artifacts(root, candidate.path.parent)
        result["scores"] = scores
        result["checkpoint_file_sha256"] = digest
        result["adopted_checkpoint_exact"] = True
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


def verified_artifacts(root: Path, run: Path) -> tuple[dict[str, float], str]:
    expected = json.loads(
        (root / "configs/hopfield_mil_family64_benchmark.json").read_text()
    )
    scores: dict[str, float] = {}
    for split, relative in (
        ("tune", "artifacts/train_hopfield/predictions/tune_predictions.npz"),
        ("hold", "artifacts/evaluate_hopfield/predictions/predictions.npz"),
    ):
        with np.load(run / relative) as z:
            scores[split] = float(
                pearson_delta_torch(z["prediction"], z["target"], device="cpu")
            )
    digest = file_sha256(run / "artifacts/train_hopfield/model/model.pt")
    if (
        scores != expected["expected_scores"]
        or digest != expected["expected_checkpoint_file_sha256"]
    ):
        raise RuntimeError(
            "Native benchmark differs from the adopted checkpoint or scores"
        )
    return scores, digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--sources", type=Path, default=Path("configs/inputs/hopfield.json")
    )
    parser.add_argument(
        "--model-inputs",
        type=Path,
        help="Reuse model_inputs.json from completed acquisition",
    )
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--preset", choices=("expanded",), default="expanded")
    parser.add_argument("--seed", type=int, default=123457)
    parser.add_argument("--candidate-only", action="store_true")
    parser.add_argument("--publish-cloud", action="store_true")
    args = parser.parse_args()
    execute(
        args.root,
        args.sources,
        args.experiment_id,
        preset=args.preset,
        seed=args.seed,
        confirm=not args.candidate_only,
        publish_cloud=args.publish_cloud,
        model_inputs=args.model_inputs,
    )


if __name__ == "__main__":
    main()
