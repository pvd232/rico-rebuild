"""Execute the selected Hopfield component plan and its independent benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper._cloud import ViperCloudDestination
from viper.artifacts import StageArtifactRef
from viper.authoring import experiment, input, plan, replicate, run_artifact, variant
from viper.benchmark import RunArtifactDraft
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.plans.asymmetric_hopfield import declare_hopfield, hopfield_inputs
from rico.plans.mil import declare_evaluation_data
from rico.stages.hopfield.config import HopfieldTrainConfig


def execute(
    root: Path,
    input_dir: str,
    experiment_id: str,
    *,
    preset: str = "expanded",
    seed: int = 123457,
    confirm: bool = True,
    training_config: HopfieldTrainConfig | None = None,
    publish_cloud: bool = False,
) -> dict[str, object]:
    root = Path(root).resolve()
    source = read_source(root)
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
    truth_stage = declare_evaluation_data(
        input("source", path=f"{input_dir}/hold_truth.npz", data_role="benchmark")
    )
    publication = execution.run(
        plan(
            experiment=experiment(
                experiment_id=experiment_id + "_truth",
                variants=(
                    variant(
                        "canonical",
                        stages=(truth_stage,),
                        estimator=truth_stage.outputs["truth"],
                    ),
                ),
                replicates=(replicate(seed=seed),),
            ),
            source=source,
            env=env,
        ),
        repository_root=root,
    )
    if publication.status != "succeeded":
        raise RuntimeError("Benchmark data publication failed")

    def published(name: str) -> RunArtifactDraft:
        return run_artifact(
            publication.reference,
            StageArtifactRef(stage_id="publish_evaluation_data", artifact_name=name),
            path=f"{input_dir}/benchmark_{name}.npz",
            data_role="benchmark",
        )

    study, specification = declare_hopfield(
        experiment_id,
        hopfield_inputs(input_dir),
        published("split"),
        published("truth"),
        preset=preset,
        config=training_config,
    )
    candidate = execution.run(
        plan(experiment=study, source=source, env=env, benchmark=specification),
        repository_root=root,
    )
    if candidate.status != "succeeded":
        raise RuntimeError("Hopfield candidate failed")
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
    (root / f"{experiment_id}_result.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result), flush=True)
    if confirmation and confirmation.status != "verified":
        raise RuntimeError("Hopfield benchmark parity failed")
    return result


def verified_artifacts(root: Path, run: Path) -> tuple[dict[str, float], str]:
    import numpy as np

    from rico.domain.mil.serialization import file_sha256
    from rico.eval.metrics import pearson_delta_torch

    expected = json.loads(
        (root / "configs/hopfield_mil_family64_benchmark.json").read_text()
    )
    scores: dict[str, float] = {}
    for split, relative in (
        ("tune", "archive/exports/train_hopfield/predictions/tune_predictions.npz"),
        ("hold", "archive/exports/evaluate_hopfield/predictions/predictions.npz"),
    ):
        with np.load(run / relative) as z:
            scores[split] = float(
                pearson_delta_torch(z["prediction"], z["target"], device="cpu")
            )
    digest = file_sha256(run / "archive/exports/train_hopfield/model/model.pt")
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
    parser.add_argument("--input-dir", default="inputs/hopfield/modern_family64")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--preset", choices=("expanded",), default="expanded")
    parser.add_argument("--seed", type=int, default=123457)
    parser.add_argument("--candidate-only", action="store_true")
    parser.add_argument("--publish-cloud", action="store_true")
    args = parser.parse_args()
    execute(
        args.root,
        args.input_dir,
        args.experiment_id,
        preset=args.preset,
        seed=args.seed,
        confirm=not args.candidate_only,
        publish_cloud=args.publish_cloud,
    )


if __name__ == "__main__":
    main()
