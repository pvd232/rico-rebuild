"""Build Hopfield datasets and benchmark truth from original-source measurements."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import (
    StageDraft,
    experiment,
    plan,
    replicate,
    run_artifact,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.runtime import CUDAComputeSpec

from rico.commands.prior_source import build_environment
from rico.plans.hopfield_sources import declare_hopfield_source_pipeline
from rico.repository import git_source_environment


def execute(
    root: Path,
    source_inputs: Path,
    *,
    benchmark_inputs: Mapping[str, RunArtifactDraft] | None = None,
) -> Path:
    """Assemble model inputs, reusing supplied benchmark truth without rebuilding it."""
    root = root.resolve()
    payload = json.loads((root / source_inputs).read_bytes())
    inputs = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    stages: tuple[StageDraft, ...] = declare_hopfield_source_pipeline(inputs)
    if benchmark_inputs is not None:
        if set(benchmark_inputs) != {"benchmark_split", "benchmark_truth"} or any(
            value.data_role != "benchmark" for value in benchmark_inputs.values()
        ):
            raise ValueError("Saved benchmark inputs require split and truth artifacts")
        stages = (stages[0],)
    study = experiment(
        experiment_id="model_hopfield_1703_source_rebuild",
        variants=(
            variant(
                "canonical", stages=stages, estimator=stages[0].outputs["responses"]
            ),
        ),
        replicates=(replicate(seed=0),),
    )
    source, environment = build_environment(root)
    environment = environment.model_copy(
        update={"compute": CUDAComputeSpec(model="NVIDIA L4", count=1)}
    )
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, env=environment), repository_root=root
        )
    if result.status != "succeeded":
        failure = result.latest_attempt.failure
        detail = failure.message if failure is not None else result.status
        raise RuntimeError(
            f"Hopfield input reconstruction failed: {detail}; {result.path}"
        )
    model_inputs = {
        name: run_artifact(
            result.reference,
            StageArtifactRef(stage_id="build_hopfield_dataset", artifact_name=name),
            path=f"inputs/hopfield/{name}.{extension}",
            data_role="validation",
        )
        for name, extension in (
            ("responses", "pt"),
            ("queries", "pt"),
            ("validation", "pt"),
            ("split", "json"),
            ("family", "pt"),
            ("catalog", "json"),
        )
    }
    if benchmark_inputs is not None:
        model_inputs.update(benchmark_inputs)
    else:
        for name in ("split", "truth"):
            model_inputs[f"benchmark_{name}"] = run_artifact(
                result.reference,
                StageArtifactRef(stage_id="build_benchmark_truth", artifact_name=name),
                path=f"inputs/hopfield/benchmark_{name}.npz",
                data_role="benchmark",
            )
    destination = result.path.parent / "model_inputs.json"
    destination.write_text(
        json.dumps(
            {
                name: value.model_dump(mode="json")
                for name, value in model_inputs.items()
            },
            indent=2,
        )
        + "\n"
    )
    return destination


def main() -> None:
    """Read completed source references and reconstruct the adopted Hopfield inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
