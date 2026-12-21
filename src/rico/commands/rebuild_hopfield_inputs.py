"""Build Hopfield datasets and benchmark truth from original-source measurements."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

from viper.artifact_values import Artifact, ArtifactPointer, StageArtifactRef
from viper.authoring import (
    StageDraft,
    experiment,
    replicate,
    variant,
)
from viper.roles import DataRole

from rico.commands.compute import GPU, run_study
from rico.plans.hopfield_sources import declare_hopfield_source_pipeline
from rico.plans.model_inputs import DATASET_FILES, resolve_inputs, write_references


def execute(
    root: Path,
    source_inputs: Path,
    *,
    benchmark_inputs: Mapping[str, Artifact] | None = None,
) -> Path:
    """Assemble model inputs, reusing supplied benchmark truth without rebuilding it."""
    root = root.resolve()
    inputs = resolve_inputs(root / source_inputs, root=root)
    if benchmark_inputs is None and "benchmark_split" in inputs:
        benchmark_inputs = {
            key: inputs.pop(key) for key in ("benchmark_split", "benchmark_truth")
        }
    if benchmark_inputs is not None:
        if set(benchmark_inputs) != {"benchmark_split", "benchmark_truth"} or any(
            value.data_role != DataRole.BENCHMARK for value in benchmark_inputs.values()
        ):
            raise ValueError("Saved benchmark inputs require split and truth artifacts")
    stages: tuple[StageDraft, ...] = declare_hopfield_source_pipeline(
        inputs, rebuild_truth=benchmark_inputs is None
    )
    study = experiment(
        experiment_id="model_hopfield_1703_source_rebuild",
        variants=(
            variant(
                "canonical", stages=stages, estimator=stages[0].outputs["responses"]
            ),
        ),
        replicates=(replicate(seed=0),),
    )
    result = run_study(root, study, compute=GPU)
    model_inputs = {
        name: ArtifactPointer(
            run=result.reference,
            artifact=StageArtifactRef(
                stage_id="build_hopfield_dataset", artifact_name=name
            ),
        )
        for name in DATASET_FILES["hopfield"]
    }
    if benchmark_inputs is not None:
        model_inputs.update(
            {name: value.pointer for name, value in benchmark_inputs.items()}
        )
    else:
        for name in ("split", "truth"):
            model_inputs[f"benchmark_{name}"] = ArtifactPointer(
                run=result.reference,
                artifact=StageArtifactRef(
                    stage_id="build_benchmark_truth", artifact_name=name
                ),
            )
    destination = result.path.parent / "model_inputs.json"
    write_references(destination, model_inputs)
    return destination


def main() -> None:
    """Read completed source references and reconstruct the adopted Hopfield inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    parser.add_argument(
        "--benchmark-inputs",
        type=Path,
        help="Reuse the independent benchmark split and truth instead of loading the atlases.",
    )
    args = parser.parse_args()
    benchmark = None
    if args.benchmark_inputs is not None:
        benchmark = resolve_inputs(
            args.root / args.benchmark_inputs,
            root=args.root,
            expected={"benchmark_split", "benchmark_truth"},
        )
    print(execute(args.root, args.source_inputs, benchmark_inputs=benchmark))


if __name__ == "__main__":
    main()
