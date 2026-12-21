"""Assemble complete MIL inputs from independently retained source builds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper.artifact_values import ArtifactPointer, StageArtifactRef
from viper.authoring import experiment, plan, replicate, variant
from viper.roles import DataRole
from viper.runtime import CUDAComputeSpec

from rico.plans.mil_sources import SOURCE_FILES, declare_mil_source_pipeline
from rico.plans.model_inputs import DATASET_FILES, resolve_inputs
from rico.repository import git_source_environment, read_git_source


def execute(
    root: Path, source_inputs: Path, *, benchmark_inputs: Path | None = None
) -> Path:
    """Reuse completed measurements and publish model references with their actual output roles."""
    root = root.resolve()
    inputs = resolve_inputs(root / source_inputs, root=root)
    if benchmark_inputs is not None:
        if set(inputs) != SOURCE_FILES:
            raise ValueError("Separate MIL sources must contain only the model inputs")
        inputs.update(
            resolve_inputs(
                root / benchmark_inputs,
                root=root,
                expected={"benchmark_split", "benchmark_truth"},
            )
        )
    if set(inputs) != SOURCE_FILES | {"benchmark_split", "benchmark_truth"}:
        raise ValueError(
            "MIL reconstruction requires source builds and independent benchmark truth"
        )
    if any(
        inputs[k].data_role != DataRole.BENCHMARK
        for k in ("benchmark_split", "benchmark_truth")
    ):
        raise ValueError("Expected independent benchmark split and truth artifacts")
    assembly = declare_mil_source_pipeline(
        {name: inputs[name] for name in SOURCE_FILES}
    )
    study = experiment(
        experiment_id="model_mil_1703_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages=(assembly,),
                estimator=assembly.outputs["response_data"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
    source = read_git_source(root)
    with git_source_environment(source):
        result = execution.run(
            plan(
                experiment=study,
                source=source,
                compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
            ),
            root=root,
        )
    if result.status != "succeeded":
        raise RuntimeError(f"Input reconstruction failed: {result.path}")
    model_inputs = {
        name: ArtifactPointer(
            run=result.reference,
            artifact=StageArtifactRef(stage_id="build_mil_dataset", artifact_name=name),
        )
        for name in DATASET_FILES["mil"]
    }
    model_inputs.update(
        {name: inputs[name].pointer for name in ("benchmark_split", "benchmark_truth")}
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
    """Read completed source references and print the assembled MIL model inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    parser.add_argument(
        "--benchmark-inputs",
        type=Path,
        help="Separate VIPER pointers for the independent benchmark split and truth.",
    )
    args = parser.parse_args()
    print(
        execute(args.root, args.source_inputs, benchmark_inputs=args.benchmark_inputs)
    )


if __name__ == "__main__":
    main()
