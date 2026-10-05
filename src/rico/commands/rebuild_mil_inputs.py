"""Assemble complete MIL inputs from independently retained source builds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import experiment, plan, replicate, run_artifact, variant
from viper.benchmark import RunArtifactDraft
from viper.runtime import CUDAComputeSpec

from rico.commands.prior_source import build_environment
from rico.plans.mil_sources import SOURCE_FILES, declare_mil_source_pipeline
from rico.plans.model_inputs import DATASET_FILES
from rico.repository import git_source_environment


def execute(root: Path, source_inputs: Path) -> Path:
    """Reuse completed measurements and publish model references with their actual output roles."""
    root = root.resolve()
    payload = json.loads((root / source_inputs).read_bytes())
    inputs = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    if set(inputs) != SOURCE_FILES | {"benchmark_split", "benchmark_truth"}:
        raise ValueError(
            "MIL reconstruction requires source builds and independent benchmark truth"
        )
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
    source, environment = build_environment(root)
    environment = environment.model_copy(
        update={"compute": CUDAComputeSpec(model="NVIDIA L4", count=1)}
    )
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, env=environment), repository_root=root
        )
    if result.status != "succeeded":
        raise RuntimeError(f"MIL input reconstruction failed: {result.path}")
    model_inputs = {
        name: run_artifact(
            result.reference,
            StageArtifactRef(stage_id="build_mil_dataset", artifact_name=name),
            path=f"inputs/mil/{filename}",
            data_role="validation",
        )
        for name, (filename, _) in DATASET_FILES["mil"].items()
        if name != "hold_truth"
    }
    model_inputs.update(
        {name: inputs[name] for name in ("benchmark_split", "benchmark_truth")}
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
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
