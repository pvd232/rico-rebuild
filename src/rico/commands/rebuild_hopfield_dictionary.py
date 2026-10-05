"""Fit and retain the Hopfield dictionary before assembling model inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import experiment, plan, replicate, run_artifact, stage, variant
from viper.benchmark import RunArtifactDraft
from viper.outputs import StageOutputs
from viper.runtime import CUDAComputeSpec

from rico.commands.prior_source import build_environment
from rico.config import ResponseProgramBankConfig
from rico.plans.mil import artifact
from rico.repository import git_source_environment
from rico.stages.hopfield.sources import response_dictionary


def execute(root: Path, source_inputs: Path) -> Path:
    """Keep the completed numerical fit available when later assembly needs repair."""
    root = root.resolve()
    payload = json.loads((root / source_inputs).read_bytes())
    if set(payload) != {"population_responses", "partitions"}:
        raise ValueError("Hopfield dictionary requires populations and partitions")
    inputs = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    dictionary = stage(
        response_dictionary,
        stage_id="fit_hopfield_dictionary",
        config=ResponseProgramBankConfig(refit_scope="fit_only"),
        inputs=inputs,
        outputs=StageOutputs(
            dictionary=artifact("responses/dictionary.pt", "validation")
        ),
        input_roots="download",
        reuse="verified",
    )
    study = experiment(
        experiment_id="model_hopfield_dictionary_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages=(dictionary,),
                estimator=dictionary.outputs["dictionary"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
    source, env = build_environment(root)
    env = env.model_copy(
        update={"compute": CUDAComputeSpec(model="NVIDIA L4", count=1)}
    )
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, env=env), repository_root=root
        )
    if result.status != "succeeded":
        raise RuntimeError(f"Dictionary reconstruction failed: {result.path}")
    reference = run_artifact(
        result.reference,
        StageArtifactRef(
            stage_id="fit_hopfield_dictionary", artifact_name="dictionary"
        ),
        path="inputs/hopfield/dictionary.pt",
        data_role="validation",
    )
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(
        json.dumps({"dictionary": reference.model_dump(mode="json")}, indent=2) + "\n"
    )
    return destination


def main() -> None:
    """Read source references and print the independently retained dictionary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
