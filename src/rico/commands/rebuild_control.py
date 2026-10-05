"""Reconstruct the separate control predictor and FIT-fitted response shifts."""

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
from rico.plans.priors.control import declare_control_reconstruction
from rico.repository import git_source_environment


def execute(root: Path, source_inputs: Path) -> Path:
    """Fit the control predictor from annotation, physical PPI and CORUM inputs."""
    root = root.resolve()
    payload = json.loads((root / source_inputs).read_bytes())
    inputs = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    stages = declare_control_reconstruction(
        {
            **{
                name: item
                for name, item in inputs.items()
                if not name.startswith("annotation/")
            },
        },
        {
            name.removeprefix("annotation/"): item
            for name, item in inputs.items()
            if name.startswith("annotation/")
        },
    )
    study = experiment(
        experiment_id="model_control_no_joung_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=stages[-2].outputs["control_components"],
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
        raise RuntimeError(f"Control reconstruction failed: {detail}; {result.path}")
    reference = run_artifact(
        result.reference,
        StageArtifactRef(
            stage_id="fit_control_shifts", artifact_name="control_components"
        ),
        path="inputs/control/components.pt",
        data_role="validation",
    )
    references = {"control_components": reference.model_dump(mode="json")}
    for name in ("direct_ridge", "zero"):
        references[name] = run_artifact(
            result.reference,
            StageArtifactRef(
                stage_id="fit_control_shift_baselines", artifact_name=name
            ),
            path=f"inputs/control/{name}.pt",
            data_role="validation",
        ).model_dump(mode="json")
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(json.dumps(references, indent=2) + "\n")
    return destination


def main() -> None:
    """Read completed numerical and prior references and run the control fits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
