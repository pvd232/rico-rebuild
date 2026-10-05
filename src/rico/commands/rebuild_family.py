"""Rebuild common model Family64 from original annotation and response measurements."""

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
from rico.plans.priors.family import declare_annotation_family
from rico.repository import git_source_environment


def execute(root: Path, source_inputs: Path) -> Path:
    """Fit shared Family64 while preserving the response measurement artifacts."""
    root = root.resolve()
    inputs = json.loads((root / source_inputs).read_bytes())
    family = declare_annotation_family(
        {name: RunArtifactDraft.model_validate(value) for name, value in inputs.items()}
    )
    study = experiment(
        experiment_id="model_family_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages={"fit_main_family64": family},
                estimator=family.outputs["family"],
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
        raise RuntimeError(f"Family64 reconstruction failed: {detail}; {result.path}")
    reference = run_artifact(
        result.reference,
        StageArtifactRef(stage_id="fit_main_family64", artifact_name="family"),
        path="inputs/family/main_family64.pt",
        data_role="validation",
    )
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(
        json.dumps({"family": reference.model_dump(mode="json")}, indent=2) + "\n"
    )
    return destination


def main() -> None:
    """Read native source references and publish the shared Family64 result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
