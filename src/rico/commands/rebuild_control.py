"""Reconstruct the separate control predictor and FIT-fitted response shifts."""

from __future__ import annotations

import argparse
from pathlib import Path

from viper import execution
from viper.artifact_values import ArtifactPointer, StageArtifactRef
from viper.authoring import experiment, plan, replicate, variant
from viper.runtime import CUDAComputeSpec

from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig
from rico.plans.model_inputs import resolve_inputs, write_references
from rico.plans.priors.control import declare_control_reconstruction
from rico.repository import git_source_environment, read_git_source


def execute(
    root: Path,
    source_inputs: Path,
    *,
    predictor: Ctrl19HoldoutConfig = Ctrl19HoldoutConfig(device="cuda"),
    experiment_id: str = "model_control_no_joung_source_rebuild",
) -> Path:
    """Fit the control predictor from annotation, physical PPI and CORUM inputs."""
    root = root.resolve()
    inputs = resolve_inputs(root / source_inputs, root=root)
    stages = declare_control_reconstruction(inputs, predictor=predictor)
    study = experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=stages[-2].outputs["control_components"],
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
        raise RuntimeError(f"Control reconstruction failed at {result.path}")
    outputs = {}
    for name, stage in (
        ("control_components", "fit_control_shifts"),
        ("direct_ridge", "fit_control_shift_baselines"),
        ("zero", "fit_control_shift_baselines"),
    ):
        outputs[name] = ArtifactPointer(
            run=result.reference,
            artifact=StageArtifactRef(stage_id=stage, artifact_name=name),
        )
    destination = result.path.parent / "source_inputs.json"
    write_references(destination, outputs)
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
