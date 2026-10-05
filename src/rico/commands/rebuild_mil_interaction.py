"""Fit the adopted MIL interaction coordinates from the rebuilt PPI union."""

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
from rico.plans.mil import artifact
from rico.repository import git_source_environment
from rico.stages.priors.mil_identity import interaction_identity


def execute(root: Path, source_inputs: Path) -> Path:
    """Persist FIT-fitted PPI coordinates independently of model training."""
    root = root.resolve()
    payload = json.loads((root / source_inputs).read_bytes())
    if set(payload) != {"ppi_union", "catalog", "partitions"}:
        raise ValueError("MIL interaction reconstruction input names differ")
    inputs = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    projection = stage(
        interaction_identity,
        stage_id="fit_mil_interaction_identity",
        inputs=inputs,
        outputs=StageOutputs(identity=artifact("priors/ppi112.pt", "training")),
        input_roots="download",
        reuse="verified",
    )
    study = experiment(
        experiment_id="model_mil_interaction_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages=(projection,),
                estimator=projection.outputs["identity"],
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
        raise RuntimeError(f"MIL interaction reconstruction failed: {result.path}")
    reference = run_artifact(
        result.reference,
        StageArtifactRef(
            stage_id="fit_mil_interaction_identity", artifact_name="identity"
        ),
        path="inputs/mil/ppi112.pt",
        data_role="training",
    )
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(
        json.dumps({"ppi112": reference.model_dump(mode="json")}, indent=2) + "\n"
    )
    return destination


def main() -> None:
    """Read original-source references and fit the MIL interaction tail."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
