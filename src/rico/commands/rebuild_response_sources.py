"""Reconstruct model response inputs from verified original-source artifacts."""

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
from rico.commands.rebuild_control_programs import execute as rebuild_control_programs
from rico.domain.control_state import PerturbationSplitOrder
from rico.plans.response_sources import declare_response_source_pipeline
from rico.repository import git_source_environment


def execute(
    root: Path,
    *,
    source_inputs: Path,
    source_artifacts: Path | None = None,
    partitions: Path,
    experiment_id: str = "model_response_source_rebuild",
) -> Path:
    """Run GPU projection and matching while retaining each measurement separately."""
    root = root.resolve()
    foundation = json.loads((root / source_inputs).read_bytes())
    if source_artifacts is None:
        bank_inputs = {
            "raw_atlas": foundation["download_k562_gwps/raw_atlas"],
            "slim_atlas": foundation["build_slim_atlas/slim_atlas"],
            "panel": foundation["build_gene_panels/control_program_panel"],
        }
        request = (root / source_inputs).parent / "control_program_inputs.json"
        request.write_text(json.dumps(bank_inputs, indent=2) + "\n")
        source_artifacts = rebuild_control_programs(root, request)
    bank = json.loads((root / source_artifacts).read_bytes())
    stages = declare_response_source_pipeline(
        raw_atlas=RunArtifactDraft.model_validate(bank["raw_atlas"]),
        slim_atlas=RunArtifactDraft.model_validate(
            foundation["build_slim_atlas/slim_atlas"]
        ),
        response_program_panel=RunArtifactDraft.model_validate(
            foundation["build_gene_panels/response_program_panel"]
        ),
        control_program_bank=RunArtifactDraft.model_validate(
            bank["control_program_bank"]
        ),
        control_program_bank_metadata=RunArtifactDraft.model_validate(
            bank["control_program_bank_metadata"]
        ),
        partitions=PerturbationSplitOrder.model_validate_json(
            (root / partitions).read_bytes()
        ),
    )
    study = experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=stages["build_response_populations"].outputs[
                    "population_responses"
                ],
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
        raise RuntimeError(f"Response reconstruction failed: {detail}; {result.path}")
    outputs = {}
    for stage_id, producer in stages.items():
        for name, specification in producer.spec.outputs.items():
            outputs[f"{stage_id}/{name}"] = run_artifact(
                result.reference,
                StageArtifactRef(stage_id=stage_id, artifact_name=name),
                path=f"inputs/response_sources/{stage_id}/{specification.path}",
                data_role=specification.data_role,
            ).model_dump(mode="json")
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(json.dumps(outputs, indent=2) + "\n")
    return destination


def main() -> None:
    """Execute the declared response reconstruction on the designated GPU host."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    parser.add_argument(
        "--source-artifacts",
        type=Path,
        help="Reuse a saved bank; omission builds it from the foundation outputs",
    )
    parser.add_argument(
        "--partitions", type=Path, default=Path("configs/inputs/model_partition.json")
    )
    parser.add_argument("--experiment-id", default="model_response_source_rebuild")
    args = parser.parse_args()
    print(
        execute(
            args.root,
            source_inputs=args.source_inputs,
            source_artifacts=args.source_artifacts,
            partitions=args.partitions,
            experiment_id=args.experiment_id,
        )
    )


if __name__ == "__main__":
    main()
