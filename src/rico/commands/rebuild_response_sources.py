"""Reconstruct model response inputs from verified original-source artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from viper import execution
from viper.artifact_values import ArtifactPointer, StageArtifactRef
from viper.artifacts import artifact
from viper.authoring import experiment, plan, replicate, variant
from viper.roles import DataRole
from viper.runtime import CUDAComputeSpec

from rico.commands.rebuild_control_programs import execute as rebuild_control_programs
from rico.config import ResponseSettings
from rico.domain.control_state import PerturbationSplitOrder
from rico.plans.model_inputs import read_references, write_references
from rico.plans.response_sources import declare_response_source_pipeline
from rico.repository import git_source_environment, read_git_source


def execute(
    root: Path,
    source_inputs: Path,
    *,
    source_artifacts: Path | None = None,
    settings: ResponseSettings = ResponseSettings(),
    partitions: Path,
    experiment_id: str = "model_response_source_rebuild",
) -> Path:
    """Run GPU projection and matching while retaining each measurement separately."""
    root = root.resolve()
    foundation = read_references(root / source_inputs)
    if source_artifacts is None:
        bank_inputs = {
            "raw_atlas": foundation["download_k562_gwps/raw_atlas"],
            "slim_atlas": foundation["build_slim_atlas/slim_atlas"],
            "panel": foundation["build_gene_panels/control_program_panel"],
        }
        request = (root / source_inputs).parent / "control_program_inputs.json"
        write_references(request, bank_inputs)
        source_artifacts = rebuild_control_programs(root, request)
    bank = read_references(root / source_artifacts)
    raw = foundation["download_k562_gwps/raw_atlas"]
    # A recovered bank contains only its matrix and metadata. A refit
    # also records the atlas used to select the training genes.
    if "raw_atlas" in bank and bank["raw_atlas"] != raw:
        raise ValueError("Control and response inputs must refer to the same raw atlas")
    selected = {
        "raw_atlas": raw,
        "slim_atlas": foundation["build_slim_atlas/slim_atlas"],
        "response_program_panel": foundation[
            "build_gene_panels/response_program_panel"
        ],
        "control_program_bank": bank["control_program_bank"],
        "control_program_bank_metadata": bank["control_program_bank_metadata"],
    }
    # The foundation also contains 33 UniProt chunks. These five files
    # are sufficient to reconstruct the observed response profiles.
    inputs = {name: artifact(ref, root=root) for name, ref in selected.items()}
    if any(value.data_role != DataRole.TRAIN for value in inputs.values()):
        raise ValueError("Projection requires training atlas, panel and program files")
    stages = declare_response_source_pipeline(
        settings=settings,
        raw_atlas=inputs["raw_atlas"],
        slim_atlas=inputs["slim_atlas"],
        response_program_panel=inputs["response_program_panel"],
        control_program_bank=inputs["control_program_bank"],
        control_program_bank_metadata=inputs["control_program_bank_metadata"],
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
        raise RuntimeError(f"Response reconstruction failed: {result.path}")
    outputs = {
        f"{stage_id}/{name}": ArtifactPointer(
            run=result.reference,
            artifact=StageArtifactRef(stage_id=stage_id, artifact_name=name),
        )
        for stage_id, producer in stages.items()
        for name in producer.spec.outputs
    }
    destination = result.path.parent / "source_inputs.json"
    write_references(destination, outputs)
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
