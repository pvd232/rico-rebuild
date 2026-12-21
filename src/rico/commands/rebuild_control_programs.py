"""Fit consensus programs on QC-selected, non-targeting K562 cells."""

from pathlib import Path

from viper import execution
from viper.artifact_values import ArtifactPointer, StageArtifactRef
from viper.artifacts import artifact
from viper.authoring import experiment, plan, replicate, stage, variant
from viper.outputs import output
from viper.roles import DataRole
from viper.runtime import CUDAComputeSpec

from rico.config import ControlProgramBankConfig
from rico.plans.model_inputs import read_references, write_references
from rico.repository import git_source_environment, read_git_source
from rico.stages.control_programs import control_program_bank, control_residuals


def execute(root: Path, source_inputs: Path) -> Path:
    """Fit control programs and return their matrix and metadata references.

    The raw atlas supplies counts for the later matching step. Fitting uses
    only the normalized slim atlas and the panel selected on control cells.
    """
    root = root.resolve()
    refs = read_references(root / source_inputs)
    if set(refs) != {"raw_atlas", "slim_atlas", "panel"}:
        raise ValueError("Control fitting requires raw_atlas, slim_atlas and panel")
    sources = {key: artifact(refs[key], root=root) for key in ("slim_atlas", "panel")}
    if any(value.data_role != DataRole.TRAIN for value in sources.values()):
        raise ValueError("Control fitting requires training inputs")
    residuals = stage(
        control_residuals,
        stage_id="build_control_residuals",
        inputs=sources,
        outputs={
            "residuals": output(
                relative_path="control/residuals.npz", data_role=DataRole.TRAIN
            ),
            "metadata": output(
                relative_path="control/residuals.json", data_role=DataRole.TRAIN
            ),
        },
        input_roots="download",
        reuse="verified",
    )
    bank = stage(
        control_program_bank,
        stage_id="build_control_program_bank",
        config=ControlProgramBankConfig(),
        inputs={
            "residuals": residuals.outputs["residuals"],
            "metadata": residuals.outputs["metadata"],
            "panel": sources["panel"],
        },
        outputs={
            "control_program_bank": output(
                relative_path="control/bank.npz", data_role=DataRole.TRAIN
            ),
            "control_program_bank_metadata": output(
                relative_path="control/bank.json", data_role=DataRole.TRAIN
            ),
        },
        input_roots="download",
        reuse="verified",
    )
    study = experiment(
        experiment_id="model_control_program_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages=(residuals, bank),
                estimator=bank.outputs["control_program_bank"],
            ),
        ),
        replicates=(replicate(seed=9),),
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
        raise RuntimeError(f"Control program reconstruction failed: {result.path}")
    outputs = {"raw_atlas": refs["raw_atlas"]}
    for name in bank.spec.outputs:
        outputs[name] = ArtifactPointer(
            run=result.reference,
            artifact=StageArtifactRef(
                stage_id="build_control_program_bank", artifact_name=name
            ),
        )
    destination = result.path.parent / "source_inputs.json"
    write_references(destination, outputs)
    return destination
