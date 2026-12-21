"""Fit consensus programs on QC-selected, non-targeting K562 cells."""

from pathlib import Path

from viper.artifact_values import ArtifactPointer, StageArtifactRef
from viper.artifacts import artifact
from viper.authoring import (
    experiment,
    replicate,
    variant,
)
from viper.roles import DataRole

from rico.commands.compute import GPU, run_study
from rico.plans.control_programs import control_program_stages
from rico.plans.model_inputs import read_references, write_references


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
    residuals, bank = control_program_stages(sources["slim_atlas"], sources["panel"])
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
    result = run_study(root, study, compute=GPU)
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
