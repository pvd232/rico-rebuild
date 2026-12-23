"""Freeze and resume one VIPER reconstruction for the requested models."""

import json
from pathlib import Path

from viper import execution, runs
from viper.artifact_values import ArtifactPointer, StageArtifactRef
from viper.authoring import freeze_run_plan, plan
from viper.execution.errors import RunAdmissionError
from viper.references import PlanFile, RunFile
from viper.repository import read_source
from viper.storage import workflow

from rico.commands import recover_model_sources
from rico.commands.compute import GPU
from rico.files import write_json_atomic
from rico.hashing import sha256_file
from rico.plans.model_inputs import DATASET_FILES, ModelName, write_references
from rico.plans.reconstruction import (
    ReconstructionConfig,
    archive_groups,
    declare_reconstruction,
)


def bind_reconstruction(
    root: Path,
    directory: Path,
    refit_control_programs: bool,
    settings: ReconstructionConfig = ReconstructionConfig(),
    models: tuple[ModelName, ...] = ("mil", "hopfield"),
) -> None:
    """Prevent a resumed build from mixing source revisions or control banks."""
    configuration = {
        str(path.relative_to(root)): json.loads(path.read_bytes())
        for path in sorted((root / "configs").rglob("*.json"))
    }
    configuration["models"] = list(models)
    configuration["refit_control_programs"] = refit_control_programs
    configuration["reconstruction"] = settings.model_dump(mode="json")
    configuration["source_commit"] = read_source(root).commit
    configuration["uv_lock_sha256"] = sha256_file(root / "uv.lock")
    bound = directory / "configuration.json"
    if not bound.exists() and (
        (directory / "plan.json").exists() or any(directory.glob("*/outputs.json"))
    ):
        raise ValueError(
            "Missing configuration for saved reconstruction. Use a new run ID"
        )
    if bound.exists() and json.loads(bound.read_bytes()) != configuration:
        raise ValueError("Reconstruction settings changed; use a new run ID")
    write_json_atomic(bound, configuration)


def execute_plan(root: Path, reference: PlanFile, *, resume: bool) -> RunFile:
    """Let VIPER verify earlier attempts and recover stages of this exact plan."""
    path = root / reference.stored_at.path
    if sha256_file(path) != reference.sha256:
        raise ValueError("Saved reconstruction plan changed")
    if resume:
        try:
            return execution.retry(path, root=root).reference
        except RunAdmissionError as error:
            if error.reason == "successful_history":
                return runs.resolve(path.with_name("resolved.yaml"), root=root)
            if error.reason != "no_history":
                raise
    return execution.run(path, root=root).reference


def dataset_references(
    reference: RunFile,
    model: ModelName,
    *,
    benchmark: dict[str, ArtifactPointer] | None = None,
) -> dict[str, ArtifactPointer]:
    """Retain the producer of each dataset file and each independently measured HOLD artifact."""
    outputs = {
        name: StageArtifactRef(stage_id=f"build_{model}_dataset", artifact_name=name)
        for name in DATASET_FILES[model]
    }
    if benchmark is None:
        outputs.update(
            {
                f"benchmark_{name}": StageArtifactRef(
                    stage_id="build_benchmark_truth", artifact_name=name
                )
                for name in ("split", "truth")
            }
        )
    return {
        name: ArtifactPointer(run=reference, artifact=producer)
        for name, producer in outputs.items()
    } | (benchmark or {})


def build_inputs(
    root: Path,
    run_id: str,
    *,
    models: tuple[ModelName, ...] = ("mil", "hopfield"),
    refit_control_programs: bool = False,
    settings: ReconstructionConfig = ReconstructionConfig(),
) -> dict[ModelName, Path]:
    """Freeze the shared graph once and expose only the selected dataset pointers."""
    directory = root / "experiments" / run_id / "records" / "reconstruction"
    bind_reconstruction(root, directory, refit_control_programs, settings, models)
    saved = directory / "plan.json"
    resume = saved.is_file()
    with workflow(root):
        if resume:
            reference = PlanFile.model_validate_json(saved.read_bytes())
        else:
            groups = archive_groups(models, settings, refit_control_programs)
            archives = (
                recover_model_sources.archived_downloads(root, groups) if groups else {}
            )
            study = declare_reconstruction(
                root,
                run_id + "_inputs",
                models,
                settings,
                archives,
                refit=refit_control_programs,
            )
            reference = freeze_run_plan(
                plan(experiment=study, compute=GPU), root=root
            ).reference
            write_json_atomic(saved, reference.model_dump(mode="json"))
        completed = execute_plan(root, reference, resume=resume)
    paths = {model: directory / f"{model}_model_inputs.json" for model in models}
    for model, path in paths.items():
        write_references(path, dataset_references(completed, model))
    return paths
