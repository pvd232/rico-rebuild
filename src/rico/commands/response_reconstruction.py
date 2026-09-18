"""Execute the complete K562 response reconstruction on one CUDA host."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import run_artifact
from viper.execution import resolve_run_reference
from viper.execution.results import RunResult
from viper.references import GitFileRef, ResolvedRunRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.plans.k562.response_reconstruction import response_reconstruction_plan


def _run_reference(root: Path, selected: str) -> ResolvedRunRef:
    """Resolve one local terminal path or provider-neutral cloud run URI."""
    source = selected if selected.startswith("viper://") else root / selected
    return resolve_run_reference(root, source)


def _resolved_run(root: Path, selected: str | ResolvedRunRef) -> ResolvedRunRef:
    """Return an existing resolved run or resolve its address."""
    return (
        selected
        if isinstance(selected, ResolvedRunRef)
        else _run_reference(root, selected)
    )


def execute_response_reconstruction(
    root: Path,
    *,
    slim_atlas_run: str | ResolvedRunRef,
    gene_panel_run: str | ResolvedRunRef,
    perturbation_split_run: str | ResolvedRunRef,
    control_program_run: str | ResolvedRunRef | None = None,
) -> RunResult:
    """Execute one source-closed response reconstruction on the active GPU."""
    source = read_source(root)
    environment = LocalEnvSpec(
        compute=CUDAComputeSpec(
            model=torch.cuda.get_device_name(0),
            count=1,
        ),
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )
    slim_run = _resolved_run(root, slim_atlas_run)
    panel_run = _resolved_run(root, gene_panel_run)
    split_run = _resolved_run(root, perturbation_split_run)
    program_run = (
        _resolved_run(root, control_program_run)
        if control_program_run is not None
        else None
    )
    draft = response_reconstruction_plan(
        slim_atlas=run_artifact(
            slim_run,
            StageArtifactRef(
                stage_id="build_slim_atlas",
                artifact_name="slim_atlas",
            ),
            path="inputs/atlas/K562_essential_slim_log1p.h5ad",
            data_role="training",
        ),
        control_program_panel=run_artifact(
            panel_run,
            StageArtifactRef(
                stage_id="build_gene_panels",
                artifact_name="control_program_panel",
            ),
            path="inputs/panels/control_program_gene_panel.json",
            data_role="training",
        ),
        response_program_panel=run_artifact(
            panel_run,
            StageArtifactRef(
                stage_id="build_gene_panels",
                artifact_name="response_program_panel",
            ),
            path="inputs/panels/response_program_gene_panel.json",
            data_role="training",
        ),
        perturbation_splits=run_artifact(
            split_run,
            StageArtifactRef(
                stage_id="download_perturbation_splits",
                artifact_name="perturbation_splits",
            ),
            path="inputs/splits/perturbation_splits.json",
            data_role="training",
        ),
        control_program_bank=(
            run_artifact(
                program_run,
                StageArtifactRef(
                    stage_id="build_control_program_bank",
                    artifact_name="control_program_bank",
                ),
                path="inputs/programs/control_program_bank.npz",
                data_role="training",
            )
            if program_run is not None
            else None
        ),
        control_program_bank_metadata=(
            run_artifact(
                program_run,
                StageArtifactRef(
                    stage_id="build_control_program_bank",
                    artifact_name="control_program_bank_metadata",
                ),
                path="inputs/programs/control_program_bank.json",
                data_role="training",
            )
            if program_run is not None
            else None
        ),
        source=source,
        env=environment,
    )
    return execution.run(draft, repository_root=root)


def _parser() -> argparse.ArgumentParser:
    """Build the response-reconstruction command-line interface."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--slim-atlas-run", required=True)
    parser.add_argument("--gene-panel-run", required=True)
    parser.add_argument("--perturbation-split-run", required=True)
    parser.add_argument("--control-program-run")
    return parser


def main() -> None:
    """Execute one requested response reconstruction and print its run reference."""
    arguments = _parser().parse_args()
    result = execute_response_reconstruction(
        arguments.root.resolve(),
        slim_atlas_run=arguments.slim_atlas_run,
        gene_panel_run=arguments.gene_panel_run,
        perturbation_split_run=arguments.perturbation_split_run,
        control_program_run=arguments.control_program_run,
    )
    print(result.reference.model_dump_json())


if __name__ == "__main__":
    main()
