"""Execute the self-contained source-derived v1938 Hopfield replay."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import run_artifact
from viper.benchmark import RunArtifactDraft
from viper.execution import resolve_run_reference
from viper.execution.results import RunResult
from viper.references import GitFileRef, ResolvedRunRef
from viper.repository import read_source
from viper.runtime import (
    CPUComputeSpec,
    CUDAComputeSpec,
    LocalEnvSpec,
    observe_python_env,
)

from rico.experiments.k562.hopfield import HopfieldSourceArtifacts
from rico.plans.k562.hopfield import hopfield_plan

DataRole = Literal["training", "benchmark"]


def _run_reference(root: Path, selected: str) -> ResolvedRunRef:
    """Resolve one local terminal path or provider-neutral cloud run URI."""

    source = selected if selected.startswith("viper://") else root / selected
    return resolve_run_reference(root, source)


def _artifact(
    root: Path,
    *,
    run: str,
    stage_id: str,
    artifact_name: str,
    path: str,
    data_role: DataRole,
) -> RunArtifactDraft:
    """Bind one named artifact from a resolved prior run."""

    return run_artifact(
        _run_reference(root, run),
        StageArtifactRef(stage_id=stage_id, artifact_name=artifact_name),
        path=path,
        data_role=data_role,
    )


def execute_hopfield(
    root: Path,
    *,
    core83_run: str,
    core83_stage: str,
    core83_artifact: str,
    response40_run: str,
    response40_stage: str,
    response40_artifact: str,
    family64_run: str,
    family64_stage: str,
    family64_artifact: str,
    response_target_run: str,
    response_target_stage: str,
    scoring_truth_run: str,
    scoring_truth_stage: str,
    scoring_truth_artifact: str,
    original_phase1_run: str | None,
    original_phase1_stage: str,
    original_phase1_artifact: str,
    mil_stack_bridge_run: str | None,
    mil_stack_bridge_stage: str,
    mil_stack_bridge_artifact: str,
    device: Literal["cpu", "cuda"],
) -> RunResult:
    """Execute one H7 graph from explicit prior-run artifact references."""

    source = read_source(root)
    compute = (
        CPUComputeSpec()
        if device == "cpu"
        else CUDAComputeSpec(model="NVIDIA L4", count=1)
    )
    environment = LocalEnvSpec(
        compute=compute,
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )
    target_run = _run_reference(root, response_target_run)
    sources = HopfieldSourceArtifacts(
        core83=_artifact(
            root,
            run=core83_run,
            stage_id=core83_stage,
            artifact_name=core83_artifact,
            path="inputs/hopfield/core83.npz",
            data_role="training",
        ),
        response40=_artifact(
            root,
            run=response40_run,
            stage_id=response40_stage,
            artifact_name=response40_artifact,
            path="inputs/hopfield/response40.npz",
            data_role="training",
        ),
        family64=_artifact(
            root,
            run=family64_run,
            stage_id=family64_stage,
            artifact_name=family64_artifact,
            path="inputs/hopfield/family64.npz",
            data_role="training",
        ),
        response_targets=run_artifact(
            target_run,
            StageArtifactRef(
                stage_id=response_target_stage,
                artifact_name="response_target_bundle",
            ),
            path="inputs/hopfield/response_target_bundle.npz",
            data_role="training",
        ),
        response_targets_metadata=run_artifact(
            target_run,
            StageArtifactRef(
                stage_id=response_target_stage,
                artifact_name="response_target_bundle_metadata",
            ),
            path="inputs/hopfield/response_target_bundle.json",
            data_role="training",
        ),
        global_control_scoring_truth=_artifact(
            root,
            run=scoring_truth_run,
            stage_id=scoring_truth_stage,
            artifact_name=scoring_truth_artifact,
            path="inputs/hopfield/global_control_scoring_truth.npz",
            data_role="benchmark",
        ),
        original_phase1_predictions=(
            _artifact(
                root,
                run=original_phase1_run,
                stage_id=original_phase1_stage,
                artifact_name=original_phase1_artifact,
                path="inputs/hopfield/original_phase1_predictions.npz",
                data_role="benchmark",
            )
            if original_phase1_run is not None
            else None
        ),
        mil_stack_bridge_predictions=(
            _artifact(
                root,
                run=mil_stack_bridge_run,
                stage_id=mil_stack_bridge_stage,
                artifact_name=mil_stack_bridge_artifact,
                path="inputs/hopfield/mil_stack_bridge_predictions.npz",
                data_role="benchmark",
            )
            if mil_stack_bridge_run is not None
            else None
        ),
    )
    draft = hopfield_plan(
        sources=sources,
        source=source,
        env=environment,
        device=device,
    )
    return execution.run(draft, repository_root=root)


def _parser() -> argparse.ArgumentParser:
    """Build the explicit prior-run interface for the H7 replay."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for prefix, default_stage, default_artifact in (
        ("core83", "build_core83", "core83"),
        ("response40", "build_response40", "response40"),
        ("family64", "assemble_family64_noninteraction", "prior"),
    ):
        parser.add_argument(f"--{prefix}-run", required=True)
        parser.add_argument(f"--{prefix}-stage", default=default_stage)
        parser.add_argument(f"--{prefix}-artifact", default=default_artifact)
    for prefix, default_stage in (
        ("original-phase1", "infer_hopfield"),
        ("mil-stack-bridge", "infer_hopfield_bridge"),
    ):
        parser.add_argument(f"--{prefix}-run")
        parser.add_argument(f"--{prefix}-stage", default=default_stage)
        parser.add_argument(f"--{prefix}-artifact", default="predictions")
    parser.add_argument("--response-target-run", required=True)
    parser.add_argument(
        "--response-target-stage", default="build_response_target_bundle"
    )
    parser.add_argument("--scoring-truth-run", required=True)
    parser.add_argument("--scoring-truth-stage", default="build_response_target_base")
    parser.add_argument(
        "--scoring-truth-artifact", default="global_control_scoring_truth"
    )
    return parser


def main() -> None:
    """Execute the requested CPU or final CUDA replay and print its reference."""

    arguments = vars(_parser().parse_args())
    root = arguments.pop("root").resolve()
    normalized = {key.replace("-", "_"): value for key, value in arguments.items()}
    result = execute_hopfield(root, **normalized)
    print(result.reference.model_dump_json())


if __name__ == "__main__":
    main()
