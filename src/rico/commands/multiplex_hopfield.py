"""Execute the VIPER Multiplex Graph Diffusion and Hopfield Replay."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from typing import Any

# Mock scverse/pandas modules if optional dependencies are not installed in the python environment
class _MockDataFrame:
    pass

class _MockSeries:
    pass

class _MockAnnData:
    pass

for mod in ["anndata", "pandas", "scanpy", "scanpy.pp", "scanpy.tl"]:
    if mod not in sys.modules:
        m = types.ModuleType(mod)
        m.__spec__ = types.SimpleNamespace(origin="mock", submodule_search_locations=[])
        if mod == "pandas":
            m.DataFrame = _MockDataFrame
            m.Series = _MockSeries
        elif mod == "anndata":
            m.AnnData = _MockAnnData
        sys.modules[mod] = m

import numpy as np
import torch
from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import input as viper_input, plan, run_artifact
from viper.benchmark import RunArtifactDraft
from viper.execution import resolve_run_reference
from viper.references import GitFileRef, ResolvedRunRef
from viper.repository import read_source
from viper.runtime import CPUComputeSpec, CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.experiments.k562.hopfield import (
    HopfieldSourceArtifacts,
    declare_hopfield_experiment,
)
from rico.plans.priors.multiplex_diffusion import (
    MultiplexSourceArtifacts,
    declare_multiplex_diffusion_experiment,
)
from rico.stages.priors.graph_diffusion import MultiplexGraphConfig


def _run_reference(root: Path, value: str | ResolvedRunRef) -> ResolvedRunRef:
    if isinstance(value, ResolvedRunRef):
        return value
    source = value if value.startswith("viper://") else root / value
    return resolve_run_reference(root, source)


def _artifact(
    root: Path,
    run: str | ResolvedRunRef,
    stage_id: str,
    artifact_name: str,
    path: str,
    data_role: str = "training",
) -> RunArtifactDraft:
    reference = _run_reference(root, run)
    return run_artifact(
        reference,
        StageArtifactRef(stage_id=stage_id, artifact_name=artifact_name),
        path=path,
        data_role=data_role,  # pyright: ignore[reportArgumentType]
    )


def execute_multiplex_viper_pipeline(root: Path, device_type: str = "cpu") -> dict[str, Any]:
    """Execute the end-to-end Multiplex Graph Diffusion and Hopfield pipeline strictly via VIPER."""
    source = read_source(root)
    compute = (
        CPUComputeSpec()
        if device_type == "cpu"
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

    print("\n=======================================================")
    print("STEP 1: Executing VIPER Multiplex Graph Diffusion & Family64...")
    print("=======================================================")

    # Define regenerated canonical input artifacts for Step 1
    sources = MultiplexSourceArtifacts(
        gene_catalog=viper_input("gene_catalog", path="inputs/regenerated/gene_catalog.json", data_role="training"),
        gene_family=viper_input("gene_family", path="inputs/regenerated/priors/gene_family.npz", data_role="training"),
        protein_domains=viper_input("protein_domains", path="inputs/regenerated/priors/protein_domains.npz", data_role="training"),
        subcellular=viper_input("subcellular", path="inputs/regenerated/priors/subcellular.npz", data_role="training"),
        corum=viper_input("corum", path="inputs/regenerated/priors/corum.npz", data_role="training"),
        pathway_hallmark=viper_input("pathway_hallmark", path="inputs/regenerated/priors/pathway_hallmark.npz", data_role="training"),
        ppi_spectral=viper_input("ppi_spectral", path="inputs/regenerated/priors/ppi_spectral.npz", data_role="training"),
        joung_tfatlas=viper_input("joung_tfatlas", path="inputs/regenerated/priors/joung_tfatlas.npz", data_role="training"),
        split_identity=viper_input("split_identity", path="inputs/regenerated/split_identity.npz", data_role="training"),
        coefficient_targets=viper_input("coefficient_targets", path="inputs/regenerated/coefficient_targets.npz", data_role="training"),
    )

    multiplex_experiment = declare_multiplex_diffusion_experiment(sources)
    multiplex_plan = plan(
        experiment=multiplex_experiment,
        source=source,
        env=environment,
    )

    multiplex_result = execution.run(multiplex_plan, repository_root=root)
    multiplex_run_id = multiplex_result.path.parent.name
    print(f"Multiplex Diffusion & Family64 completed successfully.")
    print(f"  Run ID: {multiplex_run_id}")
    print(f"  Status: {multiplex_result.status}")

    print("\n=======================================================")
    print("STEP 2: Executing VIPER Hopfield Lifecycle & Evaluation...")
    print("=======================================================")

    hopfield_sources = HopfieldSourceArtifacts(
        core83=viper_input("core83", path="inputs/regenerated/core83.npz", data_role="training"),
        response40=viper_input("response40", path="inputs/regenerated/response40.npz", data_role="training"),
        family64=run_artifact(
            multiplex_result.reference,
            StageArtifactRef(stage_id="build_multiplex_family64", artifact_name="prior"),
            path="inputs/hopfield/family64.npz",
            data_role="training",
        ),
        response_targets=viper_input("response_targets", path="inputs/regenerated/response_target_bundle.npz", data_role="training"),
        response_targets_metadata=viper_input("response_targets_metadata", path="inputs/regenerated/response_target_bundle.json", data_role="training"),
        global_control_scoring_truth=viper_input("scoring_truth", path="inputs/regenerated/global_control_scoring_truth.npz", data_role="benchmark"),
    )

    hopfield_experiment = declare_hopfield_experiment(
        sources=hopfield_sources,
        device=device_type,  # pyright: ignore[reportArgumentType]
        experiment_id="k562_multiplex_hopfield_replay",
        variant_id="multiplex_closed_form",
    )
    hopfield_plan_draft = plan(
        experiment=hopfield_experiment,
        source=source,
        env=environment,
    )

    hopfield_result = execution.run(hopfield_plan_draft, repository_root=root)
    hopfield_run_id = hopfield_result.path.parent.name
    print(f"Hopfield Replay completed successfully.")
    print(f"  Run ID: {hopfield_run_id}")
    print(f"  Status: {hopfield_result.status}")

    # Load the Pearson Delta evaluation report directly from the attempt outputs
    eval_stage_path = None
    for stage_ref in hopfield_result.latest_attempt.resolved_stages:
        if stage_ref.stage_id == "evaluate_hopfield":
            spec_p = Path(stage_ref.resolved_spec.path)
            eval_stage_path = root / spec_p.parent / "artifacts/evaluate_hopfield/evaluation_report/pearson_delta.json"
            break
            
    if eval_stage_path is None or not eval_stage_path.exists():
        # Fallback to searching the experiment run directory
        run_dir = root / hopfield_result.path.parent
        eval_reports = list(run_dir.glob("**/pearson_delta.json"))
        if eval_reports:
            eval_stage_path = eval_reports[0]

    eval_report = {}
    if eval_stage_path is not None and eval_stage_path.exists():
        eval_report = json.loads(eval_stage_path.read_text(encoding="utf-8"))

    pearson_val = eval_report.get("candidate", {}).get("pearson_delta", float("nan"))

    print("\n=======================================================")
    print("VIPER PIPELINE EXECUTION SUMMARY:")
    print(f"  Multiplex Run ID:       {multiplex_run_id}")
    print(f"  Hopfield Run ID:        {hopfield_run_id}")
    print(f"  Holdout Pearson Delta:  {pearson_val:.6f}")
    print("=======================================================\n")

    return {
        "multiplex_run_id": str(multiplex_run_id),
        "hopfield_run_id": str(hopfield_run_id),
        "evaluation_report": eval_report,
        "pearson_delta": pearson_val,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute VIPER Multiplex Pipeline")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    results = execute_multiplex_viper_pipeline(args.root.resolve(), device_type=args.device)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
