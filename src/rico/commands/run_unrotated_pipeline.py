"""Execute the end-to-end VIPER Multiplex Diffusion and Rotation-Free Hopfield Pipeline."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import input as viper_input, plan, run_artifact
from viper.execution import resolve_run_reference
from viper.references import GitFileRef, ResolvedRunRef
from viper.repository import read_source
from viper.runtime import CPUComputeSpec, CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.experiments.k562.unrotated_hopfield import UnrotatedHopfieldSources
from rico.plans.k562.unrotated_hopfield import unrotated_hopfield_plan
from rico.plans.priors.multiplex_diffusion import (
    MultiplexSourceArtifacts,
    declare_multiplex_diffusion_experiment,
)


def execute_unrotated_viper_pipeline(
    root: Path,
    device_type: str = "cpu",
    variant_name: str = "all",
) -> dict[str, Any]:
    """Execute the end-to-end Multiplex Graph Diffusion and Rotation-Free Hopfield pipeline via VIPER."""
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
    print("STEP 2: Executing Rotation-Free (147D) Hopfield Lifecycle & Eval...")
    print("=======================================================")

    hopfield_sources = UnrotatedHopfieldSources(
        core83=viper_input("core83", path="inputs/regenerated/core83.npz", data_role="training"),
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

    target_variant_ids = (
        None if variant_name == "all" else (variant_name,)
    )

    unrot_plan = unrotated_hopfield_plan(
        sources=hopfield_sources,
        source=source,
        env=environment,
        device=device_type,  # pyright: ignore[reportArgumentType]
        experiment_id="k562_unrotated_hopfield_replay",
        variant_ids=target_variant_ids,
    )

    hopfield_result = execution.run(unrot_plan, repository_root=root)
    hopfield_run_id = hopfield_result.path.parent.name
    print(f"Rotation-Free Hopfield Lifecycle completed successfully.")
    print(f"  Run ID: {hopfield_run_id}")
    print(f"  Status: {hopfield_result.status}")

    # Collect Pearson Delta evaluation reports across all attempted variants
    variant_scores: dict[str, float] = {}
    variant_reports: dict[str, Any] = {}

    for attempt in hopfield_result.attempts:
        var_id = attempt.variant_id
        for stage_ref in attempt.resolved_stages:
            if stage_ref.stage_id == "evaluate_hopfield":
                spec_p = Path(stage_ref.resolved_spec.path)
                eval_stage_path = (
                    root
                    / spec_p.parent
                    / "artifacts/evaluate_hopfield/evaluation_report/hopfield/evaluation/pearson_delta.json"
                )
                if eval_stage_path.exists():
                    report = json.loads(eval_stage_path.read_text(encoding="utf-8"))
                    val = report.get("candidate", {}).get("pearson_delta", float("nan"))
                    variant_scores[var_id] = val
                    variant_reports[var_id] = report

    # Fallback to scanning run directory if needed
    if not variant_scores:
        run_dir = root / hopfield_result.path.parent
        for rep in run_dir.glob("**/pearson_delta.json"):
            report = json.loads(rep.read_text(encoding="utf-8"))
            val = report.get("candidate", {}).get("pearson_delta", float("nan"))
            variant_scores[rep.parent.name] = val
            variant_reports[rep.parent.name] = report

    print("\n=======================================================")
    print("ROTATION-FREE VIPER PIPELINE VARIANT COMPARISON:")
    print(f"  Multiplex Prior Run ID: {multiplex_run_id}")
    print(f"  Hopfield Eval Run ID:   {hopfield_run_id}")
    print("-------------------------------------------------------")
    for var_id, score in sorted(variant_scores.items()):
        print(f"  * {var_id:<32}: Pearson Delta = {score:.6f}")
    print("=======================================================\n")

    return {
        "multiplex_run_id": str(multiplex_run_id),
        "hopfield_run_id": str(hopfield_run_id),
        "variant_scores": variant_scores,
        "variant_reports": variant_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Rotation-Free VIPER Pipeline")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--variant",
        choices=[
            "all",
            "variant_1_linear_ridge",
            "variant_2_knn_k16_t020",
            "variant_3_knn_k16_t020_scale16",
        ],
        default="all",
        help="Specific VIPER variant to execute, or 'all' to compare all variants.",
    )
    args = parser.parse_args()

    results = execute_unrotated_viper_pipeline(
        args.root.resolve(),
        device_type=args.device,
        variant_name=args.variant,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
