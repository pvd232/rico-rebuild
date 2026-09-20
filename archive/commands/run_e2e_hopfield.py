"""CLI command to execute End-to-End Hopfield Loss Variants in VIPER."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import input as viper_input
from viper.authoring import plan, run_artifact
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import (
    CPUComputeSpec,
    CUDAComputeSpec,
    LocalEnvSpec,
    observe_python_env,
)

from rico.experiments.e2e_hopfield import (
    E2E_LOSS_VARIANTS,
    EndToEndHopfieldSources,
    declare_e2e_hopfield_experiment,
)
from rico.plans.priors.multiplex_diffusion import (
    MultiplexSourceArtifacts,
    declare_multiplex_mlp_diffusion_experiment,
)


def execute_e2e_hopfield_pipeline(
    root: Path,
    device_type: str = "cuda",
    variants: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Execute Multiplex Diffusion + End-to-End Hopfield across loss variants."""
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
    print("STEP 1: Building Multiplex Graph Diffusion & MLP Family64...")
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

    multiplex_experiment = declare_multiplex_mlp_diffusion_experiment(sources)
    multiplex_plan = plan(
        experiment=multiplex_experiment,
        source=source,
        env=environment,
    )

    multiplex_result = execution.run(multiplex_plan, repository_root=root)
    multiplex_run_id = multiplex_result.path.parent.name
    print(f"MLP Multiplex Diffusion completed: {multiplex_run_id}")

    print("\n=======================================================")
    print("STEP 2: Executing End-to-End Hopfield Loss Variants...")
    print("=======================================================")

    e2e_sources = EndToEndHopfieldSources(
        core83=viper_input("core83", path="inputs/regenerated/core83.npz", data_role="training"),
        family64=run_artifact(
            multiplex_result.reference,
            StageArtifactRef(stage_id="build_multiplex_family64_mlp", artifact_name="prior"),
            path="inputs/hopfield/family64_mlp.npz",
            data_role="training",
        ),
        response_targets=viper_input("response_targets", path="inputs/regenerated/response_target_bundle.npz", data_role="training"),
        response_targets_metadata=viper_input("response_targets_metadata", path="inputs/regenerated/response_target_bundle.json", data_role="training"),
        global_control_scoring_truth=viper_input("scoring_truth", path="inputs/regenerated/global_control_scoring_truth.npz", data_role="benchmark"),
    )

    active_variants = tuple(E2E_LOSS_VARIANTS.keys()) if variants is None else variants
    e2e_experiment = declare_e2e_hopfield_experiment(
        e2e_sources,
        experiment_id="k562_e2e_hopfield_loss_variants",
        variant_keys=active_variants,
        device="cuda" if device_type == "cuda" else "cpu",
    )

    variant_results: dict[str, dict[str, Any]] = {}
    for variant_key in active_variants:
        print(f"\n--- Running Loss Variant: {variant_key} ({E2E_LOSS_VARIANTS.get(variant_key, 'unknown')}) ---")
        e2e_plan = plan(
            experiment=e2e_experiment,
            variant=variant_key,
            source=source,
            env=environment,
        )
        result = execution.run(e2e_plan, repository_root=root)
        run_id = result.path.parent.name
        metric_path = (
            result.path
            / "artifacts"
            / "evaluate_e2e_hopfield"
            / "evaluation_report"
            / "e2e_hopfield"
            / "evaluation"
            / "pearson_delta.json"
        )
        metric_val: float | None = None
        if metric_path.exists():
            with metric_path.open() as f:
                metric_val = float(json.load(f).get("candidate", {}).get("pearson_delta", 0.0))

        print(f"  Run ID: {run_id}")
        print(f"  Status: {result.status}")
        if metric_val is not None:
            print(f"  Holdout Pearson Delta: {metric_val:.6f}")

        variant_results[variant_key] = {
            "loss_id": E2E_LOSS_VARIANTS.get(variant_key),
            "run_id": run_id,
            "status": result.status,
            "hold_pearson_delta": metric_val,
        }

    return {
        "multiplex_mlp_run_id": multiplex_run_id,
        "e2e_hopfield_results": variant_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VIPER End-to-End Hopfield Loss Variants")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root path")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda", help="Compute device")
    parser.add_argument("--variants", nargs="+", default=None, help="Specific variant keys to run")
    args = parser.parse_args()

    selected = tuple(args.variants) if args.variants is not None else None
    results = execute_e2e_hopfield_pipeline(
        root=args.root.resolve(),
        device_type=args.device,
        variants=selected,
    )
    print("\n=======================================================")
    print("END-TO-END HOPFIELD SUMMARY")
    print("=======================================================")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
