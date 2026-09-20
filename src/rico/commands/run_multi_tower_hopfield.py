"""CLI command to execute Modular Multi-Tower Prior Hopfield Architecture in VIPER."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from viper import execution
from viper.authoring import input as viper_input
from viper.authoring import plan
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import (
    CPUComputeSpec,
    CUDAComputeSpec,
    LocalEnvSpec,
    observe_python_env,
)

from rico.experiments.multi_tower_hopfield import (
    MULTI_TOWER_VARIANTS,
    MultiTowerHopfieldSources,
    declare_multi_tower_hopfield_experiment,
)


def execute_multi_tower_hopfield_pipeline(
    root: Path,
    device_type: str = "cuda",
    variants: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Execute Modular Multi-Tower Prior Hopfield pipeline across fusion variants."""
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
    print("EXECUTING MODULAR MULTI-TOWER PRIOR HOPFIELD PIPELINE")
    print("=======================================================")

    ctrl19_input = None
    for candidate in (
        root / "inputs/control_state/ctrl19_holdout.npz",
        root / "inputs/regenerated/ctrl19_holdout.npz",
        root / "inputs/core83/ctrl19_holdout.npz",
    ):
        if candidate.exists():
            ctrl19_input = viper_input(
                "ctrl19_holdout",
                path=str(candidate.relative_to(root)),
                data_role="training",
            )
            break

    sources = MultiTowerHopfieldSources(
        gene_catalog=viper_input("gene_catalog", path="inputs/regenerated/gene_catalog.json", data_role="training"),
        core83=viper_input("core83", path="inputs/regenerated/core83.npz", data_role="training"),
        gene_family=viper_input("gene_family", path="inputs/regenerated/priors/gene_family.npz", data_role="training"),
        protein_domains=viper_input("protein_domains", path="inputs/regenerated/priors/protein_domains.npz", data_role="training"),
        subcellular=viper_input("subcellular", path="inputs/regenerated/priors/subcellular.npz", data_role="training"),
        corum=viper_input("corum", path="inputs/regenerated/priors/corum.npz", data_role="training"),
        pathway_hallmark=viper_input("pathway_hallmark", path="inputs/regenerated/priors/pathway_hallmark.npz", data_role="training"),
        ppi_spectral=viper_input("ppi_spectral", path="inputs/regenerated/priors/ppi_spectral.npz", data_role="training"),
        joung_tfatlas=viper_input("joung_tfatlas", path="inputs/regenerated/priors/joung_tfatlas.npz", data_role="training"),
        response_targets=viper_input("response_targets", path="inputs/regenerated/response_target_bundle.npz", data_role="training"),
        response_targets_metadata=viper_input("response_targets_metadata", path="inputs/regenerated/response_target_bundle.json", data_role="training"),
        global_control_scoring_truth=viper_input("scoring_truth", path="inputs/regenerated/global_control_scoring_truth.npz", data_role="benchmark"),
        ctrl19_holdout=ctrl19_input,
    )

    active_variants = tuple(MULTI_TOWER_VARIANTS.keys()) if variants is None else variants
    exp = declare_multi_tower_hopfield_experiment(
        sources,
        experiment_id="k562_multi_tower_hopfield",
        variant_keys=active_variants,
        device="cuda" if device_type == "cuda" else "cpu",
    )

    variant_results: dict[str, dict[str, Any]] = {}
    for variant_key in active_variants:
        spec = MULTI_TOWER_VARIANTS.get(variant_key)
        fusion_mode = spec.fusion_mode if spec else "unknown"
        print(f"\n--- Running Variant: {variant_key} (Fusion Mode: {fusion_mode}) ---")
        variant_plan = plan(
            experiment=exp,
            variant=variant_key,
            source=source,
            env=environment,
        )
        result = execution.run(variant_plan, repository_root=root)
        run_id = result.path.parent.name
        metric_path = (
            result.path
            / "artifacts"
            / "evaluate_multi_tower_hopfield"
            / "evaluation_report"
            / "multi_tower_hopfield"
            / variant_key
            / "evaluation"
            / "pearson_delta.json"
        )
        metric_val: float | None = None
        if metric_path.exists():
            with metric_path.open() as f:
                metric_val = float(json.load(f).get("candidate", {}).get("pearson_delta", 0.0))
        else:
            # Fallback search inside run dir
            found = list(result.path.glob("**/pearson_delta.json"))
            if found:
                with found[0].open() as f:
                    metric_val = float(json.load(f).get("candidate", {}).get("pearson_delta", 0.0))

        print(f"  Run ID: {run_id}")
        print(f"  Status: {result.status}")
        if metric_val is not None:
            print(f"  Holdout Pearson Delta: {metric_val:.6f}")

        variant_results[variant_key] = {
            "fusion_mode": fusion_mode,
            "run_id": run_id,
            "status": result.status,
            "hold_pearson_delta": metric_val,
        }

    print("\n=======================================================")
    print("MODULAR MULTI-TOWER PRIOR HOPFIELD COMPARISON SUMMARY:")
    print("Baseline Benchmark: 0.560393 (Direct Ridge / MIL Stack)")
    print("-------------------------------------------------------")
    for v_name, v_info in variant_results.items():
        score = v_info.get("hold_pearson_delta")
        score_str = f"{score:.6f}" if score is not None else "N/A"
        delta_str = f"({score - 0.560393:+.6f})" if score is not None else ""
        print(f"  {v_name:<30} | {v_info.get('fusion_mode'):<12} | Pearson: {score_str} {delta_str}")
    print("=======================================================\n")

    return {
        "multi_tower_hopfield_results": variant_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VIPER Modular Multi-Tower Prior Hopfield Architecture")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root path")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda", help="Compute device")
    parser.add_argument("--variants", nargs="+", default=None, help="Specific variant keys to run")
    args = parser.parse_args()

    selected = tuple(args.variants) if args.variants is not None else None
    results = execute_multi_tower_hopfield_pipeline(
        root=args.root.resolve(),
        device_type=args.device,
        variants=selected,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
