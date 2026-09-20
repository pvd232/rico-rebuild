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
from rico.paths import CanonicalWorkspacePaths as Paths, require_canonical_input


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

    sources = MultiTowerHopfieldSources(
        gene_catalog=require_canonical_input(root, "gene_catalog", Paths.GENE_CATALOG, "training"),
        core83=require_canonical_input(root, "core83", Paths.CORE83, "training"),
        gene_family=require_canonical_input(root, "gene_family", Paths.PRIOR_GENE_FAMILY, "training"),
        protein_domains=require_canonical_input(root, "protein_domains", Paths.PRIOR_PROTEIN_DOMAINS, "training"),
        subcellular=require_canonical_input(root, "subcellular", Paths.PRIOR_SUBCELLULAR, "training"),
        corum=require_canonical_input(root, "corum", Paths.PRIOR_CORUM, "training"),
        pathway_hallmark=require_canonical_input(root, "pathway_hallmark", Paths.PRIOR_PATHWAY_HALLMARK, "training"),
        ppi_spectral=require_canonical_input(root, "ppi_spectral", Paths.PRIOR_PPI_SPECTRAL, "training"),
        joung_tfatlas=require_canonical_input(root, "joung_tfatlas", Paths.PRIOR_JOUNG_TFATLAS, "training"),
        response_targets=require_canonical_input(root, "response_targets", Paths.RESPONSE_TARGET_BUNDLE, "training"),
        response_targets_metadata=require_canonical_input(root, "response_targets_metadata", Paths.RESPONSE_TARGET_BUNDLE_JSON, "training"),
        global_control_scoring_truth=require_canonical_input(root, "scoring_truth", Paths.GLOBAL_CONTROL_SCORING_TRUTH, "benchmark"),
        ctrl19_holdout=require_canonical_input(root, "ctrl19_holdout", Paths.CTRL19_HOLDOUT, "training"),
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
