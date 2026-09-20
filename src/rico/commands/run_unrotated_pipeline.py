"""Execute the end-to-end VIPER Multiplex Diffusion and Rotation-Free Hopfield Pipeline."""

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

from rico.experiments.unrotated_hopfield import UnrotatedHopfieldSources
from rico.plans.priors.multiplex_diffusion import (
    MultiplexSourceArtifacts,
    declare_multiplex_diffusion_experiment,
)
from rico.plans.unrotated_hopfield import unrotated_hopfield_plan

UNROTATED_VARIANTS_TO_EVALUATE: tuple[str, ...] = (
    "benchmark_unrotated_knn_k16_t020",
    "variant_1_linear_ridge",
    "variant_2_knn_k16_t020",
    "variant_3_knn_k16_t010",
    "variant_4_knn_k8_t015",
    "variant_5_knn_k32_t020",
    "variant_6_knn_fitonly_k16_t020",
    "variant_7_knn_fitonly_k16_t010",
)


def execute_unrotated_viper_pipeline(
    root: Path,
    device_type: str = "cpu",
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
    print("Multiplex Diffusion & Family64 completed successfully.")
    print(f"  Run ID: {multiplex_run_id}")
    print(f"  Status: {multiplex_result.status}")

    print("\n=======================================================")
    print("STEP 2: Executing Explicit Rotation-Free (147D) Variants...")
    print("=======================================================")

    # Clear previous experiment spec directory if experiment definition has been updated
    import shutil
    old_spec_dir = root / "experiments" / "k562_unrotated_hopfield_replay"
    if old_spec_dir.exists():
        shutil.rmtree(old_spec_dir, ignore_errors=True)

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

    variant_scores: dict[str, float] = {}
    variant_reports: dict[str, Any] = {}
    hopfield_run_ids: dict[str, str] = {}

    for var_id in UNROTATED_VARIANTS_TO_EVALUATE:
        print(f"\n--- Running VIPER Variant: {var_id} ---")
        unrot_plan = unrotated_hopfield_plan(
            sources=hopfield_sources,
            source=source,
            env=environment,
            variant_id=var_id,
            device=device_type,  # pyright: ignore[reportArgumentType]
            experiment_id="k562_unrotated_hopfield_replay",
        )

        hopfield_result = execution.run(unrot_plan, repository_root=root)
        run_id = hopfield_result.path.parent.name
        hopfield_run_ids[var_id] = str(run_id)

        eval_report_path = (
            root
            / hopfield_result.path.parent
            / "artifacts"
            / "evaluate_hopfield"
            / "evaluation_report"
            / "hopfield"
            / "evaluation"
            / "pearson_delta.json"
        )
        if not eval_report_path.exists():
            reports = list((root / hopfield_result.path.parent).glob("**/pearson_delta.json"))
            if reports:
                eval_report_path = reports[0]

        if eval_report_path.exists():
            rep = json.loads(eval_report_path.read_text(encoding="utf-8"))
            val = rep.get("candidate", {}).get("pearson_delta", float("nan"))
            variant_scores[var_id] = val
            variant_reports[var_id] = rep
            print(f"  Status: {hopfield_result.status} (Run ID: {run_id})")
            print(f"  Holdout Pearson Delta: {val:.6f}")
        else:
            print(f"  Status: {hopfield_result.status} (Run ID: {run_id})")

    print("\n=======================================================")
    print("ROTATION-FREE VIPER PIPELINE VARIANT COMPARISON:")
    print(f"  Multiplex Prior Run ID: {multiplex_run_id}")
    print("-------------------------------------------------------")
    for var_id, score in sorted(variant_scores.items()):
        run_id_str = hopfield_run_ids.get(var_id, "unknown")
        print(f"  * {var_id:<32} (Run {run_id_str[:10]}...): Pearson Delta = {score:.6f}")
    print("=======================================================\n")

    return {
        "multiplex_run_id": str(multiplex_run_id),
        "hopfield_run_ids": hopfield_run_ids,
        "variant_scores": variant_scores,
        "variant_reports": variant_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Rotation-Free VIPER Pipeline")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    results = execute_unrotated_viper_pipeline(
        args.root.resolve(),
        device_type=args.device,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
