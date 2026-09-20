"""Execute the 192D cluster-prob Hopfield pipeline across descriptor variants."""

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

from rico.experiments.cluster64_hopfield import (
    CLUSTER64_VARIANTS,
    Cluster64HopfieldSources,
    declare_cluster64_hopfield_experiment,
)
from rico.plans.priors.multiplex_diffusion import (
    MultiplexSourceArtifacts,
    declare_multiplex_diffusion_experiment,
)

# Run all variants by default; pass --variants to select a subset
DEFAULT_VARIANTS: tuple[str, ...] = tuple(CLUSTER64_VARIANTS.keys())


def execute_cluster64_pipeline(
    root: Path,
    device_type: str = "cpu",
    variant_keys: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Execute Multiplex Graph Diffusion + 192D cluster-prob Hopfield pipeline."""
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

    multiplex_sources = MultiplexSourceArtifacts(
        gene_catalog=viper_input(
            "gene_catalog",
            path="inputs/regenerated/gene_catalog.json",
            data_role="training",
        ),
        gene_family=viper_input(
            "gene_family",
            path="inputs/regenerated/priors/gene_family.npz",
            data_role="training",
        ),
        protein_domains=viper_input(
            "protein_domains",
            path="inputs/regenerated/priors/protein_domains.npz",
            data_role="training",
        ),
        subcellular=viper_input(
            "subcellular",
            path="inputs/regenerated/priors/subcellular.npz",
            data_role="training",
        ),
        corum=viper_input(
            "corum",
            path="inputs/regenerated/priors/corum.npz",
            data_role="training",
        ),
        pathway_hallmark=viper_input(
            "pathway_hallmark",
            path="inputs/regenerated/priors/pathway_hallmark.npz",
            data_role="training",
        ),
        ppi_spectral=viper_input(
            "ppi_spectral",
            path="inputs/regenerated/priors/ppi_spectral.npz",
            data_role="training",
        ),
        joung_tfatlas=viper_input(
            "joung_tfatlas",
            path="inputs/regenerated/priors/joung_tfatlas.npz",
            data_role="training",
        ),
        split_identity=viper_input(
            "split_identity",
            path="inputs/regenerated/split_identity.npz",
            data_role="training",
        ),
        coefficient_targets=viper_input(
            "coefficient_targets",
            path="inputs/regenerated/coefficient_targets.npz",
            data_role="training",
        ),
    )

    multiplex_experiment = declare_multiplex_diffusion_experiment(multiplex_sources)
    multiplex_plan = plan(
        experiment=multiplex_experiment,
        source=source,
        env=environment,
    )
    multiplex_result = execution.run(multiplex_plan, repository_root=root)
    multiplex_run_id = multiplex_result.path.parent.name
    print("Multiplex Diffusion & Family64 completed.")
    print(f"  Run ID: {multiplex_run_id}")
    print(f"  Status: {multiplex_result.status}")

    print("\n=======================================================")
    print("STEP 2: Executing 192D Cluster-Prob Hopfield Variants...")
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
    if ctrl19_input is None:
        raise FileNotFoundError(
            f"Could not find ctrl19_holdout.npz in {[str(c) for c in (root / 'inputs/control_state/ctrl19_holdout.npz', root / 'inputs/regenerated/ctrl19_holdout.npz', root / 'inputs/core83/ctrl19_holdout.npz')]}"
        )

    hopfield_sources = Cluster64HopfieldSources(
        ctrl19_holdout=ctrl19_input,
        family64=run_artifact(
            multiplex_result.reference,
            StageArtifactRef(
                stage_id="build_multiplex_family64", artifact_name="prior"
            ),
            path="inputs/hopfield/family64.npz",
            data_role="training",
        ),
        response_targets=viper_input(
            "response_targets",
            path="inputs/regenerated/response_target_bundle.npz",
            data_role="training",
        ),
        response_targets_metadata=viper_input(
            "response_targets_metadata",
            path="inputs/regenerated/response_target_bundle.json",
            data_role="training",
        ),
        global_control_scoring_truth=viper_input(
            "scoring_truth",
            path="inputs/regenerated/global_control_scoring_truth.npz",
            data_role="benchmark",
        ),
    )

    selected = variant_keys if variant_keys is not None else DEFAULT_VARIANTS
    hopfield_experiment = declare_cluster64_hopfield_experiment(
        hopfield_sources,
        device=device_type,  # type: ignore[arg-type]
        variant_keys=selected,
    )

    variant_scores: dict[str, float] = {}
    variant_reports: dict[str, Any] = {}
    hopfield_run_ids: dict[str, str] = {}

    for var_id in selected:
        print(f"\n--- Running Variant: {var_id} ---")
        hopfield_plan = plan(
            experiment=hopfield_experiment,
            variant=var_id,
            source=source,
            env=environment,
        )
        result = execution.run(hopfield_plan, repository_root=root)
        run_id = result.path.parent.name
        hopfield_run_ids[var_id] = str(run_id)
        print(f"  Run ID: {run_id}")
        print(f"  Status: {result.status}")

        reports = list((root / result.path.parent).glob("**/pearson_delta.json"))
        if reports:
            rep = json.loads(reports[0].read_text(encoding="utf-8"))
            val = rep.get("candidate", {}).get("pearson_delta", float("nan"))
            variant_scores[var_id] = val
            variant_reports[var_id] = rep
            print(f"  Holdout Pearson Delta: {val:.6f}")

    print("\n=======================================================")
    print("192D CLUSTER-PROB HOPFIELD VARIANT COMPARISON:")
    print(f"  Multiplex Prior Run ID: {multiplex_run_id}")
    print("-------------------------------------------------------")
    for var_id, score in sorted(variant_scores.items(), key=lambda x: -x[1]):
        run_id_str = hopfield_run_ids.get(var_id, "unknown")
        print(
            f"  * {var_id:<38} (Run {run_id_str[:10]}...): "
            f"Pearson Delta = {score:.6f}"
        )
    print("=======================================================\n")

    return {
        "multiplex_run_id": str(multiplex_run_id),
        "hopfield_run_ids": hopfield_run_ids,
        "variant_scores": variant_scores,
        "variant_reports": variant_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute 192D Cluster-Prob Hopfield VIPER Pipeline"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Subset of variant keys to run (default: all)",
    )
    args = parser.parse_args()

    results = execute_cluster64_pipeline(
        args.root.resolve(),
        device_type=args.device,
        variant_keys=tuple(args.variants) if args.variants else None,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
