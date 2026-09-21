"""Execute the 192D cluster-prob Hopfield pipeline across descriptor variants."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import plan, run_artifact
from viper.cloud import ViperCloud
from viper.execution.results import RunResult
from viper.references import GcsStageResultSnapshotRef, GitFileRef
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
    Cluster64VariantSpec,
    declare_cluster64_hopfield_experiment,
)
from rico.files import write_bytes_atomic
from rico.paths import CanonicalWorkspacePaths as Paths
from rico.paths import require_canonical_input
from rico.plans.priors.multiplex_diffusion import (
    MultiplexSourceArtifacts,
    declare_multiplex_diffusion_experiment,
)

# Run all variants by default; pass --variants to select a subset
DEFAULT_VARIANTS: tuple[str, ...] = tuple(CLUSTER64_VARIANTS.keys())
EVALUATION_REPORT_PATH = Path(
    "artifacts/evaluate_hopfield/evaluation_report/hopfield/evaluation/pearson_delta.json"
)


def _run_directory(root: Path, result_path: Path) -> Path:
    """Return the local run directory containing one resolved run record."""
    return (
        result_path.parent if result_path.is_absolute() else root / result_path.parent
    )


def _find_pearson_delta_report(root: Path, result: RunResult) -> Path | None:
    """Find the Hopfield PearsonDelta report in the run tree or local VIPER store."""
    reports = sorted(_run_directory(root, result.path).glob("**/pearson_delta.json"))
    if reports:
        return reports[0]

    for stage in result.latest_attempt.resolved_stages:
        if stage.stage_id != "evaluate_hopfield":
            continue
        snapshot = stage.snapshot
        if snapshot.kind != "local":
            continue
        stage_path = Path(stage.resolved_spec.path)
        run_snapshot_root = stage_path.parents[2]
        report = (
            Path(snapshot.workspace)
            / snapshot.store
            / snapshot.commit
            / run_snapshot_root
            / EVALUATION_REPORT_PATH
        )
        if report.exists():
            return report
    return None


def _cloud_report_source(snapshot: GcsStageResultSnapshotRef, path: str) -> str:
    """Render a GCS snapshot member as a readable remote source path."""
    return (
        f"gcs://{snapshot.bucket}/{snapshot.prefix}/{snapshot.owner}/"
        f"{snapshot.workspace}/{snapshot.revision}/{path}"
    )


def _load_pearson_delta_report(
    root: Path, result: RunResult
) -> tuple[dict[str, Any], str] | None:
    """Load the Hopfield PearsonDelta report from local files or cloud snapshots."""
    report_path = _find_pearson_delta_report(root, result)
    if report_path is not None:
        return json.loads(report_path.read_text(encoding="utf-8")), _repo_relative(
            root, report_path
        )

    for stage in result.latest_attempt.resolved_stages:
        if stage.stage_id != "evaluate_hopfield":
            continue
        snapshot = stage.snapshot
        if snapshot.kind != "gcs":
            continue
        stage_path = Path(stage.resolved_spec.path)
        run_snapshot_root = stage_path.parents[2]
        report_path_string = (run_snapshot_root / EVALUATION_REPORT_PATH).as_posix()
        cloud = ViperCloud.for_snapshot(root, snapshot)
        identities = {
            identity.path: identity for identity in cloud.list_files(snapshot)
        }
        identity = identities.get(report_path_string)
        if identity is None:
            continue
        raw = cloud.fetch(cloud.file_ref(snapshot, identity.path))
        if (
            len(raw) != identity.bytes
            or hashlib.sha256(raw).hexdigest() != identity.sha256
        ):
            raise ValueError("remote PearsonDelta report identity changed")
        return json.loads(raw.decode("utf-8")), _cloud_report_source(
            snapshot, identity.path
        )
    return None


def _repo_relative(root: Path, path: Path) -> str:
    """Return one path relative to the repository root when possible."""
    absolute = path if path.is_absolute() else root / path
    try:
        return absolute.relative_to(root).as_posix()
    except ValueError:
        return absolute.as_posix()


def _write_new_or_same(path: Path, raw: bytes) -> None:
    """Write a local benchmark file without replacing different evidence."""
    if path.exists():
        if path.read_bytes() == raw:
            return
        raise FileExistsError(
            f"benchmark file already exists with different bytes: {path}"
        )
    write_bytes_atomic(path, raw)


def _cluster64_benchmark_dir(root: Path, result_path: Path) -> Path:
    """Return the local benchmark directory for one cluster64 run."""
    run_directory = _run_directory(root, result_path)
    relative_run = run_directory.relative_to(root)
    parts = relative_run.parts
    if len(parts) != 5 or parts[0] != "experiments" or parts[2] != "runs":
        raise ValueError(
            "cluster64 run path is outside experiments/<id>/runs/<variant>/<run>"
        )
    _, experiment_id, _, variant_id, run_id = parts
    return (
        root
        / "benchmarks"
        / "cluster64_hopfield"
        / "runs"
        / experiment_id
        / variant_id
        / run_id
    )


def _write_cluster64_benchmark_record(
    root: Path,
    *,
    variant_id: str,
    variant_spec: Cluster64VariantSpec,
    result: RunResult,
    report_source: str,
    report: dict[str, Any],
) -> Path:
    """Write the local cluster64 benchmark manifest and score report."""
    benchmark_dir = _cluster64_benchmark_dir(root, result.path)
    benchmark_report = benchmark_dir / "pearson_delta.json"
    _write_new_or_same(
        benchmark_report,
        (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(),
    )
    score = report.get("candidate", {}).get("pearson_delta")
    record = {
        "schema_version": 1,
        "benchmark_id": "cluster64_hopfield",
        "variant_id": variant_id,
        "run_id": result.path.parent.name,
        "status": result.status,
        "resolved_run": _repo_relative(root, result.path),
        "selected_model": {
            "stage_id": "train_hopfield",
            "artifact_name": "model",
        },
        "score_report": _repo_relative(root, benchmark_report),
        "source_score_report": report_source,
        "metric": {
            "metric_id": "hold_pearson_delta",
            "value": score,
            "surface": report.get("scoring_surface"),
            "function": report.get("scoring_function"),
        },
        "parameters": {
            "descriptor": variant_spec.desc.model_dump(mode="python"),
            "inference": variant_spec.infer.model_dump(mode="python"),
        },
    }
    benchmark_yaml = benchmark_dir / "benchmark.yaml"
    _write_new_or_same(
        benchmark_yaml,
        yaml.safe_dump(record, sort_keys=False).encode(),
    )
    return benchmark_yaml


def execute_cluster64_pipeline(
    root: Path,
    device_type: str = "cpu",
    variant_keys: tuple[str, ...] | None = None,
    experiment_id: str = "k562_cluster64_hopfield_v6",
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
        gene_catalog=require_canonical_input(
            root, "gene_catalog", Paths.GENE_CATALOG, "training"
        ),
        gene_family=require_canonical_input(
            root, "gene_family", Paths.PRIOR_GENE_FAMILY, "training"
        ),
        protein_domains=require_canonical_input(
            root, "protein_domains", Paths.PRIOR_PROTEIN_DOMAINS, "training"
        ),
        subcellular=require_canonical_input(
            root, "subcellular", Paths.PRIOR_SUBCELLULAR, "training"
        ),
        corum=require_canonical_input(root, "corum", Paths.PRIOR_CORUM, "training"),
        pathway_hallmark=require_canonical_input(
            root, "pathway_hallmark", Paths.PRIOR_PATHWAY_HALLMARK, "training"
        ),
        ppi_spectral=require_canonical_input(
            root, "ppi_spectral", Paths.PRIOR_PPI_SPECTRAL, "training"
        ),
        joung_tfatlas=require_canonical_input(
            root, "joung_tfatlas", Paths.PRIOR_JOUNG_TFATLAS, "training"
        ),
        split_identity=require_canonical_input(
            root, "split_identity", Paths.SPLIT_IDENTITY, "training"
        ),
        coefficient_targets=require_canonical_input(
            root, "coefficient_targets", Paths.COEFFICIENT_TARGETS, "training"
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

    hopfield_sources = Cluster64HopfieldSources(
        ctrl19_holdout=require_canonical_input(
            root, "ctrl19_holdout", Paths.CTRL19_HOLDOUT, "training"
        ),
        family64=run_artifact(
            multiplex_result.reference,
            StageArtifactRef(
                stage_id="build_multiplex_family64", artifact_name="prior"
            ),
            path="inputs/hopfield/family64.npz",
            data_role="training",
        ),
        response_targets=require_canonical_input(
            root, "response_targets", Paths.RESPONSE_TARGET_BUNDLE, "training"
        ),
        response_targets_metadata=require_canonical_input(
            root,
            "response_targets_metadata",
            Paths.RESPONSE_TARGET_BUNDLE_JSON,
            "training",
        ),
        scoring_truth=require_canonical_input(
            root, "scoring_truth", Paths.GLOBAL_CONTROL_SCORING_TRUTH, "benchmark"
        ),
    )

    selected = variant_keys if variant_keys is not None else DEFAULT_VARIANTS
    hopfield_experiment = declare_cluster64_hopfield_experiment(
        hopfield_sources,
        device=device_type,  # type: ignore[arg-type]
        variant_keys=selected,
        experiment_id=experiment_id,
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
        hopfield_run_ids[var_id] = run_id
        print(f"  Run ID: {run_id}")
        print(f"  Status: {result.status}")

        loaded_report = _load_pearson_delta_report(root, result)
        if loaded_report is not None:
            rep, report_source = loaded_report
            val = rep.get("candidate", {}).get("pearson_delta", float("nan"))
            variant_scores[var_id] = val
            variant_reports[var_id] = rep
            benchmark_path = _write_cluster64_benchmark_record(
                root,
                variant_id=var_id,
                variant_spec=CLUSTER64_VARIANTS[var_id],
                result=result,
                report_source=report_source,
                report=rep,
            )
            print(f"  Holdout Pearson Delta: {val:.6f}")
            print(f"  Local Benchmark: {_repo_relative(root, benchmark_path)}")

    print("\n=======================================================")
    print("192D CLUSTER-PROB HOPFIELD VARIANT COMPARISON:")
    print(f"  Multiplex Prior Run ID: {multiplex_run_id}")
    print("-------------------------------------------------------")
    for var_id, score in sorted(variant_scores.items(), key=lambda x: -x[1]):
        run_id_str = hopfield_run_ids.get(var_id, "unknown")
        print(
            f"  * {var_id:<38} (Run {run_id_str[:10]}...): Pearson Delta = {score:.6f}"
        )
    print("=======================================================\n")

    return {
        "multiplex_run_id": multiplex_run_id,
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
        "--experiment-id",
        default="k562_cluster64_hopfield_v6",
        help="Experiment directory to author, e.g. k562_cluster64_hopfield_v7",
    )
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
        experiment_id=args.experiment_id,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
