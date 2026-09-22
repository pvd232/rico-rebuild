"""Execute the 192D cluster-prob Hopfield pipeline across descriptor variants."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import experiment, plan, replicate, run_artifact, variant
from viper.authoring import input as viper_input
from viper.authoring import stage as viper_stage
from viper.benchmark import RunArtifactDraft
from viper.cloud import ViperCloud
from viper.execution.results import RunResult
from viper.outputs import StageOutputs, output
from viper.references import GcsStageResultSnapshotRef, GitFileRef, GitSource
from viper.repository import read_source
from viper.runtime import (
    CPUComputeSpec,
    CUDAComputeSpec,
    LocalEnvSpec,
    observe_python_env,
)

from rico.artifact_loaders.path_file import load as load_path
from rico.experiments.cluster64_hopfield import (
    CLUSTER64_VARIANTS,
    Cluster64HopfieldSources,
    Cluster64VariantSpec,
    declare_cluster64_hopfield_experiment,
)
from rico.paths import CanonicalWorkspacePaths as Paths
from rico.paths import require_canonical_input
from rico.plans.priors.multiplex_diffusion import (
    MultiplexSourceArtifacts,
    declare_multiplex_diffusion_experiment,
)
from rico.stages.benchmark_inputs import publish_scoring_truth

# Run all variants by default; pass --variants to select a subset
DEFAULT_VARIANTS: tuple[str, ...] = tuple(CLUSTER64_VARIANTS.keys())
EVALUATION_REPORT_PATH = Path(
    "artifacts/evaluate_hopfield/evaluation_report/hopfield/evaluation/pearson_delta.json"
)
DIAGNOSTICS_REPORT_PATH = Path(
    "artifacts/diagnose_hopfield/diagnostics/hopfield/diagnostics/diagnostics.json"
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



def _load_hopfield_diagnostics(
    root: Path, result: RunResult
) -> tuple[dict[str, Any], str] | None:
    """Load diagnostics from local files or the verified cloud stage snapshot."""
    local = sorted(_run_directory(root, result.path).glob("**/diagnostics.json"))
    if local:
        path = local[0]
        return json.loads(path.read_text(encoding="utf-8")), _repo_relative(root, path)

    for stage in result.latest_attempt.resolved_stages:
        if stage.stage_id != "diagnose_hopfield":
            continue
        snapshot = stage.snapshot
        if snapshot.kind == "local":
            stage_path = Path(stage.resolved_spec.path)
            run_snapshot_root = stage_path.parents[2]
            path = (
                Path(snapshot.workspace)
                / snapshot.store
                / snapshot.commit
                / run_snapshot_root
                / DIAGNOSTICS_REPORT_PATH
            )
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8")), path.as_posix()
            continue
        if snapshot.kind != "gcs":
            continue
        stage_path = Path(stage.resolved_spec.path)
        run_snapshot_root = stage_path.parents[2]
        report_path_string = (run_snapshot_root / DIAGNOSTICS_REPORT_PATH).as_posix()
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
            raise ValueError("remote diagnostics report identity changed")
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


def _publish_scoring_truth(
    root: Path, source: GitSource, environment: LocalEnvSpec
) -> tuple[RunArtifactDraft, RunArtifactDraft]:
    """Publish scoring truth once so eval receives a stored benchmark input."""
    scoring_truth_stage = viper_stage(
        publish_scoring_truth,
        stage_id="publish_scoring_truth",
        inputs={
            "scoring_truth": require_canonical_input(
                root,
                "scoring_truth",
                Paths.GLOBAL_CONTROL_SCORING_TRUTH,
                "benchmark",
            )
        },
        outputs=StageOutputs.model_validate(
            {
                "scoring_truth": output(
                    path="inputs/benchmarks/cluster64_hopfield/global_control_scoring_truth.npz",
                    loader=load_path,
                    data_role="benchmark",
                )
            }
        ),
    )
    scoring_truth_experiment = experiment(
        experiment_id="k562_cluster64_hopfield_benchmark_inputs",
        variants=(
            variant(
                "canonical",
                stages=(scoring_truth_stage,),
                estimator=scoring_truth_stage.outputs["scoring_truth"],
            ),
        ),
        replicates=(replicate(seed=123_457),),
    )
    result = execution.run(
        plan(experiment=scoring_truth_experiment, source=source, env=environment),
        repository_root=root,
    )
    if result.status != "succeeded":
        raise RuntimeError(f"benchmark input publication failed: {result.status}")
    artifact = StageArtifactRef(
        stage_id="publish_scoring_truth",
        artifact_name="scoring_truth",
    )
    return (
        run_artifact(
            result.reference,
            artifact,
            path="inputs/benchmarks/cluster64_hopfield/test/global_control_scoring_truth.npz",
            data_role="benchmark",
        ),
        run_artifact(
            result.reference,
            artifact,
            path="inputs/benchmarks/cluster64_hopfield/splits/scoring_truth.npz",
            data_role="benchmark",
        ),
    )


def execute_cluster64_pipeline(
    root: Path,
    device_type: str = "cpu",
    variant_keys: tuple[str, ...] | None = None,
    experiment_id: str = "k562_cluster64_hopfield_v6",
    fit_only_encoder: bool = False,
    encoder_topk: int | None = None,
    response_targets_path: Path | None = None,
    response_targets_metadata_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Multiplex Graph Diffusion + 192D cluster-prob Hopfield pipeline."""
    source = read_source(root)
    compute = (
        CUDAComputeSpec(model="NVIDIA L4", count=1)
        if device_type == "cuda"
        else CPUComputeSpec()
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
    benchmark_test, scoring_truth = _publish_scoring_truth(root, source, environment)

    if (response_targets_path is None) != (response_targets_metadata_path is None):
        raise ValueError(
            "response target bundle and metadata overrides must be supplied together"
        )
    response_targets = (
        viper_input(
            "response_targets",
            path=str(response_targets_path),
            data_role="training",
        )
        if response_targets_path is not None
        else require_canonical_input(
            root, "response_targets", Paths.RESPONSE_TARGET_BUNDLE, "training"
        )
    )
    response_targets_metadata = (
        viper_input(
            "response_targets_metadata",
            path=str(response_targets_metadata_path),
            data_role="training",
        )
        if response_targets_metadata_path is not None
        else require_canonical_input(
            root,
            "response_targets_metadata",
            Paths.RESPONSE_TARGET_BUNDLE_JSON,
            "training",
        )
    )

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
        response_targets=response_targets,
        response_targets_metadata=response_targets_metadata,
        scoring_truth=scoring_truth,
        benchmark_test=benchmark_test,
    )

    selected = variant_keys if variant_keys is not None else DEFAULT_VARIANTS
    variant_specs = None
    if fit_only_encoder or encoder_topk is not None:
        variant_specs = {}
        for variant_key in selected:
            base = CLUSTER64_VARIANTS[variant_key]
            training_update: dict[str, Any] = {}
            if fit_only_encoder:
                training_update.update(
                    {
                        "train_splits": ("fit",),
                        "prediction_memory_splits": ("fit",),
                        "monitor_split": "tune",
                    }
                )
            if encoder_topk is not None:
                training_update.update(
                    {
                        "target_topk": encoder_topk,
                        "prediction_topk": encoder_topk,
                    }
                )
            if fit_only_encoder and encoder_topk is not None:
                training_update["epochs"] = 90
            variant_specs[variant_key] = Cluster64VariantSpec(
                desc=base.desc,
                train=base.train.model_copy(update=training_update),
                infer=base.infer,
            )
    hopfield_experiment = declare_cluster64_hopfield_experiment(
        hopfield_sources,
        device=device_type,  # type: ignore[arg-type]
        variant_keys=selected,
        experiment_id=experiment_id,
        variant_specs=variant_specs,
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
            print(f"  Holdout Pearson Delta: {val:.6f}")
            print(f"  PearsonDelta Report: {report_source}")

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
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--fit-only-encoder", action="store_true")
    parser.add_argument("--encoder-topk", type=int)
    parser.add_argument("--response-targets", type=Path)
    parser.add_argument("--response-targets-metadata", type=Path)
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
        fit_only_encoder=args.fit_only_encoder,
        encoder_topk=args.encoder_topk,
        response_targets_path=args.response_targets,
        response_targets_metadata_path=args.response_targets_metadata,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
