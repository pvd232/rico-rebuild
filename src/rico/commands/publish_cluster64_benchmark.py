"""Publish an official two-run VIPER benchmark for the cluster64 Hopfield model.

Top-level functions:
    `execute_official_cluster64_benchmark` runs the benchmark input publisher,
    regenerated ctrl19, the benchmarked Hopfield candidate, and VIPER's
    independent confirmation.
    `main` parses CLI arguments and prints the benchmark result location.

Example:
    python -m rico.commands.publish_cluster64_benchmark \
      --root . \
      --device cuda \
      --ctrl-clusters 64 \
      --experiment-id k562_cluster64_hopfield_v12_official_k064_whitened \
      --ctrl-experiment-id k562_control_state_holdout_official_k064_whitened
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal, cast

from viper import execution
from viper.artifacts import ArtifactPointer, StageArtifactRef
from viper.authoring import (
    StageInputDraft,
    experiment,
    plan,
    replicate,
    run_artifact,
    stage,
    variant,
)
from viper.authoring import input as viper_input
from viper.benchmark import RunArtifactDraft, at_least, benchmark
from viper.execution._source import RunFetcher
from viper.inputs import StoredInputRef
from viper.outputs import StageOutputs, output
from viper.references import GitFileRef, GitSource, ResolvedArtifactPointerRef
from viper.repository import read_source
from viper.runtime import (
    CPUComputeSpec,
    CUDAComputeSpec,
    LocalEnvSpec,
    observe_python_env,
)
from viper.serialization import parse_yaml_bytes
from viper.storage import LocalArtifactStore

from rico.artifact_loaders.path_file import load as load_path
from rico.commands.run_ctrl19_substitution_hopfield import (
    DEFAULT_BASELINE_CONFIG,
    _load_yaml_mapping,
    _variant_from_baseline,
    load_baseline_family64,
)
from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig
from rico.experiments.cluster64_hopfield import (
    CLUSTER64_VARIANTS,
    Cluster64HopfieldSources,
    Cluster64VariantSpec,
    declare_cluster64_hopfield_experiment,
)
from rico.experiments.hopfield import HOLD_PEARSON_DELTA
from rico.paths import CanonicalWorkspacePaths as Paths
from rico.paths import require_canonical_input
from rico.plans.ctrl19_holdout import ctrl19_holdout_plan
from rico.stages.benchmark_inputs import publish_scoring_truth


def _environment(root: Path, device: Literal["cpu", "cuda", "mps"]) -> LocalEnvSpec:
    source = read_source(root)
    compute = (
        CUDAComputeSpec(model="NVIDIA L4", count=1)
        if device == "cuda"
        else CPUComputeSpec()
    )
    return LocalEnvSpec(
        compute=compute,
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )


def _scoring_truth_artifact(
    root: Path, source: GitSource, env: LocalEnvSpec
) -> tuple[RunArtifactDraft, RunArtifactDraft]:
    scoring_truth_stage = stage(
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
        plan(experiment=scoring_truth_experiment, source=source, env=env),
        repository_root=root,
    )
    if result.status != "succeeded":
        raise RuntimeError(f"benchmark input publication failed: {result.status}")
    artifact = StageArtifactRef(
        stage_id="publish_scoring_truth",
        artifact_name="scoring_truth",
    )
    test = run_artifact(
        result.reference,
        artifact,
        path="inputs/benchmarks/cluster64_hopfield/test/global_control_scoring_truth.npz",
        data_role="benchmark",
    )
    scoring_truth = run_artifact(
        result.reference,
        artifact,
        path="inputs/benchmarks/cluster64_hopfield/splits/scoring_truth.npz",
        data_role="benchmark",
    )
    return test, scoring_truth


def _stored_artifact_input(
    *,
    root: Path,
    run_resolved: Path,
    stage_id: str,
    input_name: str,
) -> RunArtifactDraft | StageInputDraft:
    run_path = run_resolved if run_resolved.is_absolute() else root / run_resolved
    stage_spec = run_path.parent / "stages" / stage_id / "spec.yaml"
    stage = _load_yaml_mapping(stage_spec)
    inputs = stage.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError(f"stage spec is missing inputs: {stage_spec}")
    selected = inputs.get(input_name)
    if not isinstance(selected, dict):
        raise ValueError(f"stage spec is missing {input_name} input: {stage_spec}")
    if selected.get("kind") == "external":
        source = selected.get("source")
        if not isinstance(source, dict) or source.get("kind") != "local":
            raise ValueError(f"{input_name} input is not a local external input")
        path = source.get("path")
        if not isinstance(path, str):
            raise ValueError(f"{input_name} local external input is missing a path")
        data_role = selected.get("data_role")
        if not isinstance(data_role, str):
            raise ValueError(f"{input_name} local external input is missing data_role")
        if data_role not in {"training", "validation", "eval", "benchmark"}:
            raise ValueError(f"{input_name} local external input has invalid data_role")
        return viper_input(
            input_name,
            path=path,
            data_role=cast(
                Literal["training", "validation", "eval", "benchmark"],
                data_role,
            ),
        )
    stored = StoredInputRef.model_validate(selected)
    if stored.kind != "stored":
        raise ValueError(f"{input_name} input is not a stored artifact pointer")
    fetcher = RunFetcher(root, LocalArtifactStore(root), "")
    if isinstance(stored.pointer, ResolvedArtifactPointerRef):
        pointer_raw = fetcher.read_verified(stored.pointer)
    else:
        pointer_raw = fetcher(stored.pointer)
    pointer = ArtifactPointer.model_validate(parse_yaml_bytes(pointer_raw))
    return run_artifact(
        pointer.run,
        pointer.artifact,
        path=stored.path,
        data_role=stored.data_role,
    )


def execute_official_cluster64_benchmark(
    *,
    root: Path,
    baseline_config: Path,
    ctrl19_source_run: Path | None,
    experiment_id: str,
    ctrl_experiment_id: str,
    device: Literal["cpu", "cuda", "mps"],
    ctrl_clusters: int,
    ctrl_cluster_whitening: bool,
    threshold: float,
    fit_only_encoder: bool = False,
    encoder_topk: int | None = None,
    benchmark_id: str = "cluster64_hopfield",
) -> dict[str, Any]:
    """Run and publish one official VIPER benchmark result."""
    root = root.resolve()
    baseline_path = (
        baseline_config if baseline_config.is_absolute() else root / baseline_config
    )
    source = read_source(root)
    env = _environment(root, device)
    ctrl_device: Literal["cpu", "cuda"] = "cuda" if device == "cuda" else "cpu"
    baseline = _load_yaml_mapping(baseline_path)
    variant_id = _variant_from_baseline(baseline)
    base_variant = CLUSTER64_VARIANTS[variant_id]
    descriptor_dimensions = ctrl_clusters + 64 + 64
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
    variant_spec = Cluster64VariantSpec(
        desc=base_variant.desc.model_copy(
            update={
                "cluster_dimensions": ctrl_clusters,
                "dimensions": descriptor_dimensions,
            }
        ),
        svd_refine=(
            None
            if base_variant.svd_refine is None
            else base_variant.svd_refine.model_copy(
                update={
                    "response_svd_start": ctrl_clusters,
                    "response_svd_end": ctrl_clusters + 64,
                    "expected_dimensions": descriptor_dimensions,
                }
            )
        ),
        train=base_variant.train.model_copy(update=training_update),
        infer=base_variant.infer,
    )
    family64 = load_baseline_family64(root, baseline_path)
    benchmark_test, scoring_truth = _scoring_truth_artifact(root, source, env)

    ctrl_result_path: Path | None = None
    if ctrl19_source_run is None:
        ctrl_plan = ctrl19_holdout_plan(
            control_state=viper_input(
                "control_state",
                path="inputs/control_state/control_state.npz",
                data_role="training",
            ),
            perturbation_splits=require_canonical_input(
                root, "perturbation_splits", Paths.PERTURBATION_SPLITS, "training"
            ),
            family64=family64,
            source=source,
            env=env,
            config=Ctrl19HoldoutConfig(
                device=ctrl_device,
                clusters=ctrl_clusters,
                cluster_whitening=ctrl_cluster_whitening,
            ),
            experiment_id=ctrl_experiment_id,
        )
        ctrl_result = execution.run(ctrl_plan, repository_root=root)
        if ctrl_result.status != "succeeded":
            raise RuntimeError(
                f"ctrl19 benchmark input run failed: {ctrl_result.status}"
            )
        ctrl_result_path = ctrl_result.path
        ctrl19 = run_artifact(
            ctrl_result.reference,
            StageArtifactRef(
                stage_id="predict_ctrl19_holdout",
                artifact_name="ctrl19_holdout",
            ),
            path="inputs/control_state/ctrl19_holdout.npz",
            data_role="training",
        )
    else:
        ctrl19 = _stored_artifact_input(
            root=root,
            run_resolved=ctrl19_source_run,
            stage_id="build_cluster64_descriptors",
            input_name="ctrl19_holdout",
        )
    sources = Cluster64HopfieldSources(
        ctrl19_holdout=ctrl19,
        family64=family64,
        gene_catalog=require_canonical_input(
            root, "gene_catalog", Paths.GENE_CATALOG, "training"
        ),
        ppi_spectral=require_canonical_input(
            root, "ppi_spectral", Paths.PRIOR_PPI_SPECTRAL, "training"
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
        scoring_truth=scoring_truth,
        benchmark_test=benchmark_test,
    )
    experiment = declare_cluster64_hopfield_experiment(
        sources,
        device=device,
        variant_keys=(variant_id,),
        experiment_id=experiment_id,
        variant_specs={variant_id: variant_spec},
    )
    selected_benchmark = benchmark(
        benchmark_id=benchmark_id,
        eval_id="cluster64_hopfield",
        test=benchmark_test,
        splits={"scoring_truth": scoring_truth},
        metrics=(HOLD_PEARSON_DELTA,),
        criteria=(at_least(HOLD_PEARSON_DELTA, threshold),),
    )
    candidate = execution.run(
        plan(
            experiment=experiment,
            variant=variant_id,
            benchmark=selected_benchmark,
            source=source,
            env=env,
        ),
        repository_root=root,
    )
    if candidate.status != "succeeded":
        raise RuntimeError(f"benchmark candidate run failed: {candidate.status}")
    benchmark_result = execution.benchmark(
        root,
        candidate.path,
        root / "benchmarks" / f"{benchmark_id}.spec.yaml",
    )
    return {
        "candidate_run": str(candidate.path.relative_to(root)),
        "benchmark_result": str(benchmark_result.path.relative_to(root)),
        "benchmark_status": benchmark_result.status,
        "ctrl19_run": (
            str(ctrl_result_path.relative_to(root))
            if ctrl_result_path is not None
            else str(ctrl19_source_run)
        ),
        "threshold": threshold,
        "benchmark_id": benchmark_id,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publish an official VIPER cluster64_hopfield benchmark."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--baseline-config", type=Path, default=DEFAULT_BASELINE_CONFIG)
    parser.add_argument("--ctrl19-source-run", type=Path)
    parser.add_argument(
        "--experiment-id",
        default="k562_cluster64_hopfield_v12_official_k064_whitened",
    )
    parser.add_argument(
        "--ctrl-experiment-id",
        default="k562_control_state_holdout_official_k064_whitened",
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--ctrl-clusters", type=int, default=64)
    parser.add_argument(
        "--ctrl-cluster-whitening",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--threshold", type=float, default=0.576)
    parser.add_argument("--fit-only-encoder", action="store_true")
    parser.add_argument("--encoder-topk", type=int)
    parser.add_argument("--benchmark-id", default="cluster64_hopfield")
    return parser


def main() -> None:
    args = _parser().parse_args()
    result = execute_official_cluster64_benchmark(
        root=args.root,
        baseline_config=args.baseline_config,
        ctrl19_source_run=args.ctrl19_source_run,
        experiment_id=args.experiment_id,
        ctrl_experiment_id=args.ctrl_experiment_id,
        device=args.device,
        ctrl_clusters=args.ctrl_clusters,
        ctrl_cluster_whitening=args.ctrl_cluster_whitening,
        threshold=args.threshold,
        fit_only_encoder=args.fit_only_encoder,
        encoder_topk=args.encoder_topk,
        benchmark_id=args.benchmark_id,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
