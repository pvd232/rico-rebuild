"""Run a control19-substitution Hopfield experiment from a baseline config.

This command reads a checked-in `cluster64_hopfield` baseline config, rebuilds
`ctrl19_holdout` with the current control-state code, and runs the same
variant with the baseline's non-descendant artifacts held fixed.

Top-level functions:
    `load_baseline_family64` verifies the baseline's stored family64 pointer.
    `execute_ctrl19_substitution` runs ctrl19 generation and downstream Hopfield.
    `main` parses CLI arguments and prints a compact run summary.

Example:
    python -m rico.commands.run_ctrl19_substitution_hopfield \
      --root . \
      --baseline-config benchmarks/cluster64_hopfield.baseline.yaml \
      --experiment-id k562_cluster64_hopfield_v9_ctrl19_substitution \
      --ctrl-experiment-id k562_control_state_holdout_ctrl19_substitution
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from viper import execution
from viper.artifacts import ArtifactPointer, StageArtifactRef
from viper.authoring import input as viper_input
from viper.authoring import plan, run_artifact
from viper.benchmark import RunArtifactDraft
from viper.execution._source import RunFetcher
from viper.inputs import StoredInputRef
from viper.references import GitFileRef, ResolvedArtifactPointerRef
from viper.repository import read_source
from viper.runtime import (
    CPUComputeSpec,
    CUDAComputeSpec,
    LocalEnvSpec,
    observe_python_env,
)
from viper.serialization import parse_yaml_bytes
from viper.storage import LocalArtifactStore

from rico.commands.run_cluster64_hopfield import _load_pearson_delta_report
from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig
from rico.experiments.cluster64_hopfield import (
    CLUSTER64_VARIANTS,
    Cluster64HopfieldSources,
    Cluster64VariantSpec,
    declare_cluster64_hopfield_experiment,
)
from rico.paths import CanonicalWorkspacePaths as Paths
from rico.paths import require_canonical_input
from rico.plans.ctrl19_holdout import ctrl19_holdout_plan

DEFAULT_BASELINE_CONFIG = Path("benchmarks/cluster64_hopfield.baseline.yaml")


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected YAML mapping at {path}")
    return value


def _baseline_run_dir(root: Path, baseline: dict[str, Any]) -> Path:
    resolved_run = baseline.get("resolved_run")
    if not isinstance(resolved_run, str):
        raise ValueError("baseline config is missing resolved_run")
    run_dir = (root / resolved_run).parent
    if not run_dir.is_dir():
        raise FileNotFoundError(
            f"baseline resolved run directory is missing: {run_dir}"
        )
    return run_dir


def _variant_from_baseline(baseline: dict[str, Any]) -> str:
    variant_id = baseline.get("variant_id")
    if not isinstance(variant_id, str):
        raise ValueError("baseline config is missing variant_id")
    if variant_id not in CLUSTER64_VARIANTS:
        raise ValueError(f"unknown cluster64 variant in baseline config: {variant_id}")
    return variant_id


def _stored_family64_input(root: Path, baseline: dict[str, Any]) -> StoredInputRef:
    stage_spec = (
        _baseline_run_dir(root, baseline)
        / "stages"
        / ("build_cluster64_descriptors/spec.yaml")
    )
    stage = _load_yaml_mapping(stage_spec)
    inputs = stage.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError(f"stage spec is missing inputs: {stage_spec}")
    family64 = inputs.get("family64")
    if not isinstance(family64, dict):
        raise ValueError(f"baseline stage spec is missing family64 input: {stage_spec}")
    stored = StoredInputRef.model_validate(family64)
    if stored.kind != "stored":
        raise ValueError("baseline family64 input is not a stored artifact pointer")
    return stored


def load_baseline_family64(root: Path, baseline_config: Path) -> RunArtifactDraft:
    """Return the family64 artifact selected by one baseline's stored pointer."""
    baseline = _load_yaml_mapping(baseline_config)
    if baseline.get("pipeline_id") != "cluster64_hopfield":
        raise ValueError("baseline config must describe cluster64_hopfield")
    stored = _stored_family64_input(root, baseline)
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


def execute_ctrl19_substitution(
    *,
    root: Path,
    baseline_config: Path,
    experiment_id: str,
    ctrl_experiment_id: str,
    device: Literal["cpu", "cuda", "mps"] = "cpu",
    ctrl_clusters: int = 64,
    ctrl_cluster_whitening: bool = True,
) -> dict[str, Any]:
    """Run current ctrl19 generation followed by the benchmarked cluster64 variant."""
    root = root.resolve()
    baseline_path = (
        baseline_config if baseline_config.is_absolute() else root / baseline_config
    )
    baseline = _load_yaml_mapping(baseline_path)
    variant_id = _variant_from_baseline(baseline)
    base_variant = CLUSTER64_VARIANTS[variant_id]
    descriptor_dimensions = ctrl_clusters + 64 + 64
    variant_spec = Cluster64VariantSpec(
        desc=base_variant.desc.model_copy(
            update={
                "cluster_dimensions": ctrl_clusters,
                "dimensions": descriptor_dimensions,
            }
        ),
        infer=base_variant.infer,
    )
    source = read_source(root)
    env = _environment(root, device)
    ctrl_device: Literal["cpu", "cuda"] = "cuda" if device == "cuda" else "cpu"
    family64 = load_baseline_family64(root, baseline_path)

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
        raise RuntimeError(f"ctrl19 substitution run failed: {ctrl_result.status}")

    ctrl19 = run_artifact(
        ctrl_result.reference,
        StageArtifactRef(
            stage_id="predict_ctrl19_holdout",
            artifact_name="ctrl19_holdout",
        ),
        path="inputs/control_state/ctrl19_holdout.npz",
        data_role="training",
    )

    hopfield_sources = Cluster64HopfieldSources(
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
        scoring_truth=require_canonical_input(
            root, "scoring_truth", Paths.GLOBAL_CONTROL_SCORING_TRUTH, "benchmark"
        ),
    )
    experiment = declare_cluster64_hopfield_experiment(
        hopfield_sources,
        device=device,
        variant_keys=(variant_id,),
        experiment_id=experiment_id,
        variant_specs={variant_id: variant_spec},
    )
    hopfield_plan = plan(
        experiment=experiment,
        variant=variant_id,
        source=source,
        env=env,
    )
    hopfield_result = execution.run(hopfield_plan, repository_root=root)
    loaded_report = _load_pearson_delta_report(root, hopfield_result)
    score = None
    report_source = None
    if loaded_report is not None:
        report, report_source = loaded_report
        score = report.get("candidate", {}).get("pearson_delta")
    return {
        "baseline_config": str(baseline_path.relative_to(root)),
        "baseline_id": baseline.get("baseline_id"),
        "variant_id": variant_id,
        "ctrl_clusters": ctrl_clusters,
        "ctrl_cluster_whitening": ctrl_cluster_whitening,
        "ctrl19_run": str(ctrl_result.path.relative_to(root)),
        "ctrl19_status": ctrl_result.status,
        "hopfield_run": str(hopfield_result.path.relative_to(root)),
        "hopfield_status": hopfield_result.status,
        "pearson_delta": score,
        "report_source": report_source,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a ctrl19 substitution from a cluster64 baseline config."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--baseline-config", type=Path, default=DEFAULT_BASELINE_CONFIG)
    parser.add_argument(
        "--experiment-id",
        default="k562_cluster64_hopfield_v9_ctrl19_substitution",
        help="Downstream Hopfield experiment directory for this substitution run.",
    )
    parser.add_argument(
        "--ctrl-experiment-id",
        default="k562_control_state_holdout_ctrl19_substitution",
        help="Control-state experiment directory for the regenerated ctrl19 artifact.",
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--ctrl-clusters", type=int, default=64)
    parser.add_argument(
        "--ctrl-cluster-whitening",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    result = execute_ctrl19_substitution(
        root=args.root,
        baseline_config=args.baseline_config,
        experiment_id=args.experiment_id,
        ctrl_experiment_id=args.ctrl_experiment_id,
        device=args.device,
        ctrl_clusters=args.ctrl_clusters,
        ctrl_cluster_whitening=args.ctrl_cluster_whitening,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
