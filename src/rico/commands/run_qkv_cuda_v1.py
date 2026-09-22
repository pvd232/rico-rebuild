"""Run asymmetric QKV retrieval from frozen successful CUDA-v1 artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import plan, run_artifact
from viper.benchmark import at_least, benchmark
from viper.references import GitFileRef, GitSource, ResolvedRunRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.commands.run_cluster64_hopfield import (
    _load_pearson_delta_report,
    _publish_scoring_truth,
)
from rico.experiments.hopfield import HOLD_PEARSON_DELTA
from rico.experiments.qkv_graph import QKVGraphSources, declare_qkv_graph_experiment
from rico.stages.qkv_graph import QKVTrainConfig


FROZEN_DESCRIPTOR_RUN = ResolvedRunRef.model_validate(
    {
        "sha256": "8ed074e7dc97b73bda5165fe3f64229376946bf096bdc26860b1f7ab56504771",
        "bytes": 1105,
        "stored_at": {
            "kind": "gcs",
            "bucket": "mantra-mlfg-prod-uscentral1-8e7a",
            "prefix": "viper",
            "owner": "pvd232",
            "workspace": "rico_rebuild",
            "revision": "7490ed7f76f40ffad9559a6ab4cacd42568d5b7c029da5a04a756acd8824c523",
            "path": (
                "experiments/rico_rotation_free_cuda_v1_hopfield/runs/"
                "cluster64_unrotated_direct_whiten_svd64_fit_only_mps_k1600/"
                "01M344XM7V5FYK989M8W0S1A7T/resolved.yaml"
            ),
        },
        "kind": "resolved_run",
    }
)

FROZEN_RESPONSE_RUN = ResolvedRunRef.model_validate(
    {
        "sha256": "0d26cce50c3331b717b7db4309e8afbd8c6dd6b1e97b1768758cac865e73c53a",
        "bytes": 1034,
        "stored_at": {
            "kind": "gcs",
            "bucket": "mantra-mlfg-prod-uscentral1-8e7a",
            "prefix": "viper",
            "owner": "pvd232",
            "workspace": "rico_rebuild",
            "revision": "757c66eba8070736667906c859c71ebd24ab8327fad600ff930af439f7a545e7",
            "path": (
                "experiments/k562_response_target_bundle_dynamic_control_state/"
                "runs/canonical/01M344VR2EWNEAZCD7HM9E88A3/resolved.yaml"
            ),
        },
        "kind": "resolved_run",
    }
)


def _environment(source: GitSource) -> LocalEnvSpec:
    return LocalEnvSpec(
        compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )


def execute(root: Path) -> dict[str, object]:
    """Execute only QKV train/eval; all expensive upstream geometry is frozen."""
    source = read_source(root)
    environment = _environment(source)

    descriptors = run_artifact(
        FROZEN_DESCRIPTOR_RUN,
        StageArtifactRef(
            stage_id="build_cluster64_descriptors",
            artifact_name="cluster64_descriptors",
        ),
        path="inputs/frozen_cuda_v1/cluster64_descriptors.npz",
        data_role="training",
    )
    response_targets = run_artifact(
        FROZEN_RESPONSE_RUN,
        StageArtifactRef(
            stage_id="build_response_target_bundle",
            artifact_name="response_target_bundle",
        ),
        path="inputs/frozen_cuda_v1/response_target_bundle.npz",
        data_role="training",
    )
    response_metadata = run_artifact(
        FROZEN_RESPONSE_RUN,
        StageArtifactRef(
            stage_id="build_response_target_bundle",
            artifact_name="response_target_bundle_metadata",
        ),
        path="inputs/frozen_cuda_v1/response_target_bundle.json",
        data_role="training",
    )
    benchmark_test, scoring_truth = _publish_scoring_truth(
        root,
        source,
        environment,
    )


    experiment = declare_qkv_graph_experiment(
        QKVGraphSources(
            cluster64_descriptors=descriptors,
            response_targets=response_targets,
            response_targets_metadata=response_metadata,
            scoring_truth=scoring_truth,
            benchmark_test=benchmark_test,
        ),
        config=QKVTrainConfig(device="cuda"),
        experiment_id="rico_rotation_free_cuda_v1_qkv",
    )
    selected_benchmark = benchmark(
        benchmark_id="rico_rotation_free_cuda_v1_qkv_benchmark",
        eval_id="qkv_graph",
        test=benchmark_test,
        splits={"scoring_truth": scoring_truth},
        metrics=(HOLD_PEARSON_DELTA,),
        criteria=(at_least(HOLD_PEARSON_DELTA, 0.0),),
    )
    result = execution.run(
        plan(
            experiment=experiment,
            benchmark=selected_benchmark,
            source=source,
            env=environment,
        ),
        repository_root=root,
    )
    if result.status != "succeeded":
        raise RuntimeError(f"QKV experiment failed: {result.status}")

    loaded = _load_pearson_delta_report(root, result)
    if loaded is None:
        raise RuntimeError("QKV run succeeded without a PearsonDelta report")
    report, report_source = loaded
    score = float(report["candidate"]["pearson_delta"])
    payload: dict[str, object] = {
        "run_id": result.path.parent.name,
        "pearson_delta": score,
        "report": report_source,
        "frozen_descriptor_run": (
            "rico_rotation_free_cuda_v1_hopfield/"
            "cluster64_unrotated_direct_whiten_svd64_fit_only_mps_k1600/"
            "01M344XM7V5FYK989M8W0S1A7T"
        ),
        "frozen_response_run": "01M344VR2EWNEAZCD7HM9E88A3",
        "recomputed_direct_svd": False,
    }
    print(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    execute(args.root.resolve())


if __name__ == "__main__":
    main()
