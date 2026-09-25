"""Run strict 176-D one-student Direct MIL on pinned ViperCloud inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from viper import execution
from viper._source import RunFetcher
from viper.artifacts import ArtifactPointer, StageArtifactRef
from viper.authoring import plan, run_artifact
from viper.benchmark import BenchmarkSpec, at_least, benchmark
from viper.execution import resolve_run_reference
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env
from viper.serialization import parse_yaml_bytes
from viper.storage import LocalArtifactStore

from rico.commands.run_cluster64_hopfield import _cloud_backed_reference
from rico.experiments.direct_mil import HOLD_PEARSON_DELTA
from rico.experiments.direct_mil_strict import (
    StrictDirectMILSources,
    declare_strict_direct_mil_experiment,
)


MULTIPLEX_RUN=(
    "viper://pvd232/rico_rebuild@70ad04b37226b62330a3806cbbfd30e66b3448d1f3a4768c66b530f20329597c/"
    "experiments/k562_multiplex_graph_diffusion_and_family64_direct_whiten_scratch_centered/"
    "runs/multiplex_closed_form/01M342B45VQG4ST2Z4B99F5239/resolved.yaml"
)
CTRL19_RUN=(
    "viper://pvd232/rico_rebuild@e3410b0370546f19ab600cbad5fca102955e554eef4fbd2f23b3eee69b118e4a/"
    "experiments/k562_control_state_holdout_unrotated_direct_whiten_scratch_centered/"
    "runs/canonical/01M34Z9Q3G6FXR9N79D0FXC5T8/resolved.yaml"
)
RESPONSE_RUN=(
    "viper://pvd232/rico_rebuild@03f856e58c0dd525ce3cace1e62240315b52a7f768f429e1707f1db7e9a795ec/"
    "experiments/k562_response_target_bundle_dynamic_control_state_direct_whiten_scratch_centered/"
    "runs/canonical/01M3505RBVD06KBSXXWYFAG6SK/resolved.yaml"
)
BENCHMARK_SPEC=Path(
    "benchmarks/cluster64_hopfield_fit_only_control_clusters_direct_whiten.spec.yaml"
)


def _artifact(reference, stage_id: str, name: str, path: str, *, data_role: str="training"):
    return run_artifact(
        reference,
        StageArtifactRef(stage_id=stage_id,artifact_name=name),
        path=path,
        data_role=data_role,
    )


def _run_artifact_from_pointer(root: Path,pointer,*,path: str):
    raw=RunFetcher(root,LocalArtifactStore(root),"").read_verified(pointer)
    artifact_pointer=ArtifactPointer.model_validate(parse_yaml_bytes(raw))
    return run_artifact(
        artifact_pointer.run,
        artifact_pointer.artifact,
        path=path,
        data_role="benchmark",
    )


def _reuse_benchmark_inputs(root: Path):
    spec_path=root/BENCHMARK_SPEC
    spec=BenchmarkSpec.model_validate(
        yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    )
    scoring_truth=spec.splits.get("scoring_truth")
    if scoring_truth is None:
        raise ValueError(f"benchmark spec lacks scoring_truth: {spec_path}")
    return (
        _run_artifact_from_pointer(
            root,
            spec.test,
            path="inputs/direct_mil_strict/benchmark_test.npz",
        ),
        _run_artifact_from_pointer(
            root,
            scoring_truth,
            path="inputs/direct_mil_strict/global_control_scoring_truth.npz",
        ),
    )


def execute(root: Path)->None:
    source=read_source(root)
    environment=LocalEnvSpec(
        compute=CUDAComputeSpec(model="NVIDIA L4",count=1),
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )

    multiplex_ref=resolve_run_reference(root,MULTIPLEX_RUN)
    ctrl19_ref=resolve_run_reference(root,CTRL19_RUN)
    response_ref=resolve_run_reference(root,RESPONSE_RUN)
    benchmark_test,scoring_truth=_reuse_benchmark_inputs(root)

    sources=StrictDirectMILSources(
        family_axes=_artifact(
            multiplex_ref,
            "build_multiplex_family64",
            "prior",
            "inputs/direct_mil_strict/family_axes.npz",
        ),
        ppr_src=_artifact(
            multiplex_ref,
            "build_multiplex_graph_diffusion",
            "ppr_src",
            "inputs/direct_mil_strict/grn_ppr_src.npz",
        ),
        ppr_snk=_artifact(
            multiplex_ref,
            "build_multiplex_graph_diffusion",
            "ppr_snk",
            "inputs/direct_mil_strict/grn_ppr_snk.npz",
        ),
        ripple=_artifact(
            multiplex_ref,
            "build_multiplex_graph_diffusion",
            "ripple",
            "inputs/direct_mil_strict/grn_ripple.npz",
        ),
        response_bundle=_artifact(
            response_ref,
            "build_response_target_bundle",
            "response_target_bundle",
            "inputs/direct_mil_strict/response_target_bundle.npz",
        ),
        ctrl19=_artifact(
            ctrl19_ref,
            "predict_ctrl19_holdout",
            "ctrl19_holdout",
            "inputs/direct_mil_strict/ctrl19_holdout.npz",
        ),
        global_control_scoring_truth=scoring_truth,
        benchmark_test=benchmark_test,
    )
    experiment=declare_strict_direct_mil_experiment(sources)
    selected_benchmark=benchmark(
        benchmark_id="direct_mil_strict_176d_viper_v1",
        eval_id="direct_mil_strict_176d_viper",
        test=benchmark_test,
        splits={"global_control_scoring_truth":scoring_truth},
        metrics=(HOLD_PEARSON_DELTA,),
        criteria=(at_least(HOLD_PEARSON_DELTA,-1.0),),
    )
    result=execution.run(
        plan(
            experiment=experiment,
            variant="strict_176d_one_student",
            benchmark=selected_benchmark,
            source=source,
            env=environment,
        ),
        repository_root=root,
    )
    payload={
        "status":result.status,
        "result_path":str(result.path),
        "reference":result.reference.model_dump(mode="json"),
        "pinned_inputs":{
            "multiplex":MULTIPLEX_RUN,
            "ctrl19":CTRL19_RUN,
            "response_bundle":RESPONSE_RUN,
            "benchmark_spec":str(BENCHMARK_SPEC),
        },
    }
    if result.status=="succeeded":
        payload["cloud_reference"]=_cloud_backed_reference(root,result)
    print("STRICT_DIRECT_MIL_RESULT",json.dumps(payload,sort_keys=True))
    if result.status!="succeeded":
        raise RuntimeError(f"strict Direct MIL failed: {result.status}")


def main()->None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    execute(args.root.resolve())


if __name__=="__main__":
    main()
