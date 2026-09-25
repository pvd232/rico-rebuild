"""Run strict 176-D one-student Direct MIL on pinned ViperCloud inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from pydantic import TypeAdapter
from viper import execution
from viper._source import RunFetcher
from viper.artifacts import ArtifactPointer, ResolvedSingleFileArtifact, StageArtifactRef
from viper.authoring import input as viper_input
from viper.authoring import plan, run_artifact
from viper.benchmark import BenchmarkSpec, at_least, benchmark
from viper.execution import resolve_run_reference
from viper.references import GitFileRef, resolve_snapshot_file_ref
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env
from viper.runs import ResolvedRun, RunAttempt
from viper.serialization import parse_yaml_bytes
from viper.stages import ResolvedSpec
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
GENE_CATALOG_RUN=(
    "viper://pvd232/rico_rebuild@70baccbe9032e3f494c6b70d78b940e6e4a24d5965b20fb4554aa303069cb696/"
    "experiments/k562_gene_catalog_build/runs/canonical/01M365WFP4CFV7M6BYM2JZWWGQ/resolved.yaml"
)
PROTEIN_DOMAINS_RUN=(
    "viper://pvd232/rico_rebuild@6ca5ae7d492656dbf6f54e8b14a29647732bd99baa974024b6f8944600ffa318/"
    "experiments/protein_domains/runs/canonical/01M3672R11HC6WQNRGN6XQG0MT/resolved.yaml"
)
INTERACTION_RUN=(
    "viper://machina/rico@62bb446e954e55ce0a842a026ff4a22c4ae03f3f3c9499b692556b0ff450a107/"
    "experiments/interaction_family/runs/canonical/01M2VYJ0XRZX3AST61RT9VY7ZX/resolved.yaml"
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



_RESOLVED_SPEC = TypeAdapter(ResolvedSpec)


def _successful_attempt(root: Path, reference):
    fetcher = RunFetcher(root, LocalArtifactStore(root), "")
    run = ResolvedRun.model_validate(
        parse_yaml_bytes(fetcher.read_verified(reference))
    )
    if run.status != "succeeded" or run.successful_attempt_id is None:
        raise RuntimeError("pinned run is not succeeded")
    for attempt_ref in run.attempts:
        attempt = RunAttempt.model_validate(
            parse_yaml_bytes(fetcher.read_verified(attempt_ref))
        )
        if attempt.attempt_id == run.successful_attempt_id:
            if attempt.status != "succeeded":
                raise RuntimeError("pinned successful attempt is not succeeded")
            return attempt
    raise RuntimeError("pinned successful attempt is missing")


def _resolved_stage(root: Path, reference, stage_id: str):
    fetcher = RunFetcher(root, LocalArtifactStore(root), "")
    attempt = _successful_attempt(root, reference)
    receipt = next(
        (row for row in attempt.resolved_stages if row.stage_id == stage_id),
        None,
    )
    if receipt is None:
        raise RuntimeError(f"pinned run lacks stage {stage_id}")
    resolved_ref = resolve_snapshot_file_ref(
        receipt.snapshot, receipt.resolved_spec
    )
    resolved = _RESOLVED_SPEC.validate_python(
        parse_yaml_bytes(fetcher.read_verified(resolved_ref))
    )
    return resolved, receipt.snapshot


def _materialize_pinned_external_input(
    root: Path,
    reference,
    stage_id: str,
    input_name: str,
    destination: str,
):
    """Copy exact immutable input bytes from a pinned resolved-stage snapshot."""
    fetcher = RunFetcher(root, LocalArtifactStore(root), "")
    resolved, snapshot = _resolved_stage(root, reference, stage_id)
    item = resolved.inputs.get(input_name)
    if item is None or item.kind != "external":
        raise RuntimeError(
            f"{stage_id}.{input_name} is not an external pinned snapshot input"
        )
    file_ref = resolve_snapshot_file_ref(snapshot, item.file)
    raw = fetcher.read_verified(file_ref)
    path = root / destination
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    if path.stat().st_size != item.file.bytes:
        raise RuntimeError(f"materialized {input_name} byte count changed")
    return (
        viper_input(
            f"pinned_{input_name}",
            path=destination,
            data_role="training",
        ),
        item.file.sha256,
    )


def _artifact_sha(root: Path, reference, stage_id: str, artifact_name: str) -> str:
    resolved, _snapshot = _resolved_stage(root, reference, stage_id)
    artifact = resolved.artifacts.get(artifact_name)
    if artifact is None or not isinstance(artifact, ResolvedSingleFileArtifact):
        raise RuntimeError(f"{stage_id}.{artifact_name} is not one file")
    return artifact.file.sha256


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

    interaction_ref=resolve_run_reference(root,INTERACTION_RUN)

    pinned_inputs = {}
    pinned_hashes = {}
    for name in (
        "gene_family",
        "protein_domains",
        "subcellular",
        "corum",
        "pathway_hallmark",
        "ppi_spectral",
    ):
        draft, digest = _materialize_pinned_external_input(
            root,
            multiplex_ref,
            "build_multiplex_family64",
            name,
            f"inputs/direct_mil_strict/pinned_{name}.npz",
        )
        pinned_inputs[name] = draft
        pinned_hashes[name] = digest

    # Prove that the canonical interaction run is the producer lineage for the
    # PPI spectral block consumed by the promoted multiplex run before using its
    # raw union matrix.
    interaction_ppi_sha = _artifact_sha(
        root, interaction_ref, "compress_ppi_spectral", "ppi_spectral"
    )
    if interaction_ppi_sha != pinned_hashes["ppi_spectral"]:
        raise RuntimeError(
            "canonical interaction ppi_spectral differs from promoted pinned snapshot: "
            f"{interaction_ppi_sha} != {pinned_hashes['ppi_spectral']}"
        )

    benchmark_test,scoring_truth=_reuse_benchmark_inputs(root)

    sources=StrictDirectMILSources(
        family_axes=_artifact(
            multiplex_ref,
            "build_multiplex_family64",
            "prior",
            "inputs/direct_mil_strict/family_axes.npz",
        ),
        gene_family=pinned_inputs["gene_family"],
        protein_domains=pinned_inputs["protein_domains"],
        subcellular=pinned_inputs["subcellular"],
        corum=pinned_inputs["corum"],
        pathway_hallmark=pinned_inputs["pathway_hallmark"],
        ppi_spectral=pinned_inputs["ppi_spectral"],
        ppi_union=_artifact(
            interaction_ref,
            "build_ppi_union",
            "ppi_union",
            "inputs/direct_mil_strict/ppi_union.npz",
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
        trusted_source_repositories=frozenset({source.repository}),
    )
    payload={
        "status":result.status,
        "result_path":str(result.path),
        "reference":result.reference.model_dump(mode="json"),
        "pinned_inputs":{
            "multiplex":MULTIPLEX_RUN,
            "ctrl19":CTRL19_RUN,
            "response_bundle":RESPONSE_RUN,
            "interaction_family":INTERACTION_RUN,
            "promoted_prior_input_hashes":pinned_hashes,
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
