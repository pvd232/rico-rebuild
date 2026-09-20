"""Execute the bounded final K562 reconstruction and Hopfield replay."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Literal

import torch
from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import plan, run_artifact
from viper.benchmark import RunArtifactDraft
from viper.execution import resolve_run_reference
from viper.references import GitFileRef, GitSource, ResolvedRunRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.commands.family64 import execute_family64_foundation, slim_atlas_artifact
from rico.commands.response_reconstruction import execute_response_reconstruction
from rico.cuda_capacity import CudaCapacityCheck, require_replay_cuda_capacity
from rico.domain.k562.ctrl19_holdout import Ctrl19HoldoutConfig
from rico.experiments.k562.hopfield import HopfieldSourceArtifacts
from rico.experiments.k562.response_reconstruction import (
    declare_perturbation_split_source_experiment,
)
from rico.files import write_bytes_atomic
from rico.plans.k562.atlas_foundation import (
    declare_slim_atlas_materialization_experiment,
)
from rico.plans.k562.core83 import core83_plan
from rico.plans.k562.ctrl19_holdout import ctrl19_holdout_plan
from rico.plans.k562.gene_panels import (
    declare_gears_download_experiment,
    declare_gene_panel_build_experiment,
    declare_immediate_early_gene_experiment,
)
from rico.plans.k562.hopfield import hopfield_plan
from rico.plans.k562.response40 import response40_plan
from rico.plans.k562.response_targets import response_target_bundle_plan

DataRole = Literal["training", "benchmark"]

DEFAULT_RAW_ATLAS_RUN = (
    "viper://machina/rico@eefaa694923484e2f8fbf64e8a78f97dee65a1eaf3885d49e787643898022feb/"
    "experiments/k562_atlas_download/runs/figshare_35773219/"
    "01M2QNEKZSEZ7EM8QFCGN36WAV/resolved.yaml"
)
DEFAULT_SLIM_ATLAS_RUN = (
    "viper://machina/rico@5a362115e9f32fcfb49114486100f9af5672bc1b1c1c8eeeb5b77fc81984c395/"
    "experiments/k562_atlas_slim_materialization/runs/canonical/"
    "01M2V09AYNNNSA244ENZHKSMP8/resolved.yaml"
)
DEFAULT_GEARS_RUN = (
    "viper://machina/rico@eb361f3c3a7892b45b924989425d385a5894ffcaaa3f257cded7f2ab869f730d/"
    "experiments/k562_gears_source_acquisition/runs/harvard_dataverse_7458695/"
    "01M2TYKPTG94GV4J0DRFWKMM1G/resolved.yaml"
)
DEFAULT_IEG_RUN = (
    "viper://machina/rico@aa8b7de1fb43fbef08e42a4174c2164ac7357bd79a7eea22862dbe977e565e8f/"
    "experiments/k562_immediate_early_gene_source/runs/canonical/"
    "01M2TYXHE0C6JBAA8TNBC816S6/resolved.yaml"
)
DEFAULT_SPLIT_RUN = (
    "viper://machina/rico@17fe6e98e12f6a8ab4d52b9de67b582b65a0a8515f2fbc42df86ac479361e769/"
    "experiments/k562_perturbation_split_source/runs/canonical/"
    "01M2TYYAW133YRDEYQQCAR21PS/resolved.yaml"
)
DEFAULT_RECEIPT = Path("runs/final_gpu_replay_receipt.json")


def _run_reference(root: Path, selected: str) -> ResolvedRunRef:
    """Resolve one local terminal path or provider-neutral run URI."""
    source = selected if selected.startswith("viper://") else root / selected
    return resolve_run_reference(root, source)


def _artifact(
    run: ResolvedRunRef,
    *,
    stage_id: str,
    artifact_name: str,
    path: str,
    data_role: DataRole = "training",
) -> RunArtifactDraft:
    """Bind one exact artifact from one completed upstream run."""
    return run_artifact(
        run,
        StageArtifactRef(stage_id=stage_id, artifact_name=artifact_name),
        path=path,
        data_role=data_role,
    )


def _cuda_environment(
    root: Path,
) -> tuple[GitSource, LocalEnvSpec, CudaCapacityCheck]:
    """Admit and bind every downstream plan to the final CUDA host."""
    if not torch.cuda.is_available():
        raise RuntimeError("the final replay requires an available CUDA device")
    device = torch.device("cuda")
    capacity = require_replay_cuda_capacity(device)
    source = read_source(root)
    return (
        source,
        LocalEnvSpec(
            compute=CUDAComputeSpec(model=torch.cuda.get_device_name(device), count=1),
            lockfile=GitFileRef(
                repository=source.repository,
                commit=source.commit,
                path="pyproject.toml",
            ),
            python_env=observe_python_env(),
        ),
        capacity,
    )


def _receipt_bytes(receipt: dict[str, Any]) -> bytes:
    """Serialize one stable human-readable replay receipt."""
    return (
        json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    """Persist every completed run reference before starting the next run."""
    write_bytes_atomic(path, _receipt_bytes(receipt))


def _record_run(
    path: Path,
    receipt: dict[str, Any],
    name: str,
    reference: ResolvedRunRef,
) -> None:
    """Append one run reference in execution order and publish the receipt."""
    runs = receipt["runs"]
    if not isinstance(runs, list):
        raise TypeError("replay receipt runs field must be a list")
    runs.append(
        {
            "name": name,
            "reference": reference.model_dump(mode="json"),
        }
    )
    _write_receipt(path, receipt)


def _resolve_slim_atlas(
    root: Path,
    *,
    previous: ResolvedRunRef,
    refresh: bool,
    raw_atlas: ResolvedRunRef,
    source: GitSource,
    environment: LocalEnvSpec,
) -> ResolvedRunRef:
    if not refresh:
        return previous
    return execution.run(
        plan(
            experiment=declare_slim_atlas_materialization_experiment(
                raw_atlas=_artifact(
                    raw_atlas,
                    stage_id="download_k562_gwps",
                    artifact_name="raw_atlas",
                    path="inputs/k562/K562_essential_raw_singlecell_01.h5ad",
                ),
                cell_qc=_artifact(
                    previous,
                    stage_id="select_cells",
                    artifact_name="cell_qc",
                    path="inputs/k562/cell_qc.json",
                ),
            ),
            source=source,
            env=environment,
        ),
        repository_root=root,
    ).reference


def execute_replay(  # noqa: C901
    root: Path,
    *,
    receipt_path: Path,
    raw_atlas_run: str = DEFAULT_RAW_ATLAS_RUN,
    slim_atlas_run: str = DEFAULT_SLIM_ATLAS_RUN,
    gears_run: str = DEFAULT_GEARS_RUN,
    immediate_early_gene_run: str = DEFAULT_IEG_RUN,
    perturbation_split_run: str = DEFAULT_SPLIT_RUN,
    gene_panel_run: str | None = None,
    response_resume_run: str | None = None,
    response_run: str | None = None,
    refresh_slim_atlas: bool = False,
    refresh_gears: bool = False,
    refresh_private_sources: bool = False,
    original_phase1_run: str | None = None,
    original_phase1_stage: str = "infer_hopfield",
    original_phase1_artifact: str = "predictions",
    mil_stack_bridge_run: str | None = None,
    mil_stack_bridge_stage: str = "infer_hopfield_bridge",
    mil_stack_bridge_artifact: str = "predictions",
    gene_catalog_run: str | None = None,
    protein_domains_run: str | None = None,
    interaction_family_run: str | None = None,
    family64_run: str | None = None,
    ctrl19_holdout_run: str | None = None,
    response_target_bundle_run: str | None = None,
    core83_run: str | None = None,
    response40_run: str | None = None,
    preflight_only: bool = False,
) -> dict[str, Any]:
    """Run the final reconstruction sequence and retain every run reference."""
    raw_atlas_reference = _run_reference(root, raw_atlas_run)
    previous_slim_atlas_reference = _run_reference(root, slim_atlas_run)
    original_phase1_reference = (
        _run_reference(root, original_phase1_run)
        if original_phase1_run is not None
        else None
    )
    mil_stack_bridge_reference = (
        _run_reference(root, mil_stack_bridge_run)
        if mil_stack_bridge_run is not None
        else None
    )
    gene_panel_reference = (
        _run_reference(root, gene_panel_run) if gene_panel_run is not None else None
    )
    response_resume_reference = (
        _run_reference(root, response_resume_run)
        if response_resume_run is not None
        else None
    )
    response_run_reference = (
        _run_reference(root, response_run)
        if response_run is not None
        else None
    )
    gene_catalog_reference = (
        _run_reference(root, gene_catalog_run)
        if gene_catalog_run is not None
        else None
    )
    protein_domains_reference = (
        _run_reference(root, protein_domains_run)
        if protein_domains_run is not None
        else None
    )
    interaction_family_reference = (
        _run_reference(root, interaction_family_run)
        if interaction_family_run is not None
        else None
    )
    family64_reference = (
        _run_reference(root, family64_run)
        if family64_run is not None
        else None
    )
    ctrl19_holdout_reference = (
        _run_reference(root, ctrl19_holdout_run)
        if ctrl19_holdout_run is not None
        else None
    )
    response_target_bundle_reference = (
        _run_reference(root, response_target_bundle_run)
        if response_target_bundle_run is not None
        else None
    )
    core83_reference = (
        _run_reference(root, core83_run)
        if core83_run is not None
        else None
    )
    response40_reference = (
        _run_reference(root, response40_run)
        if response40_run is not None
        else None
    )
    source, environment, capacity = _cuda_environment(root)
    slim_atlas_reference = _resolve_slim_atlas(
        root,
        previous=previous_slim_atlas_reference,
        refresh=refresh_slim_atlas and not preflight_only,
        raw_atlas=raw_atlas_reference,
        source=source,
        environment=environment,
    )
    ieg_reference = (
        execution.run(
            plan(
                experiment=declare_immediate_early_gene_experiment(),
                source=source,
                env=environment,
            ),
            repository_root=root,
        ).reference
        if refresh_private_sources and not preflight_only
        else _run_reference(root, immediate_early_gene_run)
    )
    split_reference = (
        execution.run(
            plan(
                experiment=declare_perturbation_split_source_experiment(),
                source=source,
                env=environment,
            ),
            repository_root=root,
        ).reference
        if refresh_private_sources and not preflight_only
        else _run_reference(root, perturbation_split_run)
    )
    if refresh_private_sources:
        os.environ.pop("GITHUB_TOKEN", None)
    gears_reference = (
        execution.run(
            plan(
                experiment=declare_gears_download_experiment(),
                source=source,
                env=environment,
            ),
            repository_root=root,
        ).reference
        if refresh_gears and not preflight_only
        else _run_reference(root, gears_run)
    )
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "status": "preflight_passed" if preflight_only else "running",
        "repository_root": str(root),
        "preflight": {
            "external_run_references_resolved": True,
            "cuda_capacity": capacity.as_dict(),
        },
        "tracked_inputs": {
            "raw_atlas": raw_atlas_reference.model_dump(mode="json"),
            "slim_atlas": slim_atlas_reference.model_dump(mode="json"),
            "gears": gears_reference.model_dump(mode="json"),
            "immediate_early_genes": ieg_reference.model_dump(mode="json"),
            "perturbation_splits": split_reference.model_dump(mode="json"),
        },
        "runs": [],
    }
    if original_phase1_reference is not None:
        receipt["tracked_inputs"]["original_phase1"] = (
            original_phase1_reference.model_dump(mode="json")
        )
    if mil_stack_bridge_reference is not None:
        receipt["tracked_inputs"]["mil_stack_bridge"] = (
            mil_stack_bridge_reference.model_dump(mode="json")
        )
    _write_receipt(receipt_path, receipt)
    if preflight_only:
        return receipt

    try:
        panel_run = gene_panel_reference
        if panel_run is None:
            panel_run = execution.run(
                plan(
                    experiment=declare_gene_panel_build_experiment(
                        raw_atlas=_artifact(
                            raw_atlas_reference,
                            stage_id="download_k562_gwps",
                            artifact_name="raw_atlas",
                            path="inputs/k562/K562_essential_raw_singlecell_01.h5ad",
                        ),
                        cell_qc=_artifact(
                            slim_atlas_reference,
                            stage_id="select_cells",
                            artifact_name="cell_qc",
                            path="inputs/k562/cell_qc.json",
                        ),
                        gears_archive=_artifact(
                            gears_reference,
                            stage_id="download_gears_k562",
                            artifact_name="gears_archive",
                            path="inputs/k562/replogle_k562_essential.zip",
                        ),
                        immediate_early_genes=_artifact(
                            ieg_reference,
                            stage_id="build_immediate_early_gene_set",
                            artifact_name="immediate_early_genes",
                            path="inputs/k562/immediate_early_genes.json",
                        ),
                    ),
                    source=source,
                    env=environment,
                ),
                repository_root=root,
            ).reference
        _record_run(receipt_path, receipt, "gene_panels", panel_run)

        if response_run_reference is not None:
            response_reference = response_run_reference
        else:
            response_result = execute_response_reconstruction(
                root,
                slim_atlas_run=slim_atlas_reference,
                gene_panel_run=panel_run,
                perturbation_split_run=split_reference,
                control_program_run=response_resume_reference,
            )
            response_reference = response_result.reference
        _record_run(
            receipt_path,
            receipt,
            "response_reconstruction",
            response_reference,
        )

        if family64_reference is not None:
            family_run = family64_reference
            if gene_catalog_reference is not None:
                _record_run(
                    receipt_path,
                    receipt,
                    "family64_foundation.gene_catalog",
                    gene_catalog_reference,
                )
            if protein_domains_reference is not None:
                _record_run(
                    receipt_path,
                    receipt,
                    "family64_foundation.protein_domains",
                    protein_domains_reference,
                )
            if interaction_family_reference is not None:
                _record_run(
                    receipt_path,
                    receipt,
                    "family64_foundation.interaction_family",
                    interaction_family_reference,
                )
            _record_run(
                receipt_path,
                receipt,
                "family64_foundation.family64",
                family_run,
            )
        else:
            family_results = execute_family64_foundation(
                root,
                slim_atlas_artifact(root, slim_atlas_reference),
                response_run=response_reference,
                response_stage="build_response_target_base",
                response_artifact="response_target_base",
                gene_catalog_run=gene_catalog_reference,
                protein_domains_run=protein_domains_reference,
                interaction_family_run=interaction_family_reference,
            )
            for name in (
                "gene_catalog",
                "protein_domains",
                "interaction_family",
                "family64",
            ):
                _record_run(
                    receipt_path,
                    receipt,
                    f"family64_foundation.{name}",
                    family_results[name],
                )
            family_run = family_results["family64"]

        if ctrl19_holdout_reference is not None:
            ctrl19_run = ctrl19_holdout_reference
            _record_run(receipt_path, receipt, "ctrl19_holdout", ctrl19_run)
        else:
            ctrl19_result = execution.run(
                ctrl19_holdout_plan(
                    control_state=_artifact(
                        response_reference,
                        stage_id="build_control_state_projection",
                        artifact_name="control_state",
                        path="inputs/control_state/control_state.npz",
                    ),
                    perturbation_splits=_artifact(
                        split_reference,
                        stage_id="download_perturbation_splits",
                        artifact_name="perturbation_splits",
                        path="inputs/splits/perturbation_splits.json",
                    ),
                    family64=_artifact(
                        family_run,
                        stage_id="assemble_family64_noninteraction",
                        artifact_name="prior",
                        path="inputs/priors/family64.npz",
                    ),
                    source=source,
                    env=environment,
                    config=Ctrl19HoldoutConfig(device="cuda"),
                ),
                repository_root=root,
            )
            ctrl19_run = ctrl19_result.reference
            _record_run(receipt_path, receipt, "ctrl19_holdout", ctrl19_run)

        if response_target_bundle_reference is not None:
            target_run = response_target_bundle_reference
            _record_run(receipt_path, receipt, "response_target_bundle", target_run)
        else:
            target_result = execution.run(
                response_target_bundle_plan(
                    response_target_base=_artifact(
                        response_reference,
                        stage_id="build_response_target_base",
                        artifact_name="response_target_base",
                        path="inputs/responses/response_target_base.npz",
                    ),
                    response_target_base_metadata=_artifact(
                        response_reference,
                        stage_id="build_response_target_base",
                        artifact_name="response_target_base_metadata",
                        path="inputs/responses/response_target_base.json",
                    ),
                    ctrl19_holdout=_artifact(
                        ctrl19_run,
                        stage_id="predict_ctrl19_holdout",
                        artifact_name="ctrl19_holdout",
                        path="inputs/control_state/ctrl19_holdout.npz",
                    ),
                    ctrl19_holdout_metadata=_artifact(
                        ctrl19_run,
                        stage_id="predict_ctrl19_holdout",
                        artifact_name="ctrl19_holdout_metadata",
                        path="inputs/control_state/ctrl19_holdout.json",
                    ),
                    source=source,
                    env=environment,
                ),
                repository_root=root,
            )
            target_run = target_result.reference
            _record_run(receipt_path, receipt, "response_target_bundle", target_run)

        if core83_reference is not None:
            active_core83_run = core83_reference
            _record_run(receipt_path, receipt, "core83", active_core83_run)
        else:
            core83_result = execution.run(
                core83_plan(
                    response_target_base=_artifact(
                        response_reference,
                        stage_id="build_response_target_base",
                        artifact_name="response_target_base",
                        path="inputs/core83/response_target_base.npz",
                    ),
                    response_target_base_metadata=_artifact(
                        response_reference,
                        stage_id="build_response_target_base",
                        artifact_name="response_target_base_metadata",
                        path="inputs/core83/response_target_base.json",
                    ),
                    ctrl19_holdout=_artifact(
                        ctrl19_run,
                        stage_id="predict_ctrl19_holdout",
                        artifact_name="ctrl19_holdout",
                        path="inputs/core83/ctrl19_holdout.npz",
                    ),
                    ctrl19_holdout_metadata=_artifact(
                        ctrl19_run,
                        stage_id="predict_ctrl19_holdout",
                        artifact_name="ctrl19_holdout_metadata",
                        path="inputs/core83/ctrl19_holdout.json",
                    ),
                    source=source,
                    env=environment,
                ),
                repository_root=root,
            )
            active_core83_run = core83_result.reference
            _record_run(receipt_path, receipt, "core83", active_core83_run)

        if response40_reference is not None:
            active_response40_run = response40_reference
            _record_run(receipt_path, receipt, "response40", active_response40_run)
        else:
            response40_result = execution.run(
                response40_plan(
                    response_target_base=_artifact(
                        response_reference,
                        stage_id="build_response_target_base",
                        artifact_name="response_target_base",
                        path="inputs/response40/response_target_base.npz",
                    ),
                    response_block_definitions=_artifact(
                        response_reference,
                        stage_id="build_response_block_definitions",
                        artifact_name="response_block_definitions",
                        path="inputs/response40/response_block_definitions.npz",
                    ),
                    family64=_artifact(
                        family_run,
                        stage_id="assemble_family64_noninteraction",
                        artifact_name="prior",
                        path="inputs/response40/family64.npz",
                    ),
                    source=source,
                    env=environment,
                ),
                repository_root=root,
            )
            active_response40_run = response40_result.reference
            _record_run(receipt_path, receipt, "response40", active_response40_run)

        original_predictions = None
        if original_phase1_reference is not None:
            original_predictions = _artifact(
                original_phase1_reference,
                stage_id=original_phase1_stage,
                artifact_name=original_phase1_artifact,
                path="inputs/hopfield/original_phase1_predictions.npz",
                data_role="benchmark",
            )
        bridge_predictions = None
        if mil_stack_bridge_reference is not None:
            bridge_predictions = _artifact(
                mil_stack_bridge_reference,
                stage_id=mil_stack_bridge_stage,
                artifact_name=mil_stack_bridge_artifact,
                path="inputs/hopfield/mil_stack_bridge_predictions.npz",
                data_role="benchmark",
            )
        hopfield_result = execution.run(
            hopfield_plan(
                sources=HopfieldSourceArtifacts(
                    core83=_artifact(
                        active_core83_run,
                        stage_id="build_core83",
                        artifact_name="core83",
                        path="inputs/hopfield/core83.npz",
                    ),
                    response40=_artifact(
                        active_response40_run,
                        stage_id="build_response40",
                        artifact_name="response40",
                        path="inputs/hopfield/response40.npz",
                    ),
                    family64=_artifact(
                        family_run,
                        stage_id="assemble_family64_noninteraction",
                        artifact_name="prior",
                        path="inputs/hopfield/family64.npz",
                    ),
                    response_targets=_artifact(
                        target_run,
                        stage_id="build_response_target_bundle",
                        artifact_name="response_target_bundle",
                        path="inputs/hopfield/response_target_bundle.npz",
                    ),
                    response_targets_metadata=_artifact(
                        target_run,
                        stage_id="build_response_target_bundle",
                        artifact_name="response_target_bundle_metadata",
                        path="inputs/hopfield/response_target_bundle.json",
                    ),
                    global_control_scoring_truth=_artifact(
                        response_reference,
                        stage_id="build_response_target_base",
                        artifact_name="global_control_scoring_truth",
                        path="inputs/hopfield/global_control_scoring_truth.npz",
                        data_role="benchmark",
                    ),
                    original_phase1_predictions=original_predictions,
                    mil_stack_bridge_predictions=bridge_predictions,
                ),
                source=source,
                env=environment,
                device="cuda",
            ),
            repository_root=root,
        )
        _record_run(receipt_path, receipt, "hopfield", hopfield_result.reference)
    except BaseException as error:
        receipt["status"] = "failed"
        receipt["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        _write_receipt(receipt_path, receipt)
        raise

    receipt["status"] = "succeeded"
    _write_receipt(receipt_path, receipt)
    return receipt


def _parser() -> argparse.ArgumentParser:
    """Build the single final-GPU replay interface."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--raw-atlas-run", default=DEFAULT_RAW_ATLAS_RUN)
    parser.add_argument("--slim-atlas-run", default=DEFAULT_SLIM_ATLAS_RUN)
    parser.add_argument("--gears-run", default=DEFAULT_GEARS_RUN)
    parser.add_argument("--immediate-early-gene-run", default=DEFAULT_IEG_RUN)
    parser.add_argument("--perturbation-split-run", default=DEFAULT_SPLIT_RUN)
    parser.add_argument("--gene-panel-run")
    parser.add_argument("--response-resume-run")
    parser.add_argument("--response-run")
    parser.add_argument("--refresh-slim-atlas", action="store_true")
    parser.add_argument("--refresh-gears", action="store_true")
    parser.add_argument("--refresh-private-sources", action="store_true")
    parser.add_argument("--original-phase1-run")
    parser.add_argument("--original-phase1-stage", default="infer_hopfield")
    parser.add_argument("--original-phase1-artifact", default="predictions")
    parser.add_argument("--mil-stack-bridge-run")
    parser.add_argument("--mil-stack-bridge-stage", default="infer_hopfield_bridge")
    parser.add_argument("--mil-stack-bridge-artifact", default="predictions")
    parser.add_argument("--gene-catalog-run")
    parser.add_argument("--protein-domains-run")
    parser.add_argument("--interaction-family-run")
    parser.add_argument("--family64-run")
    parser.add_argument("--ctrl19-holdout-run")
    parser.add_argument("--response-target-bundle-run")
    parser.add_argument("--core83-run")
    parser.add_argument("--response40-run")
    parser.add_argument("--preflight-only", action="store_true")
    return parser


def main() -> None:
    """Execute the bounded replay and print the complete final receipt."""
    arguments = _parser().parse_args()
    root = arguments.root.resolve()
    receipt = arguments.receipt
    receipt_path = receipt if receipt.is_absolute() else root / receipt
    result = execute_replay(
        root,
        receipt_path=receipt_path,
        raw_atlas_run=arguments.raw_atlas_run,
        slim_atlas_run=arguments.slim_atlas_run,
        gears_run=arguments.gears_run,
        immediate_early_gene_run=arguments.immediate_early_gene_run,
        perturbation_split_run=arguments.perturbation_split_run,
        gene_panel_run=arguments.gene_panel_run,
        response_resume_run=arguments.response_resume_run,
        response_run=arguments.response_run,
        refresh_slim_atlas=arguments.refresh_slim_atlas,
        refresh_gears=arguments.refresh_gears,
        refresh_private_sources=arguments.refresh_private_sources,
        original_phase1_run=arguments.original_phase1_run,
        original_phase1_stage=arguments.original_phase1_stage,
        original_phase1_artifact=arguments.original_phase1_artifact,
        mil_stack_bridge_run=arguments.mil_stack_bridge_run,
        mil_stack_bridge_stage=arguments.mil_stack_bridge_stage,
        mil_stack_bridge_artifact=arguments.mil_stack_bridge_artifact,
        gene_catalog_run=arguments.gene_catalog_run,
        protein_domains_run=arguments.protein_domains_run,
        interaction_family_run=arguments.interaction_family_run,
        family64_run=arguments.family64_run,
        ctrl19_holdout_run=arguments.ctrl19_holdout_run,
        response_target_bundle_run=arguments.response_target_bundle_run,
        core83_run=arguments.core83_run,
        response40_run=arguments.response40_run,
        preflight_only=arguments.preflight_only,
    )
    print(_receipt_bytes(result).decode("utf-8"), end="")


if __name__ == "__main__":
    main()
