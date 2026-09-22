"""Execute the paper-facing direct-SVD RICO pipeline end to end on one CUDA host."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from viper import execution
from viper.execution import resolve_run_reference
from viper.artifacts import StageArtifactRef
from viper.authoring import plan, run_artifact
from viper.benchmark import RunArtifactDraft
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.commands.run_cluster64_hopfield import _load_pearson_delta_report
from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig
from rico.experiments.cluster64_hopfield import (
    Cluster64HopfieldSources,
    declare_cluster64_hopfield_experiment,
)
from rico.experiments.ctrl19_holdout import declare_ctrl19_holdout_experiment
from rico.experiments.response_reconstruction import (
    declare_response_reconstruction_experiment,
)
from rico.experiments.response_targets import (
    declare_response_target_bundle_experiment,
)
from rico.paths import CanonicalWorkspacePaths as Paths
from rico.paths import require_canonical_input
from rico.plans.priors.graph_refine import declare_graph_refine_experiment
from rico.plans.priors.multiplex_diffusion import (
    MultiplexSourceArtifacts,
    declare_multiplex_diffusion_experiment,
)
from rico.priors.graph_refine import GraphRefineConfig

PAPER_VARIANT = "paper_direct_svd_fit_only"
PAPER_EXPERIMENT = "k562_cluster64_hopfield_direct_svd_fit_only"

FOUNDATION_RUNS = {
    "atlas": (
        "experiments/k562_atlas_slim_materialization/runs/canonical/"
        "01M2V09AYNNNSA244ENZHKSMP8/resolved.yaml"
    ),
    "panels": (
        "experiments/k562_gene_panel_build_from_verified_sources/runs/canonical/"
        "01M2TYYMVY4HSXDTP8DBV1XAK1/resolved.yaml"
    ),
    "splits": (
        "experiments/k562_perturbation_split_source/runs/canonical/"
        "01M2TYYAW133YRDEYQQCAR21PS/resolved.yaml"
    ),
    "control_programs": (
        "experiments/k562_response_reconstruction_from_verified_sources/"
        "runs/canonical/01M2V0V06GZ7NXV90YA6W0S9J8/resolved.yaml"
    ),
}


def _environment(root: Path) -> tuple[Any, LocalEnvSpec]:
    """Bind execution to the checked-out source revision and active NVIDIA GPU."""
    source = read_source(root)
    if not torch.cuda.is_available():
        raise RuntimeError("direct-SVD paper run requires CUDA")
    environment = LocalEnvSpec(
        compute=CUDAComputeSpec(
            model=torch.cuda.get_device_name(0),
            count=1,
        ),
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )
    return source, environment


def _artifact(
    result: Any,
    *,
    stage_id: str,
    artifact_name: str,
    path: str,
    data_role: str = "training",
) -> RunArtifactDraft:
    """Turn one completed stage output into a downstream authored input."""
    return run_artifact(
        result.reference,
        StageArtifactRef(stage_id=stage_id, artifact_name=artifact_name),
        path=path,
        data_role=data_role,
    )


def _foundation_run(root: Path, key: str) -> Any:
    """Resolve one accepted upstream run from the original RICO workspace."""
    return resolve_run_reference(root, root / FOUNDATION_RUNS[key])


def execute_direct_svd_paper(
    root: Path,
    *,
    foundation_root: Path = Path("/home/machina/rico"),
    variant: str = PAPER_VARIANT,
) -> dict[str, Any]:
    """Regenerate all response-dependent artifacts and score the paper model."""
    root = root.resolve()
    source, environment = _environment(root)
    trusted_sources = frozenset(
        {
            str(source.repository).rstrip("/"),
            "https://github.com/pvd232/rico-rebuild",
            "https://github.com/pvd232/rico-rebuild.git",
            "git@github.com:pvd232/rico-rebuild",
            "git@github.com:pvd232/rico-rebuild.git",
        }
    )

    foundation_root = foundation_root.resolve()
    atlas_run = _foundation_run(foundation_root, "atlas")
    panel_run = _foundation_run(foundation_root, "panels")
    split_run = _foundation_run(foundation_root, "splits")
    control_program_run = _foundation_run(foundation_root, "control_programs")

    slim_atlas = run_artifact(
        atlas_run,
        StageArtifactRef(
            stage_id="build_slim_atlas",
            artifact_name="slim_atlas",
        ),
        path="inputs/atlas/K562_essential_slim_log1p.h5ad",
        data_role="training",
    )
    control_panel = run_artifact(
        panel_run,
        StageArtifactRef(
            stage_id="build_gene_panels",
            artifact_name="control_program_panel",
        ),
        path="inputs/panels/control_program_gene_panel.json",
        data_role="training",
    )
    response_panel = run_artifact(
        panel_run,
        StageArtifactRef(
            stage_id="build_gene_panels",
            artifact_name="response_program_panel",
        ),
        path="inputs/panels/response_program_gene_panel.json",
        data_role="training",
    )
    perturbation_splits = run_artifact(
        split_run,
        StageArtifactRef(
            stage_id="download_perturbation_splits",
            artifact_name="perturbation_splits",
        ),
        path="inputs/splits/perturbation_splits.json",
        data_role="training",
    )
    control_program_bank = run_artifact(
        control_program_run,
        StageArtifactRef(
            stage_id="build_control_program_bank",
            artifact_name="control_program_bank",
        ),
        path="inputs/programs/control_program_bank.npz",
        data_role="training",
    )
    control_program_bank_metadata = run_artifact(
        control_program_run,
        StageArtifactRef(
            stage_id="build_control_program_bank",
            artifact_name="control_program_bank_metadata",
        ),
        path="inputs/programs/control_program_bank.json",
        data_role="training",
    )

    print("\n[1/5] OT matched residuals -> FIT-only direct SVD")
    reconstruction = declare_response_reconstruction_experiment(
        slim_atlas=slim_atlas,
        control_program_panel=control_panel,
        response_program_panel=response_panel,
        perturbation_splits=perturbation_splits,
        control_program_bank=control_program_bank,
        control_program_bank_metadata=control_program_bank_metadata,
    )
    reconstruction_result = execution.run(
        plan(experiment=reconstruction, source=source, env=environment),
        repository_root=root,
        trusted_source_repositories=trusted_sources,
    )
    if reconstruction_result.status != "succeeded":
        raise RuntimeError(
            f"direct response reconstruction failed: {reconstruction_result.status}"
        )

    control_state = _artifact(
        reconstruction_result,
        stage_id="build_control_state_projection",
        artifact_name="control_state",
        path="inputs/paper_direct_svd/control_state.npz",
    )
    response_coordinates = _artifact(
        reconstruction_result,
        stage_id="build_response_coordinates",
        artifact_name="response_coordinates",
        path="inputs/paper_direct_svd/response_coordinates.npz",
    )
    response_target_base = _artifact(
        reconstruction_result,
        stage_id="build_response_target_base",
        artifact_name="response_target_base",
        path="inputs/paper_direct_svd/response_target_base.npz",
    )
    response_target_base_metadata = _artifact(
        reconstruction_result,
        stage_id="build_response_target_base",
        artifact_name="response_target_base_metadata",
        path="inputs/paper_direct_svd/response_target_base.json",
    )
    scoring_truth = _artifact(
        reconstruction_result,
        stage_id="build_response_target_base",
        artifact_name="global_control_scoring_truth",
        path="inputs/paper_direct_svd/global_control_scoring_truth.npz",
        data_role="benchmark",
    )

    print("\n[2/5] Refit response-informed family64 on direct-SVD FIT coordinates")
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
        coefficient_targets=response_coordinates,
    )
    multiplex_result = execution.run(
        plan(
            experiment=declare_multiplex_diffusion_experiment(multiplex_sources),
            source=source,
            env=environment,
        ),
        repository_root=root,
        trusted_source_repositories=trusted_sources,
    )
    if multiplex_result.status != "succeeded":
        raise RuntimeError(f"family64 rebuild failed: {multiplex_result.status}")

    family64 = _artifact(
        multiplex_result,
        stage_id="build_multiplex_family64",
        artifact_name="prior",
        path="inputs/paper_direct_svd/family64.npz",
    )

    print("\n[2b/6] Refine graph prior with FIT-only sparse relation attention")
    graph_experiment = declare_graph_refine_experiment(
        gene_catalog=require_canonical_input(
            root, "gene_catalog", Paths.GENE_CATALOG, "training"
        ),
        family64=family64,
        ppi_spectral=require_canonical_input(
            root, "ppi_spectral", Paths.PRIOR_PPI_SPECTRAL, "training"
        ),
        joung_tfatlas=require_canonical_input(
            root, "joung_tfatlas", Paths.PRIOR_JOUNG_TFATLAS, "training"
        ),
        coefficient_targets=response_coordinates,
        config=GraphRefineConfig(device="cuda"),
    )
    graph_result = execution.run(
        plan(experiment=graph_experiment, source=source, env=environment),
        repository_root=root,
        trusted_source_repositories=trusted_sources,
    )
    if graph_result.status != "succeeded":
        raise RuntimeError(f"graph refinement failed: {graph_result.status}")
    family64 = _artifact(
        graph_result,
        stage_id="graph_refine_family64",
        artifact_name="prior",
        path="inputs/paper_direct_svd/family64_graph_refined.npz",
    )

    print("\n[3/6] Rebuild FIT-trained ctrl19 holdout proxy")
    ctrl_experiment = declare_ctrl19_holdout_experiment(
        control_state=control_state,
        perturbation_splits=perturbation_splits,
        family64=family64,
        config=Ctrl19HoldoutConfig(device="cuda", clusters=64),
        experiment_id="k562_control_state_holdout_direct_svd",
    )
    ctrl_result = execution.run(
        plan(experiment=ctrl_experiment, source=source, env=environment),
        repository_root=root,
        trusted_source_repositories=trusted_sources,
    )
    if ctrl_result.status != "succeeded":
        raise RuntimeError(f"ctrl19 holdout rebuild failed: {ctrl_result.status}")

    ctrl19 = _artifact(
        ctrl_result,
        stage_id="predict_ctrl19_holdout",
        artifact_name="ctrl19_holdout",
        path="inputs/paper_direct_svd/ctrl19_holdout.npz",
    )
    ctrl19_metadata = _artifact(
        ctrl_result,
        stage_id="predict_ctrl19_holdout",
        artifact_name="ctrl19_holdout_metadata",
        path="inputs/paper_direct_svd/ctrl19_holdout.json",
    )

    print("\n[4/6] Finalize response target bundle")
    target_bundle_experiment = declare_response_target_bundle_experiment(
        response_target_base=response_target_base,
        response_target_base_metadata=response_target_base_metadata,
        ctrl19_holdout=ctrl19,
        ctrl19_holdout_metadata=ctrl19_metadata,
    )
    target_result = execution.run(
        plan(
            experiment=target_bundle_experiment,
            source=source,
            env=environment,
        ),
        repository_root=root,
        trusted_source_repositories=trusted_sources,
    )
    if target_result.status != "succeeded":
        raise RuntimeError(f"response target bundle failed: {target_result.status}")

    response_targets = _artifact(
        target_result,
        stage_id="build_response_target_bundle",
        artifact_name="response_target_bundle",
        path="inputs/paper_direct_svd/response_target_bundle.npz",
    )
    response_targets_metadata = _artifact(
        target_result,
        stage_id="build_response_target_bundle",
        artifact_name="response_target_bundle_metadata",
        path="inputs/paper_direct_svd/response_target_bundle.json",
    )

    print("\n[5/6] Train fixed-90-epoch RICO and score HOLD")
    hopfield_sources = Cluster64HopfieldSources(
        ctrl19_holdout=ctrl19,
        family64=family64,
        response_targets=response_targets,
        response_targets_metadata=response_targets_metadata,
        scoring_truth=scoring_truth,
        benchmark_test=scoring_truth,
    )
    hopfield_experiment = declare_cluster64_hopfield_experiment(
        hopfield_sources,
        device="cuda",
        experiment_id=PAPER_EXPERIMENT,
        variant_keys=(variant,),
    )
    hopfield_result = execution.run(
        plan(
            experiment=hopfield_experiment,
            variant=variant,
            source=source,
            env=environment,
        ),
        repository_root=root,
        trusted_source_repositories=trusted_sources,
    )
    if hopfield_result.status != "succeeded":
        raise RuntimeError(f"paper Hopfield run failed: {hopfield_result.status}")

    loaded_report = _load_pearson_delta_report(root, hopfield_result)
    if loaded_report is None:
        raise RuntimeError("paper Hopfield run produced no PearsonDelta report")
    report, report_source = loaded_report
    score = float(report["candidate"]["pearson_delta"])

    return {
        "variant": variant,
        "pearson_delta": score,
        "report_source": report_source,
        "reconstruction_run": str(reconstruction_result.path),
        "family64_run": str(multiplex_result.path),
        "graph_refine_run": str(graph_result.path),
        "ctrl19_run": str(ctrl_result.path),
        "target_bundle_run": str(target_result.path),
        "hopfield_run": str(hopfield_result.path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the paper-facing direct-SVD RICO pipeline on CUDA."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--foundation-root",
        type=Path,
        default=Path("/home/machina/rico"),
    )
    parser.add_argument(
        "--variant",
        default=PAPER_VARIANT,
        help="Cluster64 Hopfield variant to run after rebuilding direct-SVD inputs.",
    )
    arguments = parser.parse_args()
    result = execute_direct_svd_paper(
        arguments.root,
        foundation_root=arguments.foundation_root,
        variant=arguments.variant,
    )
    print("\nDIRECT_SVD_PAPER_RESULT")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
