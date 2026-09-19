"""Execute the VIPER Multiplex Graph Diffusion and Hopfield Replay."""

from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

class _MockDataFrame:
    pass

class _MockSeries:
    pass

class _MockAnnData:
    pass

for mod in ["anndata", "pandas", "scanpy", "scanpy.pp", "scanpy.tl"]:
    if mod not in sys.modules:
        m = types.ModuleType(mod)
        m.__spec__ = types.SimpleNamespace(origin="mock", submodule_search_locations=[])
        if mod == "pandas":
            m.DataFrame = _MockDataFrame
            m.Series = _MockSeries
        elif mod == "anndata":
            m.AnnData = _MockAnnData
        sys.modules[mod] = m

import numpy as np
import torch
from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import plan, run_artifact
from viper.execution import resolve_run_reference
from viper.references import GitFileRef, ResolvedRunRef
from viper.repository import read_source
from viper.runtime import CPUComputeSpec, CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.experiments.k562.hopfield import (
    HopfieldSourceArtifacts,
    declare_hopfield_experiment,
)
from rico.plans.priors.multiplex_diffusion import (
    MultiplexSourceArtifacts,
    declare_multiplex_diffusion_experiment,
)
from rico.stages.priors.graph_diffusion import MultiplexGraphConfig


def _run_reference(root: Path, value: str) -> ResolvedRunRef:
    return resolve_run_reference(root / value)


def _artifact(
    root: Path,
    reference: ResolvedRunRef | str,
    stage_name: str,
    output_name: str,
    path: str,
) -> RunArtifactDraft:
    ref = _run_reference(root, reference) if isinstance(reference, str) else reference
    return run_artifact(
        stage_id=stage_name,
        output_name=output_name,
        path=path,
        source=StageArtifactRef(
            run=ref.pointer.target,
            stage=stage_name,
            output=output_name,
        ),
    )


def execute_multiplex_viper_pipeline(root: Path, device_type: str = "cpu") -> dict[str, Any]:
    """Execute the end-to-end Multiplex Graph Diffusion and Hopfield pipeline via VIPER."""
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

    regen_dir = root / "inputs/regenerated"
    
    # Define canonical input artifacts
    sources = MultiplexSourceArtifacts(
        gene_catalog=run_artifact(
            stage_id="build_gene_catalog",
            output_name="gene_catalog",
            path="inputs/sources/gene_catalog.json",
            source=StageArtifactRef(run=_run_reference(root, "experiments/k562_atlas_slim_materialization/runs/canonical/01M2S128B07TT9J7HM6V0F6H5B/resolved.yaml").pointer.target, stage="build_gene_catalog", output="gene_catalog"),
        ),
        gene_family=run_artifact(
            stage_id="build_gene_family",
            output_name="prior",
            path="inputs/priors/gene_family.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/prior_source_hgnc/runs/canonical/01M2QJC3072HRE6DD5SJ114D1G/resolved.yaml").pointer.target, stage="build_gene_family", output="prior"),
        ),
        protein_domains=run_artifact(
            stage_id="build_protein_domains",
            output_name="protein_domains",
            path="inputs/priors/protein_domains.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/prior_source_uniprot_features/runs/canonical/01M2QYQG16DQ46JCC53ZXA5KK4/resolved.yaml").pointer.target, stage="build_protein_domains", output="protein_domains"),
        ),
        subcellular=run_artifact(
            stage_id="build_subcellular",
            output_name="prior",
            path="inputs/priors/subcellular.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/prior_source_jensen_compartments/runs/canonical/01M2QJCG1GNVV5DN2BWBY6TT0R/resolved.yaml").pointer.target, stage="build_subcellular", output="prior"),
        ),
        corum=run_artifact(
            stage_id="compress_corum",
            output_name="corum",
            path="inputs/priors/corum.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/prior_source_corum/runs/canonical/01M2QFXWGFTCMYEV7S55B4B08M/resolved.yaml").pointer.target, stage="compress_corum", output="corum"),
        ),
        pathway_hallmark=run_artifact(
            stage_id="build_pathway_hallmark",
            output_name="prior",
            path="inputs/priors/pathway_hallmark.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/prior_source_msigdb_hallmark/runs/canonical/01M2QJDGF5JA5X9582W8PP1H0Y/resolved.yaml").pointer.target, stage="build_pathway_hallmark", output="prior"),
        ),
        ppi_spectral=run_artifact(
            stage_id="compress_ppi_spectral",
            output_name="ppi_spectral",
            path="inputs/priors/ppi_spectral.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/prior_source_biogrid/runs/canonical/01M2QJGGRB0P301H2Z1NJPD2B8/resolved.yaml").pointer.target, stage="compress_ppi_spectral", output="ppi_spectral"),
        ),
        joung_tfatlas=run_artifact(
            stage_id="build_joung_tfatlas",
            output_name="prior",
            path="inputs/priors/joung_tfatlas.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/prior_source_joung_tfatlas/runs/canonical/01M2QHTB9K0E9JGBWYH96MKX9A/resolved.yaml").pointer.target, stage="build_joung_tfatlas", output="prior"),
        ),
        split_identity=run_artifact(
            stage_id="build_response_coordinates",
            output_name="split_identity",
            path="inputs/priors/split_identity.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/k562_atlas_slim_materialization/runs/canonical/01M2S128B07TT9J7HM6V0F6H5B/resolved.yaml").pointer.target, stage="build_response_coordinates", output="split_identity"),
        ),
        coefficient_targets=run_artifact(
            stage_id="build_response_coordinates",
            output_name="coefficient_targets",
            path="inputs/priors/coefficient_targets.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/k562_atlas_slim_materialization/runs/canonical/01M2S128B07TT9J7HM6V0F6H5B/resolved.yaml").pointer.target, stage="build_response_coordinates", output="coefficient_targets"),
        ),
    )

    multiplex_experiment = declare_multiplex_diffusion_experiment(sources)
    multiplex_plan = plan(
        experiment=multiplex_experiment,
        source=source,
        env=environment,
    )

    multiplex_result = execution.run(multiplex_plan)
    print(f"Multiplex Diffusion & Family64 completed. Run ID: {multiplex_result.reference.run_id}")

    print("\n=======================================================")
    print("STEP 2: Executing VIPER Hopfield Lifecycle & Evaluation...")
    print("=======================================================")

    hopfield_sources = HopfieldSourceArtifacts(
        core83=run_artifact(
            stage_id="build_core83",
            output_name="features",
            path="inputs/hopfield/core83.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/k562_atlas_slim_materialization/runs/canonical/01M2S128B07TT9J7HM6V0F6H5B/resolved.yaml").pointer.target, stage="build_core83", output="features"),
        ),
        response40=run_artifact(
            stage_id="build_response40",
            output_name="features",
            path="inputs/hopfield/response40.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/k562_atlas_slim_materialization/runs/canonical/01M2S128B07TT9J7HM6V0F6H5B/resolved.yaml").pointer.target, stage="build_response40", output="features"),
        ),
        family64=multiplex_result.artifact("build_multiplex_family64", "prior"),
        response_targets=run_artifact(
            stage_id="build_response_target_bundle",
            output_name="bundle",
            path="inputs/hopfield/response_target_bundle.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/k562_atlas_slim_materialization/runs/canonical/01M2S128B07TT9J7HM6V0F6H5B/resolved.yaml").pointer.target, stage="build_response_target_bundle", output="bundle"),
        ),
        response_targets_metadata=run_artifact(
            stage_id="build_response_target_bundle",
            output_name="metadata",
            path="inputs/hopfield/response_target_bundle.json",
            source=StageArtifactRef(run=_run_reference(root, "experiments/k562_atlas_slim_materialization/runs/canonical/01M2S128B07TT9J7HM6V0F6H5B/resolved.yaml").pointer.target, stage="build_response_target_bundle", output="metadata"),
        ),
        global_control_scoring_truth=run_artifact(
            stage_id="build_response_target_bundle",
            output_name="global_control_scoring_truth",
            path="inputs/hopfield/global_control_scoring_truth.npz",
            source=StageArtifactRef(run=_run_reference(root, "experiments/k562_atlas_slim_materialization/runs/canonical/01M2S128B07TT9J7HM6V0F6H5B/resolved.yaml").pointer.target, stage="build_response_target_bundle", output="global_control_scoring_truth"),
        ),
    )

    hopfield_experiment = declare_hopfield_experiment(
        sources=hopfield_sources,
        device=device_type,  # pyright: ignore[reportArgumentType]
    )
    hopfield_plan = plan(
        experiment=hopfield_experiment,
        source=source,
        env=environment,
    )

    hopfield_result = execution.run(hopfield_plan)
    eval_artifact_path = hopfield_result.output_path("evaluate_hopfield", "evaluation_report")
    eval_report = json.loads(eval_artifact_path.read_text(encoding="utf-8"))

    print("\n=======================================================")
    print("VIPER EVALUATION SUMMARY:")
    print(f"  Multiplex Run ID: {multiplex_result.reference.run_id}")
    print(f"  Hopfield Run ID:  {hopfield_result.reference.run_id}")
    print(f"  Holdout Pearson Delta: {eval_report['candidate']['pearson_delta']:.6f}")
    print("=======================================================\n")

    return {
        "multiplex_run_id": multiplex_result.reference.run_id,
        "hopfield_run_id": hopfield_result.reference.run_id,
        "evaluation_report": eval_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute VIPER Multiplex Pipeline")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    results = execute_multiplex_viper_pipeline(args.root.resolve(), device_type=args.device)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
