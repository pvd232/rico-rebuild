"""Declare the five-stage CPU-only process-prior source audit."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageInputDraft,
    experiment,
    input,
    replicate,
    stage,
    variant,
)
from viper.outputs import OutputDraft, output
from viper.roles import DataRole

from rico.stages.priors.process_prior_audit import (
    audit_assertion_semantics,
    audit_process_coverage,
    audit_source_identifiers,
    recover_prior_sources,
    review_and_publish_audit,
)

EXPERIMENT_ID = "process_prior_source_audit_20261221"
EXPERIMENT_ROOT = Path("experiments") / EXPERIMENT_ID


def benchmark_output(path: str) -> OutputDraft:
    """Declare audit evidence that cannot enter predictive training."""
    return output(relative_path=path, data_role=DataRole.BENCHMARK)


def local_source_inputs() -> dict[str, StageInputDraft]:
    """Name every exact local payload enrolled by the recovery stage."""
    mechanism = (
        "archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1"
    )
    paths = {
        "source_manifest": f"{EXPERIMENT_ROOT}/sources.json",
        "current_comparison_graph_provenance": (
            "configs/inputs/control_comparison_mil.json"
        ),
        "gocam_archive": f"{mechanism}/pathway_like_go_cams.ttl.tar.gz",
        "eclip_archive": f"{mechanism}/eclip_sources.tar.gz",
        "gocam_witnesses": f"{mechanism}/gocam_witnesses.jsonl.gz",
        "eclip_witnesses": f"{mechanism}/eclip_target_witnesses.jsonl.gz",
        "historical_mechanism_graph": f"{mechanism}/mechanism_graph.npz",
        "mechanism_source_receipt": f"{mechanism}/source_receipt.json",
        "selected_eclip_files": f"{mechanism}/selected_eclip_files.json",
        "goa_human": f"{EXPERIMENT_ROOT}/inputs/goa_human.gaf.gz",
        "gencode_v29": (
            f"{EXPERIMENT_ROOT}/inputs/gencode.v29.annotation.gtf.gz"
        ),
        "epifactors_complexes_csv": (
            f"{EXPERIMENT_ROOT}/inputs/epifactors/EpiGenes_complexes.csv"
        ),
        "epifactors_complexes_xlsx": (
            f"{EXPERIMENT_ROOT}/inputs/epifactors/EpiGenes_complexes.xlsx"
        ),
        "epifactors_histones_csv": (
            f"{EXPERIMENT_ROOT}/inputs/epifactors/EpiGenes_histones.csv"
        ),
        "epifactors_histones_xlsx": (
            f"{EXPERIMENT_ROOT}/inputs/epifactors/EpiGenes_histones.xlsx"
        ),
        "epifactors_lncrnas_csv": (
            f"{EXPERIMENT_ROOT}/inputs/epifactors/EpiGenes_lncrnas.csv"
        ),
        "epifactors_lncrnas_xlsx": (
            f"{EXPERIMENT_ROOT}/inputs/epifactors/EpiGenes_lncrnas.xlsx"
        ),
        "epifactors_main_csv": (
            f"{EXPERIMENT_ROOT}/inputs/epifactors/EpiGenes_main.csv"
        ),
        "epifactors_main_xlsx": (
            f"{EXPERIMENT_ROOT}/inputs/epifactors/EpiGenes_main.xlsx"
        ),
    }
    return {
        name: input(name, path=path, data_role=DataRole.BENCHMARK)
        for name, path in paths.items()
    }


def declare_process_prior_audit_experiment(
    model_inputs: Mapping[str, StageInputDraft],
    *,
    recovery_stages: tuple[StageDraft, ...] = (),
) -> ExperimentDraft:
    """Bind the audit to current source artifacts without mutating their compiler."""
    required = {
        "catalog",
        "partitions",
        "current_comparison_graph",
        "complex_portal",
        "depmap_relation",
    }
    if set(model_inputs) != required:
        raise ValueError("Process-prior audit model inputs differ")
    local = local_source_inputs()
    recover_inputs = {
        **{
            name: value
            for name, value in local.items()
            if name != "current_comparison_graph_provenance"
        },
        "complex_portal": model_inputs["complex_portal"],
        "depmap_relation": model_inputs["depmap_relation"],
    }
    recovery = stage(
        recover_prior_sources,
        stage_id="recover_prior_sources",
        inputs=recover_inputs,
        outputs={"inventory": benchmark_output("source_inventory.json")},
        file_access="declared",
        reuse="verified",
    )
    identifiers = stage(
        audit_source_identifiers,
        stage_id="audit_source_identifiers",
        inputs={
            "source_manifest": local["source_manifest"],
            "gocam_witnesses": local["gocam_witnesses"],
            "eclip_witnesses": local["eclip_witnesses"],
            "historical_mechanism_graph": local["historical_mechanism_graph"],
            "goa_human": local["goa_human"],
            "epifactors_main_csv": local["epifactors_main_csv"],
            "epifactors_complexes_csv": local["epifactors_complexes_csv"],
            "epifactors_histones_csv": local["epifactors_histones_csv"],
            "epifactors_lncrnas_csv": local["epifactors_lncrnas_csv"],
            "complex_portal": model_inputs["complex_portal"],
            "depmap_relation": model_inputs["depmap_relation"],
            "inventory": recovery.outputs["inventory"],
            "catalog": model_inputs["catalog"],
            "partitions": model_inputs["partitions"],
        },
        outputs={
            "audit": benchmark_output("mapping_audit.json"),
            "records": benchmark_output("mapping_records.jsonl"),
            "assertions": benchmark_output("resolved_assertions.jsonl"),
        },
        file_access="declared",
        reuse="verified",
    )
    semantics = stage(
        audit_assertion_semantics,
        stage_id="audit_assertion_semantics",
        inputs={
            "resolved_assertions": identifiers.outputs["assertions"],
        },
        outputs={
            "assertions": benchmark_output("assertions.jsonl"),
            "summary": benchmark_output("assertion_summary.json"),
        },
        file_access="declared",
        reuse="verified",
    )
    coverage = stage(
        audit_process_coverage,
        stage_id="audit_process_coverage",
        inputs={
            "source_manifest": local["source_manifest"],
            "assertions": semantics.outputs["assertions"],
            "partitions": model_inputs["partitions"],
            "current_comparison_graph": model_inputs[
                "current_comparison_graph"
            ],
            "current_comparison_graph_provenance": local[
                "current_comparison_graph_provenance"
            ],
            "catalog": model_inputs["catalog"],
        },
        outputs={
            "coverage": benchmark_output("coverage.json"),
            "table": benchmark_output("coverage.tsv"),
        },
        file_access="declared",
        reuse="verified",
    )
    review = stage(
        review_and_publish_audit,
        stage_id="review_and_publish_audit",
        inputs={
            "inventory": recovery.outputs["inventory"],
            "mapping_audit": identifiers.outputs["audit"],
            "assertion_summary": semantics.outputs["summary"],
            "coverage": coverage.outputs["coverage"],
        },
        outputs={
            "audit": benchmark_output("AUDIT.md"),
            "decisions": benchmark_output("decision_ledger.json"),
        },
        file_access="declared",
        reuse="never",
    )
    stages: tuple[StageDraft, ...] = (
        *recovery_stages,
        recovery,
        identifiers,
        semantics,
        coverage,
        review,
    )
    return experiment(
        experiment_id=EXPERIMENT_ID,
        variants=(
            variant("canonical", stages=stages, estimator=review.outputs["audit"]),
        ),
        replicates=(replicate(seed=0),),
    )
