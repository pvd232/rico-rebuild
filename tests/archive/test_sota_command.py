from __future__ import annotations

from pathlib import Path

from rico.commands.sota import (
    DEFAULT_MANIFEST,
    collect_local_input_inventory,
    collect_prior_source_runs,
    load_sota_manifest,
    planned_sota_arguments,
    validate_source_inventory,
)

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ID = "cluster64_hopfield_fit_only_control_clusters_direct_whiten"
EXPERIMENT_ID = (
    "k562_cluster64_hopfield_fit_only_control_clusters_direct_whiten_scratch_centered"
)
VARIANT_ID = "cluster64_unrotated_direct_whiten_svd64_fit_only_mps_k1600"
MULTIPLEX_RUN_ID = "01M342B45VQG4ST2Z4B99F5239"
CTRL19_RUN_ID = "01M34Z9Q3G6FXR9N79D0FXC5T8"
RESPONSE_BUNDLE_RUN_ID = "01M3505RBVD06KBSXXWYFAG6SK"
HOPFIELD_RUN_ID = "01M350EMYD91KJJWN5KW54PMVX"
GENE_CATALOG_RUN_ID = "01M365WFP4CFV7M6BYM2JZWWGQ"
PROTEIN_DOMAINS_RUN_ID = "01M3672R11HC6WQNRGN6XQG0MT"


def test_sota_manifest_names_promoted_benchmark_and_run() -> None:
    manifest = load_sota_manifest(ROOT, DEFAULT_MANIFEST)

    promoted = manifest["promoted_sota"]
    assert promoted["benchmark_id"] == BENCHMARK_ID
    assert promoted["experiment_id"] == EXPERIMENT_ID
    assert promoted["variant_id"] == VARIANT_ID
    assert promoted["promoted_run_id"] == HOPFIELD_RUN_ID
    assert promoted["rounded_pearson_delta"] == 0.58


def test_sota_plan_rebuilds_source_prior_family64_by_default() -> None:
    planned = planned_sota_arguments(ROOT)

    assert planned["device_type"] == "mps"
    assert planned["variant_keys"] == (VARIANT_ID,)
    assert planned["experiment_id"] == EXPERIMENT_ID
    assert planned["benchmark_id"] == BENCHMARK_ID
    assert (
        planned["benchmark_spec"]
        == ROOT
        / "benchmarks/cluster64_hopfield_fit_only_control_clusters_direct_whiten.spec.yaml"
    )
    assert planned["multiplex_run"] is None
    assert planned["rebuild_multiplex_from_source_priors"]
    assert planned["coefficient_run"] is None
    assert planned["response_base_run"] is None
    assert planned["ctrl19_run"] is None
    assert planned["response_bundle_run"] is None
    assert planned["threshold"] == 0.58


def test_sota_plan_can_resume_response_preparation_runs() -> None:
    planned = planned_sota_arguments(
        ROOT,
        coefficient_run="experiments/coefficient/resolved.yaml",
        response_base_run="experiments/response_base/resolved.yaml",
    )

    assert planned["coefficient_run"] == "experiments/coefficient/resolved.yaml"
    assert planned["response_base_run"] == "experiments/response_base/resolved.yaml"


def test_sota_plan_can_reuse_promoted_multiplex_only() -> None:
    planned = planned_sota_arguments(ROOT, reuse_promoted_multiplex=True)

    assert isinstance(planned["multiplex_run"], str)
    assert planned["multiplex_run"].startswith("viper://")
    assert MULTIPLEX_RUN_ID in planned["multiplex_run"]
    assert not planned["rebuild_multiplex_from_source_priors"]
    assert planned["ctrl19_run"] is None
    assert planned["response_bundle_run"] is None


def test_sota_plan_can_reuse_all_promoted_intermediates() -> None:
    planned = planned_sota_arguments(ROOT, reuse_promoted_intermediates=True)

    assert isinstance(planned["multiplex_run"], str)
    assert isinstance(planned["ctrl19_run"], str)
    assert isinstance(planned["response_bundle_run"], str)
    assert MULTIPLEX_RUN_ID in planned["multiplex_run"]
    assert planned["ctrl19_run"].startswith("viper://")
    assert planned["response_bundle_run"].startswith("viper://")
    assert CTRL19_RUN_ID in planned["ctrl19_run"]
    assert RESPONSE_BUNDLE_RUN_ID in planned["response_bundle_run"]
    assert not planned["rebuild_multiplex_from_source_priors"]


def test_sota_plan_can_reuse_source_prior_intermediates() -> None:
    planned = planned_sota_arguments(ROOT, reuse_source_prior_intermediates=True)

    assert planned["rebuild_multiplex_from_source_priors"]
    assert planned["multiplex_run"] is None
    assert isinstance(planned["gene_catalog_run"], str)
    assert isinstance(planned["protein_domains_run"], str)
    assert planned["interaction_family_run"] is None
    assert GENE_CATALOG_RUN_ID in planned["gene_catalog_run"]
    assert PROTEIN_DOMAINS_RUN_ID in planned["protein_domains_run"]


def test_sota_manifest_source_inventory_matches_import_closure() -> None:
    manifest = load_sota_manifest(ROOT, DEFAULT_MANIFEST)

    validate_source_inventory(ROOT, manifest)


def test_sota_manifest_records_primary_artifacts_and_cloud_pointers() -> None:
    manifest = load_sota_manifest(ROOT, DEFAULT_MANIFEST)
    artifacts = {item["name"]: item for item in manifest["artifact_inventory"]}

    assert artifacts["promoted_hopfield_run"]["run_id"] == HOPFIELD_RUN_ID
    assert (
        artifacts["promoted_pearson_delta_report"]["prediction_sha256"]
        == "c6ed0a4123d04607cd27c5dbc38e135fa62237c84b53ad63e3c7a88871877289"
    )
    assert artifacts["multiplex_family64_run"]["run_id"] == MULTIPLEX_RUN_ID
    assert (
        artifacts["build_cluster64_descriptors.family64"]["stored_at"]["kind"] == "gcs"
    )
    assert (
        artifacts["build_cluster64_descriptors.response_targets"]["stored_at"]["kind"]
        == "gcs"
    )


def test_sota_manifest_records_prior_source_run_inventory() -> None:
    manifest = load_sota_manifest(ROOT, DEFAULT_MANIFEST)

    assert manifest["prior_source_runs"] == collect_prior_source_runs()
    assert all(
        source_run.startswith("viper://")
        for source_run in manifest["prior_source_runs"].values()
    )


def test_sota_manifest_records_resolved_source_prior_intermediates() -> None:
    manifest = load_sota_manifest(ROOT, DEFAULT_MANIFEST)
    intermediates = manifest["source_prior_intermediate_runs"]

    assert GENE_CATALOG_RUN_ID in intermediates["gene_catalog_run"]
    assert PROTEIN_DOMAINS_RUN_ID in intermediates["protein_domains_run"]
    assert intermediates["interaction_family_run"] is None


def test_sota_manifest_records_local_prior_evidence_inputs() -> None:
    manifest = load_sota_manifest(ROOT, DEFAULT_MANIFEST)

    assert manifest["local_input_inventory"] == collect_local_input_inventory(ROOT)
    assert {item["path"] for item in manifest["local_input_inventory"]} == {
        "evidence/priors/source_catalog.json",
        "evidence/priors/uniprot_feature_sources.json",
    }
