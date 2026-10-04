from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from rico.commands.run_cluster64_hopfield import (
    EVALUATION_REPORT_PATH,
    _family64_device,
    _find_pearson_delta_report,
    _require_stored_multiplex_run,
    _reuse_run_reference,
    _validate_multiplex_rebuild_plan,
)
from rico.experiments.cluster64_hopfield import CLUSTER64_VARIANTS
from rico.experiments.response_targets import (
    declare_coefficient_targets_from_response_bundle_experiment,
    declare_response_target_base_from_bundle_experiment,
)
from viper.authoring import input as viper_input
from viper.execution.results import RunResult
from viper.references import GcsFileRef, ResolvedRunRef

RUN_ROOT = (
    "experiments/k562_cluster64_hopfield_v5/runs/cluster64_canonical_sota_v5"
    "/01M2Z9TN42N22VJ9H39KZZRE1R"
)


def _result(root: Path, *, store_commit: str) -> SimpleNamespace:
    snapshot = SimpleNamespace(
        kind="local",
        workspace=root,
        store=".viper/store",
        commit=store_commit,
    )
    stage = SimpleNamespace(
        stage_id="evaluate_hopfield",
        snapshot=snapshot,
        resolved_spec=SimpleNamespace(
            path=f"{RUN_ROOT}/stages/evaluate_hopfield/resolved.yaml"
        ),
    )
    latest_attempt = SimpleNamespace(resolved_stages=(stage,))
    return SimpleNamespace(
        path=root / RUN_ROOT / "resolved.yaml",
        latest_attempt=latest_attempt,
        status="succeeded",
    )


def test_find_pearson_delta_report_uses_local_store_when_run_tree_lacks_report(
    tmp_path: Path,
) -> None:
    report = tmp_path / ".viper/store/revabc" / RUN_ROOT / EVALUATION_REPORT_PATH
    report.parent.mkdir(parents=True)
    report.write_text(
        json.dumps({"candidate": {"pearson_delta": 0.5711996429072174}}),
        encoding="utf-8",
    )

    result = cast(RunResult, _result(tmp_path, store_commit="revabc"))

    assert _find_pearson_delta_report(tmp_path, result) == report


def test_find_pearson_delta_report_prefers_run_tree_report(tmp_path: Path) -> None:
    result = cast(RunResult, _result(tmp_path, store_commit="revabc"))
    local_report = (
        result.path.parent
        / "archive/exports/evaluate_hopfield/evaluation_report/hopfield/evaluation"
        / "pearson_delta.json"
    )
    local_report.parent.mkdir(parents=True)
    local_report.write_text(
        json.dumps({"candidate": {"pearson_delta": 0.5753614327934133}}),
        encoding="utf-8",
    )
    store_report = tmp_path / ".viper/store/revabc" / RUN_ROOT / EVALUATION_REPORT_PATH
    store_report.parent.mkdir(parents=True)
    store_report.write_text(
        json.dumps({"candidate": {"pearson_delta": 0.5711996429072174}}),
        encoding="utf-8",
    )

    assert _find_pearson_delta_report(tmp_path, result) == local_report


def test_reported_sota_lockdown_variant_matches_stated_parameters() -> None:
    spec = CLUSTER64_VARIANTS["cluster64_reported_sota_lockdown"]

    assert spec.infer.topk == 960
    assert spec.infer.adaptive_tau_min == 0.050
    assert spec.infer.adaptive_tau_max == 0.400
    assert spec.infer.adaptive_theta == 0.70
    assert spec.infer.dual_space_base_weight == 0.25
    assert spec.infer.dual_space_ood_weight == 0.40
    assert spec.infer.prior_ridge_lambda == 50.0
    assert spec.infer.prior_feature_start == 64
    assert spec.infer.prior_feature_end == 128
    assert spec.infer.prior_prediction_space == "coefficient"
    assert spec.infer.residual_ridge_lambda == 25000.0
    assert spec.infer.residual_correction_mode == "full_composite_loo"
    assert spec.infer.residual_weight == 0.15
    assert spec.infer.snr_alpha == 0.25
    assert spec.infer.snr_power == 0.40


def test_fit_only_encoder_variant_overrides_training_surface() -> None:
    spec = CLUSTER64_VARIANTS["cluster64_reported_sota_lockdown"]
    override = spec.train.model_copy(
        update={
            "train_splits": ("fit",),
            "prediction_memory_splits": ("fit",),
            "monitor_split": "tune",
            "target_topk": 1600,
            "prediction_topk": 1600,
            "epochs": 90,
        }
    )

    assert override.train_splits == ("fit",)
    assert override.prediction_memory_splits == ("fit",)
    assert override.monitor_split == "tune"
    assert override.target_topk == 1600
    assert override.prediction_topk == 1600
    assert override.epochs == 90


def test_family64_rebuild_uses_requested_accelerator() -> None:
    """Preserve MPS when source-prior family64 is rebuilt for an MPS run."""
    assert _family64_device("mps") == "mps"
    assert _family64_device("cuda") == "cuda"
    assert _family64_device("cpu") == "cpu"


def test_direct_whiten_variant_uses_zscore_training_geometry() -> None:
    spec = CLUSTER64_VARIANTS[
        "cluster64_unrotated_direct_whiten_svd64_fit_only_mps_k1600"
    ]

    assert spec.train.coefficient_geometry == "zscore"


def test_direct_whiten_variant_uses_ppi_svd_refinement_and_single_inference_path() -> (
    None
):
    spec = CLUSTER64_VARIANTS[
        "cluster64_unrotated_direct_whiten_svd64_fit_only_mps_k1600"
    ]

    assert spec.svd_refine is not None
    assert spec.svd_refine.response_svd_start == 64
    assert spec.svd_refine.response_svd_end == 128
    assert spec.svd_refine.neighbor_count == 4
    assert spec.svd_refine.alpha == 0.38
    assert spec.svd_refine.ppi_power == 0.35
    assert spec.svd_refine.steps == 1
    assert spec.infer.topk == 1200
    assert spec.infer.prior_fusion_enabled
    assert spec.infer.prior_prediction_space == "coefficient"
    assert spec.infer.dual_space_enabled
    assert not spec.infer.residual_correction_enabled
    assert not spec.infer.snr_weighting_enabled


def test_cluster64_runner_requires_stored_multiplex_family64_run() -> None:
    with pytest.raises(ValueError, match="requires --multiplex-run"):
        _require_stored_multiplex_run(None)

    selected = Path("experiments/family64/runs/canonical/01ABC/resolved.yaml")

    assert _require_stored_multiplex_run(selected) == selected


def test_source_prior_rebuild_rejects_reused_multiplex_run() -> None:
    with pytest.raises(ValueError, match="cannot also receive multiplex_run"):
        _validate_multiplex_rebuild_plan(
            rebuild_multiplex_from_source_priors=True,
            multiplex_run="viper://pvd232/rico_rebuild@" + "a" * 64 + "/run",
            ctrl19_run=None,
            response_bundle_run=None,
        )


def test_source_prior_rebuild_rejects_downstream_reuse() -> None:
    with pytest.raises(ValueError, match="cannot reuse ctrl19_run"):
        _validate_multiplex_rebuild_plan(
            rebuild_multiplex_from_source_priors=True,
            multiplex_run=None,
            ctrl19_run="viper://pvd232/rico_rebuild@" + "b" * 64 + "/run",
            response_bundle_run=None,
        )


def test_cluster64_runner_reuses_viper_cloud_run_uri(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selected = (
        "viper://pvd232/rico_rebuild@"
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"
        "experiments/family64/runs/canonical/01ABC/resolved.yaml"
    )
    calls: list[object] = []
    reference = ResolvedRunRef(
        sha256="b" * 64,
        bytes=7,
        stored_at=GcsFileRef(
            bucket="bucket",
            owner="pvd232",
            workspace="rico_rebuild",
            revision="c" * 64,
            path="experiments/family64/runs/canonical/01ABC/resolved.yaml",
        ),
    )

    def resolve_run_reference(root: Path, source: object) -> ResolvedRunRef:
        calls.append(source)
        return reference

    monkeypatch.setattr(
        "rico.commands.run_cluster64_hopfield.execution.resolve_run_reference",
        resolve_run_reference,
    )

    run_id, resolved, cloud_ref = _reuse_run_reference(tmp_path, selected)

    assert calls == [selected]
    assert run_id == "01ABC"
    assert resolved == reference
    assert cloud_ref["stored_at"]["kind"] == "gcs"


def test_response_bundle_extraction_inputs_match_viper_stage_keys() -> None:
    response_target_bundle = viper_input(
        "response_target_bundle",
        path="experiments/rotation_free_response_targets/response_target_bundle.npz",
        data_role="training",
    )
    response_target_bundle_metadata = viper_input(
        "response_target_bundle_metadata",
        path="experiments/rotation_free_response_targets/response_target_bundle.json",
        data_role="training",
    )

    coefficient_experiment = (
        declare_coefficient_targets_from_response_bundle_experiment(
            response_target_bundle=response_target_bundle
        )
    )
    base_experiment = declare_response_target_base_from_bundle_experiment(
        response_target_bundle=response_target_bundle,
        response_target_bundle_metadata=response_target_bundle_metadata,
    )

    coefficient_stage = coefficient_experiment.variants["canonical"].stages[
        "extract_coefficient_targets"
    ]
    base_stage = base_experiment.variants["canonical"].stages[
        "extract_response_target_base"
    ]
    assert tuple(coefficient_stage.spec.inputs) == ("response_target_bundle",)
    assert tuple(base_stage.spec.inputs) == (
        "response_target_bundle",
        "response_target_bundle_metadata",
    )
