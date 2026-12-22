"""Validate the isolated process-prior audit wiring and immutable source pins."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from viper.authoring import ComputationDraft, input
from viper.config import BuildConfig, DiagnosticConfig
from viper.roles import DataRole

from rico.commands.process_prior_audit import (
    LEGACY_COMPLEX_PORTAL,
    LEGACY_DEP_MAP,
    _legacy_request,
    summarize_result,
)
from rico.plans.priors.process_prior_audit import (
    declare_process_prior_audit_experiment,
)

COMPLEX_SHA256 = (
    "29d3aeec7ede35e8686de3cf73620b5871c3e68d7ca069385153a9b28e80012a"
)
DEPMAP_SHA256 = (
    "233492bdb9ea5652456c46c442c6189946e726d590be9e3ef44c428e9a79f348"
)


def _model_inputs():
    return {
        name: input(
            name,
            path=f"fixtures/{name}",
            data_role=DataRole.BENCHMARK,
        )
        for name in (
            "catalog",
            "partitions",
            "current_comparison_graph",
            "complex_portal",
            "depmap_relation",
        )
    }


def test_plan_is_five_isolated_audit_stages_with_one_terminal_diagnostic() -> None:
    """Keep the audit read-only and its diagnostic terminal."""
    study = declare_process_prior_audit_experiment(_model_inputs())
    selected = study.variants["canonical"]

    assert tuple(selected.stages) == (
        "recover_prior_sources",
        "audit_source_identifiers",
        "audit_assertion_semantics",
        "audit_process_coverage",
        "review_and_publish_audit",
    )
    provenance = "current_comparison_graph_provenance"
    assert provenance not in selected.stages["recover_prior_sources"].spec.inputs
    assert provenance in selected.stages["audit_process_coverage"].spec.inputs
    for stage_id, stage in selected.stages.items():
        assert isinstance(stage.spec, ComputationDraft)
        expected = (
            DiagnosticConfig
            if stage_id == "review_and_publish_audit"
            else BuildConfig
        )
        assert isinstance(stage.spec.config, expected)
        assert {
            declared.data_role for declared in stage.spec.outputs.values()
        } == {DataRole.BENCHMARK}
    assert selected.estimator.producer.stage_id == "review_and_publish_audit"
    assert selected.estimator.output_name == "audit"


def test_plan_rejects_missing_or_extra_model_inputs() -> None:
    """Prevent accidental substitution of the reviewed model surfaces."""
    missing = _model_inputs()
    del missing["current_comparison_graph"]
    with pytest.raises(ValueError, match="model inputs differ"):
        declare_process_prior_audit_experiment(missing)

    extra = _model_inputs()
    extra["response_data"] = input(
        "response_data",
        path="fixtures/response_data",
        data_role=DataRole.TRAIN,
    )
    with pytest.raises(ValueError, match="model inputs differ"):
        declare_process_prior_audit_experiment(extra)


@pytest.mark.parametrize(
    ("path", "version", "expected_bytes", "expected_sha256"),
    (
        (
            LEGACY_COMPLEX_PORTAL,
            "historical_current_2026_07_17",
            5_292_514,
            COMPLEX_SHA256,
        ),
        (
            LEGACY_DEP_MAP,
            "DepMap_24Q4_derived_relation",
            150_721,
            DEPMAP_SHA256,
        ),
    ),
)
def test_legacy_recovery_requests_pin_exact_authenticated_bytes(
    path: str,
    version: str,
    expected_bytes: int,
    expected_sha256: str,
) -> None:
    """Require exact GCS object identity before an audit can consume it."""
    request = _legacy_request(
        path,
        version=version,
        expected_bytes=expected_bytes,
        expected_sha256=expected_sha256,
    )

    assert str(request.url) == (
        "https://storage.googleapis.com/mantra-mlfg-prod-uscentral1-8e7a/"
        f"{path}"
    )
    assert request.version == version
    assert request.expected_body_bytes == expected_bytes
    assert request.expected_body_sha256 == expected_sha256
    assert request.credentials is not None
    assert request.credentials.variable == "RICO_DATA_TOKEN"


class _Dumpable:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def model_dump(self, *, mode: str) -> dict[str, object]:
        assert mode == "json"
        return self.payload


class _AmbiguousOutputs:
    def __getitem__(self, key: str) -> object:
        raise AssertionError(f"ambiguous named output was accessed: {key}")


def test_summary_uses_estimator_output_when_named_audit_outputs_repeat(
    tmp_path: Path,
) -> None:
    """Select VIPER's declared estimator instead of an ambiguous output name."""
    result = SimpleNamespace(
        status="succeeded",
        path=Path("experiments/audit/runs/canonical/run/resolved.yaml"),
        reference=_Dumpable({"run_id": "run"}),
        output=SimpleNamespace(
            pointer=_Dumpable({"path": "artifacts/review/AUDIT.md"})
        ),
        outputs=_AmbiguousOutputs(),
    )

    summary = summarize_result(tmp_path, cast(Any, result))

    assert summary["status"] == "succeeded"
    assert summary["audit_artifact"] == {
        "path": "artifacts/review/AUDIT.md"
    }
