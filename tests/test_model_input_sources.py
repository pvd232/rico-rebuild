"""Check immutable model sources, role separation, and consumer ancestry rules."""

import json
from pathlib import Path

import pytest
from viper.artifacts import StageArtifactRef
from viper.authoring import DownloadSpecDraft, InternalSpecDraft, run_artifact
from viper.references import GcsFileRef, ResolvedRunRef

from rico.commands.acquire_model_inputs import load_model_inputs
from rico.plans.mil import declare_evaluation_data, declare_training_pipeline
from rico.plans.model_inputs import (
    DATASET_FILES,
    ModelName,
    declare_model_downloads,
    load_model_sources,
)
from rico.stages.mil.config import MILTrainConfig

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("model", ("mil", "hopfield"))
def test_sources_bind_complete_bodies_and_origin_credentials(model: ModelName) -> None:
    """Require byte identities, restricted credentials, and isolated HOLD download."""
    requests = load_model_sources(ROOT / f"configs/inputs/{model}.json", model)
    stages = declare_model_downloads(model, requests)
    for name, stage in zip(DATASET_FILES[model], stages, strict=True):
        assert isinstance(stage.spec, DownloadSpecDraft)
        request = stage.spec.inputs["source"]
        assert request.expected_body_bytes > 0
        assert request.expected_body_sha256 in str(
            request.url
        ) or request.version in str(request.url)
        assert request.credentials is not None
        assert request.credentials.variable == "RICO_DATA_TOKEN"
        assert stage.spec.policy.allowed_hosts == frozenset({"storage.googleapis.com"})
        assert stage.spec.policy.max_redirects == 0
        assert (stage.spec.outputs["source"].data_role == "benchmark") == (
            name == "hold_truth"
        )


def test_missing_source_fails_before_creating_download_plan():
    """A prepared file cannot silently fall back to a local path."""
    requests = load_model_sources(ROOT / "configs/inputs/mil.json", "mil")
    del requests["dependency"]
    with pytest.raises(ValueError, match="required dataset"):
        declare_model_downloads("mil", requests)


def test_mil_preparation_and_training_require_download_ancestry():
    """Require roots through response, controls, Family64, teacher, and predictor."""
    requests = load_model_sources(ROOT / "configs/inputs/mil.json", "mil")
    downloads = declare_model_downloads("mil", requests)
    acquired = {
        name: stage.outputs["source"]
        for name, stage in zip(DATASET_FILES["mil"], downloads, strict=True)
    }
    truth = declare_evaluation_data(acquired.pop("hold_truth"))
    annotations = {name: acquired.pop(name) for name in ("catalog", "memberships")}
    stages, training, _ = declare_training_pipeline(
        acquired, MILTrainConfig(), annotation_inputs=annotations
    )
    assert isinstance(truth.spec, InternalSpecDraft)
    assert truth.spec.input_roots == "download"
    for stage in stages:
        assert isinstance(stage.spec, InternalSpecDraft)
        assert stage.spec.input_roots == "download"
    assert "hold_truth" not in training.spec.inputs
    assert "memberships" not in training.spec.inputs
    assert "fit_family64" in {stage.stage_id for stage in stages}


def test_reconstructed_mil_inputs_keep_validation_roles(tmp_path: Path) -> None:
    """Accept conservative validation ancestry and reject evaluation inputs during training."""
    producer = ResolvedRunRef(
        sha256="a" * 64,
        bytes=1000,
        stored_at=GcsFileRef(
            bucket="source-test",
            prefix="viper",
            owner="owner",
            workspace="rico",
            revision="b" * 64,
            path="experiments/source/runs/canonical/run/resolved.yaml",
        ),
    )
    names = set(DATASET_FILES["mil"]) - {"hold_truth"} | {
        "benchmark_split",
        "benchmark_truth",
    }
    inputs = {
        name: run_artifact(
            producer,
            StageArtifactRef(stage_id="source", artifact_name=name),
            path=f"inputs/mil/{name}",
            data_role="benchmark" if name.startswith("benchmark_") else "validation",
        ).model_dump(mode="json")
        for name in names
    }
    path = tmp_path / "model_inputs.json"
    path.write_text(json.dumps(inputs))
    assert all(
        value.data_role == "validation"
        for name, value in load_model_inputs(path, "mil").items()
        if not name.startswith("benchmark_")
    )
    inputs["response_data"]["data_role"] = "eval"
    path.write_text(json.dumps(inputs))
    with pytest.raises(ValueError, match="artifact role differs"):
        load_model_inputs(path, "mil")
