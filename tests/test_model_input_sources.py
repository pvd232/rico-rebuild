"""Check reconstruction references, held-out truth, and download ancestry requirements."""

import json
from pathlib import Path

import pytest
from viper.authoring import InternalSpecDraft
from viper.references import GcsFileRef

from rico.plans.mil import declare_training_pipeline
from rico.plans.model_inputs import DATASET_FILES, ModelName, load_model_inputs
from rico.stages.mil.config import MILTrainConfig

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("model", ("mil", "hopfield"))
def test_sources_are_portable_reconstruction_references(model: ModelName) -> None:
    """Bind final assemblies instead of downloads of historical prepared bundles."""
    inputs = load_model_inputs(ROOT / f"configs/inputs/{model}.json", model)
    for name, value in inputs.items():
        assert isinstance(value.run.stored_at, GcsFileRef)
        if name in DATASET_FILES[model]:
            assert value.artifact.stage_id == f"build_{model}_dataset"
            assert value.data_role == "validation"
        else:
            assert value.artifact.stage_id == "build_benchmark_truth"
            assert value.data_role == "benchmark"


def test_missing_source_fails_before_constructing_model_plan(tmp_path: Path):
    """Require every reconstructed component before execution can begin."""
    inputs = json.loads((ROOT / "configs/inputs/mil.json").read_text())
    del inputs["dependency"]
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(inputs))
    with pytest.raises(ValueError, match="required dataset"):
        load_model_inputs(path, "mil")


def test_mil_uses_shared_family_and_requires_download_ancestry():
    """Keep the assembled Family64 and exclude HOLD truth from the training graph."""
    inputs = load_model_inputs(ROOT / "configs/inputs/mil.json", "mil")
    stages, training, _ = declare_training_pipeline(
        {
            name: inputs[name]
            for name in (
                "response_data",
                "dependency",
                "manifest",
                "cell_pool",
                "tune_truth",
            )
        },
        MILTrainConfig(),
    )
    for stage in stages:
        assert isinstance(stage.spec, InternalSpecDraft)
        assert stage.spec.input_roots == "download"
    assert "benchmark_truth" not in training.spec.inputs
    assert "memberships" not in training.spec.inputs
    assert "fit_family64" not in {stage.stage_id for stage in stages}
    assert "annotation_memberships" not in {stage.stage_id for stage in stages}


@pytest.mark.parametrize(
    "name,role", (("response_data", "eval"), ("benchmark_truth", "validation"))
)
def test_reconstructed_inputs_reject_role_changes(tmp_path: Path, name: str, role: str):
    """Reject evaluation inputs in training and benchmark-truth downgrades."""
    inputs = json.loads((ROOT / "configs/inputs/mil.json").read_text())
    inputs[name]["data_role"] = role
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(inputs))
    with pytest.raises(ValueError, match="artifact role differs"):
        load_model_inputs(path, "mil")
