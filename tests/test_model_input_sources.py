"""Check reconstruction references, held-out truth, and download ancestry requirements."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from pydantic import TypeAdapter
from viper.artifact_values import ArtifactPointer
from viper.authoring import ComputationDraft, input
from viper.references import is_gcs_file
from viper.roles import DataRole

from rico.commands import rebuild_hopfield_inputs
from rico.plans.mil import declare_training_pipeline
from rico.plans.model_inputs import DATASET_FILES, ModelName, load_model_inputs
from rico.stages.mil.config import MILTrainConfig

ROOT = Path(__file__).resolve().parents[1]


def archived_pointers(model: ModelName) -> dict[str, ArtifactPointer]:
    """Represent archived GCS file locations in the current pointer schema for tests.

    This checks the saved SHA-256, size and stage selection without fetching
    historical training data. The production loader only accepts current pointers.
    """
    raw = json.loads(
        (ROOT / f"archive/configs/inputs/{model}_filtered_ot_20261005.json").read_text()
    )
    pointers: dict[str, ArtifactPointer] = {}
    for name, ref in raw.items():
        run = ref["run"]
        address = run.pop("stored_at")
        path = address.pop("path")
        run["stored_at"] = {"snapshot": address, "path": path}
        pointers[name] = ArtifactPointer.model_validate(
            {"run": run, "artifact": ref["artifact"]}
        )
        assert ref["data_role"] == (
            "validation" if name in DATASET_FILES[model] else "benchmark"
        )
    return pointers


def save_pointers(path: Path, pointers: dict[str, ArtifactPointer]) -> None:
    path.write_bytes(TypeAdapter(dict[str, ArtifactPointer]).dump_json(pointers))


@pytest.mark.parametrize("model", ("mil", "hopfield"))
def test_sources_are_portable_reconstruction_references(
    model: ModelName, tmp_path: Path
) -> None:
    """The producer determines the role of every selected output."""
    pointers = archived_pointers(model)
    path = tmp_path / "inputs.json"
    save_pointers(path, pointers)
    artifacts = {
        pin.occurrence(): Mock(
            pointer=pin,
            data_role=DataRole.TUNE
            if name in DATASET_FILES[model]
            else DataRole.BENCHMARK,
        )
        for name, pin in pointers.items()
    }

    # Both the dataset and the benchmark publish an output named "split".
    # Resolve by run, producer stage and output name, as VIPER does.
    def resolve(pointer: ArtifactPointer, *, root: Path) -> Mock:
        return artifacts[pointer.occurrence()]

    with patch("rico.plans.model_inputs.artifact", side_effect=resolve):
        inputs = load_model_inputs(path, model)
    for name, value in inputs.items():
        assert is_gcs_file(value.pointer.run.stored_at)
        assert value.pointer == pointers[name]
        if name in DATASET_FILES[model]:
            assert value.pointer.artifact.stage_id == f"build_{model}_dataset"
            assert value.data_role == DataRole.TUNE
        else:
            assert value.pointer.artifact.stage_id == "build_benchmark_truth"
            assert value.data_role == DataRole.BENCHMARK


def test_missing_source_fails_before_constructing_model_plan(tmp_path: Path):
    """Require every reconstructed component before execution can begin."""
    inputs = archived_pointers("mil")
    del inputs["dependency"]
    path = tmp_path / "inputs.json"
    save_pointers(path, inputs)
    with (
        patch("rico.plans.model_inputs.artifact"),
        pytest.raises(ValueError, match="required dataset"),
    ):
        load_model_inputs(path, "mil")


def test_mil_uses_shared_family_and_requires_download_ancestry():
    """Keep the assembled Family64 and exclude HOLD truth from the training graph."""
    inputs = {
        name: input(name, path=f"inputs/{filename}", data_role=DataRole.TUNE)
        for name, filename in DATASET_FILES["mil"].items()
    }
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
        assert isinstance(stage.spec, ComputationDraft)
        assert stage.spec.input_roots == "download"
    assert "benchmark_truth" not in training.spec.inputs
    assert "memberships" not in training.spec.inputs
    assert "fit_family64" not in {stage.stage_id for stage in stages}
    assert "annotation_memberships" not in {stage.stage_id for stage in stages}


@pytest.mark.parametrize(
    "name,role", (("response_data", DataRole.TEST), ("benchmark_truth", DataRole.TUNE))
)
def test_reconstructed_inputs_reject_role_changes(
    tmp_path: Path, name: str, role: DataRole
):
    """Reject evaluation inputs in training and benchmark-truth downgrades."""
    pointers = archived_pointers("mil")
    path = tmp_path / "inputs.json"
    save_pointers(path, pointers)
    resolved = {
        k: Mock(
            data_role=DataRole.TUNE if k in DATASET_FILES["mil"] else DataRole.BENCHMARK
        )
        for k in pointers
    }
    resolved[name].data_role = role
    with (
        patch("rico.plans.model_inputs.artifact", side_effect=list(resolved.values())),
        pytest.raises(ValueError, match="artifact role differs"),
    ):
        load_model_inputs(path, "mil")


@pytest.mark.parametrize("reuse_truth", (False, True))
def test_hopfield_assembly_reuses_saved_benchmark_truth(
    tmp_path: Path, reuse_truth: bool
) -> None:
    """Reuse exact benchmark references while excluding the raw-atlas truth stage."""
    current = archived_pointers("hopfield")
    benchmark = {
        name: Mock(pointer=current[name], data_role=DataRole.BENCHMARK)
        for name in ("benchmark_split", "benchmark_truth")
    }
    source = ROOT / "configs/inputs/control_comparison_hopfield.json"
    declared = {
        name: input(name, path=f"inputs/{name}", data_role=DataRole.TRAIN)
        for name in json.loads(source.read_bytes())
    }
    if reuse_truth:
        for name in ("raw_atlas", "slim_atlas", "control_state"):
            del declared[name]
    reference = current["responses"].run
    with (
        patch.object(rebuild_hopfield_inputs, "resolve_inputs", return_value=declared),
        patch.object(rebuild_hopfield_inputs, "plan") as plan,
        patch.object(
            rebuild_hopfield_inputs.execution,
            "run",
            return_value=Mock(
                status="succeeded", path=tmp_path / "resolved.yaml", reference=reference
            ),
        ),
    ):
        result = rebuild_hopfield_inputs.execute(
            ROOT, source, benchmark_inputs=benchmark if reuse_truth else None
        )
    stages = plan.call_args.kwargs["experiment"].variants["canonical"].stages
    assert list(stages) == (
        ["build_hopfield_dataset"]
        if reuse_truth
        else ["build_hopfield_dataset", "build_benchmark_truth"]
    )
    assembled = TypeAdapter(dict[str, ArtifactPointer]).validate_json(
        result.read_bytes()
    )
    assert set(assembled) == set(current)
    for name in benchmark:
        if reuse_truth:
            assert assembled[name] == current[name]
        else:
            assert assembled[name].run == reference
            assert assembled[name].artifact.stage_id == "build_benchmark_truth"
