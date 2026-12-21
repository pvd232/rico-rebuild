"""Check reconstruction references, held-out truth, and download ancestry requirements."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from pydantic import TypeAdapter
from viper.artifact_values import ArtifactPointer, StageArtifactRef
from viper.authoring import ComputationDraft, input
from viper.references import is_gcs_file
from viper.roles import DataRole

from rico.commands import rebuild_hopfield_inputs, rebuild_source_foundation
from rico.commands.rebuild_models import step
from rico.plans.atlas_foundation import K562_GWPS_REQUEST
from rico.plans.mil import declare_training_pipeline
from rico.plans.model_inputs import (
    DATASET_FILES,
    ModelName,
    load_model_inputs,
    read_references,
    write_references,
)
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


@pytest.mark.parametrize("model", ("mil", "hopfield"))
def test_sources_are_portable_reconstruction_references(
    model: ModelName, tmp_path: Path
) -> None:
    """The producer determines the role of every selected output."""
    pointers = archived_pointers(model)
    path = tmp_path / "inputs.json"
    write_references(path, pointers)
    artifacts = [
        Mock(
            pointer=pin,
            data_role=DataRole.TUNE
            if name in DATASET_FILES[model]
            else DataRole.BENCHMARK,
        )
        for name, pin in pointers.items()
    ]

    with patch("rico.plans.model_inputs.artifact", side_effect=artifacts) as resolve:
        inputs = load_model_inputs(path, model)
    assert [call.args[0] for call in resolve.call_args_list] == list(pointers.values())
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
    write_references(path, inputs)
    with (
        patch("rico.plans.model_inputs.artifact"),
        pytest.raises(ValueError, match="required dataset"),
    ):
        load_model_inputs(path, "mil")


def test_mil_uses_shared_family_and_requires_download_ancestry():
    """Keep the assembled Family and exclude HOLD truth from the training graph."""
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
    assert "fit_family" not in {stage.stage_id for stage in stages}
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
    write_references(path, pointers)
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
        patch("rico.commands.compute.plan") as plan,
        patch(
            "viper.execution.run",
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


def test_resume_requires_the_inputs_that_produced_a_saved_dataset(
    tmp_path: Path,
) -> None:
    """A stale output file alone cannot establish which perturbation split was used."""
    pins = archived_pointers("hopfield")
    write_references(tmp_path / "hopfield" / "outputs.json", pins)
    build = Mock()
    with pytest.raises(ValueError, match="without its inputs.json"):
        step(tmp_path, "hopfield", {"split": pins["split"]}, build)
    build.assert_not_called()


def test_resume_distinguishes_training_and_benchmark_splits(tmp_path: Path) -> None:
    """Both outputs are called split, but they come from different VIPER stages."""
    pins = archived_pointers("hopfield")
    source = {"split": pins["split"]}
    path = tmp_path / "model_inputs.json"
    write_references(path, pins)
    build = Mock(return_value=path)
    assert step(tmp_path, "hopfield", source, build) == pins
    assert step(tmp_path, "hopfield", source, build) == pins
    with pytest.raises(ValueError, match="Inputs changed"):
        step(tmp_path, "hopfield", {"split": pins["benchmark_split"]}, build)
    build.assert_called_once_with(tmp_path / "hopfield" / "inputs.json")
    assert read_references(tmp_path / "hopfield" / "inputs.json") == source


def test_interrupted_fit_can_retry_only_with_the_same_inputs(tmp_path: Path) -> None:
    """Retry a failed fit without replacing its recorded gene catalog."""
    pins = archived_pointers("mil")
    source = {"catalog": pins["catalog"]}
    path = tmp_path / "model_inputs.json"
    write_references(path, pins)
    build = Mock(side_effect=[RuntimeError("interrupted"), path])
    with pytest.raises(RuntimeError, match="interrupted"):
        step(tmp_path, "mil", source, build)
    assert not (tmp_path / "mil" / "outputs.json").exists()
    with pytest.raises(ValueError, match="Inputs changed"):
        step(tmp_path, "mil", {}, build)
    assert step(tmp_path, "mil", source, build) == pins
    assert build.call_count == 2


def test_reused_atlas_keeps_the_original_download_run(tmp_path: Path) -> None:
    """The new run owns the QC mask and panels, while the raw file keeps its producer."""
    references = archived_pointers("hopfield")
    original = ArtifactPointer(
        run=references["responses"].run,
        artifact=StageArtifactRef(
            stage_id="download_k562_gwps", artifact_name="raw_atlas"
        ),
    )
    saved = tmp_path / "atlas.json"
    saved.write_text(original.model_dump_json())
    atlas = input("raw_atlas", path="inputs/k562/raw.h5ad", data_role=DataRole.TRAIN)
    completed = references["benchmark_truth"].run
    assert original.run != completed
    with (
        patch.object(
            rebuild_source_foundation, "artifact", return_value=atlas
        ) as resolve,
        patch.object(
            rebuild_source_foundation,
            "artifact_reference",
            return_value=Mock(
                sha256=K562_GWPS_REQUEST.expected_body_sha256,
                bytes=K562_GWPS_REQUEST.expected_body_bytes,
            ),
        ),
        patch(
            "viper.execution.run",
            return_value=Mock(
                status="succeeded", path=tmp_path / "resolved.yaml", reference=completed
            ),
        ),
    ):
        result = rebuild_source_foundation.execute(
            ROOT,
            "reuse_k562_atlas",
            raw_atlas=saved,
            source_catalog=Path("configs/priors/source_catalog.json"),
            uniprot_pins=Path("configs/priors/uniprot_feature_sources.json"),
        )
    resolve.assert_called_once_with(original, root=ROOT)
    outputs = read_references(result)
    assert outputs.pop("download_k562_gwps/raw_atlas") == original
    assert "select_cells/cell_qc" in outputs
    assert "build_gene_annotations/memberships" in outputs
    for key, pointer in outputs.items():
        assert pointer.run == completed
        assert key == f"{pointer.artifact.stage_id}/{pointer.artifact.artifact_name}"


@pytest.mark.parametrize("field", ["sha256", "bytes"])
def test_atlas_reuse_rejects_another_file_before_building(
    tmp_path: Path, field: str
) -> None:
    """Two runs can name their training output raw_atlas while holding different counts."""
    saved = tmp_path / "atlas.json"
    pointer = ArtifactPointer(
        run=archived_pointers("hopfield")["responses"].run,
        artifact=StageArtifactRef(
            stage_id="download_k562_gwps", artifact_name="raw_atlas"
        ),
    )
    saved.write_text(pointer.model_dump_json())
    atlas = input("raw_atlas", path="inputs/k562/raw.h5ad", data_role=DataRole.TRAIN)
    file = Mock(
        sha256=K562_GWPS_REQUEST.expected_body_sha256,
        bytes=K562_GWPS_REQUEST.expected_body_bytes,
    )
    setattr(file, field, "0" * 64 if field == "sha256" else 1)
    with (
        patch.object(rebuild_source_foundation, "artifact", return_value=atlas),
        patch.object(
            rebuild_source_foundation, "artifact_reference", return_value=file
        ),
        patch("viper.execution.run") as run,
        pytest.raises(ValueError, match="Figshare file"),
    ):
        rebuild_source_foundation.execute(
            ROOT,
            "reuse_k562_atlas",
            raw_atlas=saved,
            source_catalog=Path("configs/priors/source_catalog.json"),
            uniprot_pins=Path("configs/priors/uniprot_feature_sources.json"),
        )
    run.assert_not_called()


def test_recovered_interaction_pointer_keeps_its_producer(tmp_path: Path) -> None:
    pointer = archived_pointers("mil")["dependency"]
    path = tmp_path / "sources.json"
    write_references(path, {"ppi112": pointer})
    assert read_references(path) == {"interaction_features": pointer}
    write_references(path, {"ppi112": pointer, "interaction_features": pointer})
    with pytest.raises(ValueError, match="Two inputs"):
        read_references(path)
