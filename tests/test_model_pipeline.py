"""Exercise real pipeline declarations with fixture execution and saved CPU outputs."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from viper import execution
from viper.authoring import RunPlanDraft

from rico.commands import model_pipeline, model_prediction, rebuild_models
from rico.commands.model_prediction import evaluate
from rico.plans.model_inputs import read_references


@pytest.mark.parametrize("refit", (False, True))
def test_original_source_commands_connect_and_resume_without_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refit: bool
) -> None:
    """Construct every native graph, check final bindings, and reuse completed commands."""
    from viper.benchmark import RunArtifactDraft
    from viper.references import GcsFileRef, GitFileRef, GitSource, ResolvedRunRef
    from viper.runtime import CPUComputeSpec, LocalEnvSpec, observe_python_env

    from rico.commands import (
        rebuild_control,
        rebuild_control_programs,
        rebuild_hopfield_dictionary,
        rebuild_interactions,
        rebuild_mil_depmap,
        rebuild_mil_genept,
        rebuild_mil_interaction,
        rebuild_mil_process,
        rebuild_mil_regulation,
        rebuild_mil_regulatory_evidence,
        rebuild_response_sources,
        rebuild_source_foundation,
    )

    repository = Path(__file__).parents[1]
    shutil.copytree(repository / "configs", tmp_path / "configs")
    source = GitSource(
        repository="https://github.com/pvd232/rico-rebuild", commit="a" * 40
    )
    env = LocalEnvSpec(
        compute=CPUComputeSpec(),
        lockfile=GitFileRef(
            repository=source.repository, commit=source.commit, path="pyproject.toml"
        ),
        python_env=observe_python_env(),
    )
    # Only the commands that construct a runtime need an environment fixture.
    commands = (
        rebuild_source_foundation,
        rebuild_response_sources,
        rebuild_control,
        rebuild_control_programs,
        rebuild_hopfield_dictionary,
        rebuild_interactions,
        rebuild_mil_depmap,
        rebuild_mil_genept,
        rebuild_mil_interaction,
        rebuild_mil_process,
        rebuild_mil_regulation,
        rebuild_mil_regulatory_evidence,
    )
    for command in commands:
        monkeypatch.setattr(
            command, "build_environment", Mock(return_value=(source, env))
        )
    captured = []

    def execute(plan: RunPlanDraft, *, repository_root: Path) -> SimpleNamespace:
        """Retain graph declarations while substituting only external execution."""
        captured.append(plan.experiment)
        relative = f"experiments/{plan.experiment.experiment_id}/runs/canonical/fixture/resolved.yaml"
        path = repository_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
        reference = ResolvedRunRef(
            sha256="a" * 64,
            bytes=2,
            stored_at=GcsFileRef(
                bucket="fixture",
                prefix="viper",
                owner="owner",
                workspace="rico",
                revision="b" * 64,
                path=relative,
            ),
        )
        return SimpleNamespace(status="succeeded", path=path, reference=reference)

    monkeypatch.setattr(execution, "run", execute)
    result = model_pipeline.run(tmp_path, "fixture_run", refit_control_programs=refit)
    indexed = json.loads(result.read_bytes())
    mil = read_references(Path(indexed["model_inputs"]["mil"]))
    hopfield = read_references(Path(indexed["model_inputs"]["hopfield"]))
    assert set(mil) == {
        "response_data",
        "dependency",
        "cell_pool",
        "manifest",
        "tune_truth",
        "catalog",
        "benchmark_split",
        "benchmark_truth",
    }
    assert mil["benchmark_truth"] == hopfield["benchmark_truth"]
    graphs = {
        experiment.experiment_id: experiment.variants["canonical"].stages
        for experiment in captured
    }
    assembly = graphs["model_mil_1703_source_rebuild"]["build_mil_dataset"].spec
    correction = assembly.inputs["control_components"]
    interactions = assembly.inputs["ppi112"]
    assert isinstance(correction, RunArtifactDraft)
    assert isinstance(interactions, RunArtifactDraft)
    assert correction.artifact.artifact_name == "zero"
    assert interactions.artifact.stage_id == "fit_mil_interaction_identity"
    string = graphs["model_mil_interaction_source_rebuild"]
    assert (
        string["build_string_interactions"].spec.inputs["aliases"]
        == string["download_string_aliases"].outputs["source"]
    )
    assert "ppi_union" not in string["fit_mil_interaction_identity"].spec.inputs
    control = graphs["model_control_no_joung_source_rebuild"][
        "fit_control_family64"
    ].spec
    ppi = control.inputs["ppi_spectral"]
    corum = control.inputs["corum"]
    assert isinstance(ppi, RunArtifactDraft) and isinstance(corum, RunArtifactDraft)
    assert ppi.artifact.stage_id == "compress_ppi_spectral"
    assert corum.artifact.stage_id == "compress_corum"
    assert ("model_control_program_source_rebuild" in graphs) == refit
    before = len(captured)
    model_pipeline.run(
        tmp_path, "fixture_run", resume=True, refit_control_programs=refit
    )
    assert len(captured) == before
    assert "mil" not in indexed and "hopfield" not in indexed
    if refit:
        rebuild_response_sources.execute(
            tmp_path,
            source_inputs=Path(
                "experiments/fixture_run/records/reconstruction/foundation/outputs.json"
            ),
            partitions=Path("configs/inputs/model_partition.json"),
            experiment_id="omitted_bank_fixture",
        )
        assert captured[-2].experiment_id == "model_control_program_source_rebuild"
        assert captured[-1].experiment_id == "omitted_bank_fixture"
    settings = tmp_path / "configs/inputs/model_partition.json"
    changed = json.loads(settings.read_bytes())
    changed["fit"] = list(reversed(changed["fit"]))
    settings.write_text(json.dumps(changed))
    before = len(captured)
    with pytest.raises(ValueError, match="settings changed"):
        model_pipeline.run(
            tmp_path, "fixture_run", resume=True, refit_control_programs=refit
        )
    assert len(captured) == before


def test_pipeline_rejects_unsafe_run_ids_before_source_execution(
    tmp_path: Path,
) -> None:
    """A run name cannot escape the experiment directory."""
    with pytest.raises(ValueError, match="Run ID"):
        model_pipeline.run(tmp_path, "../../escape")


def test_evaluation_observes_axis_mismatch_and_nonfinite_arrays(tmp_path: Path) -> None:
    """CPU evaluation scores saved values and rejects reordered biological identities."""
    prediction = tmp_path / "prediction.npz"
    truth = tmp_path / "truth.npz"
    values = np.array([[1.0, 3.0, 2.0], [4.0, 1.0, 5.0]])
    np.savez(prediction, prediction=values, perts=["A", "B"], genes=["x", "y", "z"])
    np.savez(truth, historical=values, perts=["A", "B"], genes=["x", "y", "z"])
    assert evaluate(prediction, truth) == pytest.approx(1.0)
    np.savez(truth, historical=values, perts=["B", "A"], genes=["x", "y", "z"])
    with pytest.raises(AssertionError):
        evaluate(prediction, truth)
    np.savez(prediction, prediction=[[float("nan"), 1]], target=[[1, 2]])
    with pytest.raises(ValueError, match="finite"):
        evaluate(prediction)


def test_resume_preserves_completed_steps_after_downstream_failure(
    tmp_path: Path,
) -> None:
    """An interrupted consumer cannot cause its successful producer to run again."""
    result = tmp_path / "native.json"
    result.write_text("{}")
    producer = Mock(return_value=result)
    failure = Mock(side_effect=RuntimeError("consumer interrupted"))
    rebuild_models.step(tmp_path, "producer", {}, producer)
    with pytest.raises(RuntimeError, match="interrupted"):
        rebuild_models.step(tmp_path, "consumer", {}, failure)
    rebuild_models.step(tmp_path, "producer", {}, producer)
    rebuild_models.step(tmp_path, "consumer", {}, producer)
    assert producer.call_count == 2
    assert (tmp_path / "producer/outputs.json").exists()
    assert (tmp_path / "consumer/outputs.json").exists()


def test_training_resume_reuses_completed_seeds_and_ignores_mapping_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A report/index repair must not retrain a completed model."""
    (tmp_path / "models").mkdir()
    (tmp_path / "models/direct_mil.json").write_text(
        '{"configuration":"settings.json"}'
    )
    (tmp_path / "settings.json").write_text('{"mil_config":{}}')
    inputs = tmp_path / "inputs.json"
    inputs.write_text('{"first":1,"second":2}')
    train = Mock(return_value={"candidate": "fixture/resolved.yaml"})
    monkeypatch.setattr(model_pipeline.publish_mil_benchmark, "execute", train)
    monkeypatch.setattr(model_pipeline, "inference_index", Mock(return_value={}))
    directory = tmp_path / "experiments/fixture"
    model_pipeline._train(tmp_path, directory, "mil", inputs)
    inputs.write_text('{"second":2,"first":1}')
    model_pipeline._train(tmp_path, directory, "mil", inputs)
    train.assert_called_once()
    assert train.call_args.kwargs["confirm"] is False
    inputs.write_text('{"second":3,"first":1}')
    with pytest.raises(ValueError, match="settings changed"):
        model_pipeline._train(tmp_path, directory, "mil", inputs)


def test_prediction_checks_checkpoint_before_forward_and_keeps_truth_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hash mismatch or existing output fails before a model is called."""
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"fixture")
    settings = {
        "model": "mil",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": "wrong",
        "files": {},
    }
    index = tmp_path / "inference.json"
    index.write_text(json.dumps(settings))
    output = tmp_path / "predictions.npz"
    forward = Mock(
        return_value={
            "prediction": np.ones((1, 2)),
            "perts": np.asarray(["A"]),
            "genes": np.asarray(["x", "y"]),
        }
    )
    monkeypatch.setattr(model_prediction, "mil_prediction", forward)
    with pytest.raises(ValueError, match="Checkpoint changed"):
        model_prediction.predict(index, output)
    forward.assert_not_called()
    settings["checkpoint_sha256"] = model_prediction.file_sha256(checkpoint)
    index.write_text(json.dumps(settings))
    model_prediction.predict(index, output)
    with np.load(output, allow_pickle=False) as saved:
        assert "target" not in saved.files
        assert str(saved["checkpoint_sha256"]) == settings["checkpoint_sha256"]
    with pytest.raises(FileExistsError):
        model_prediction.predict(index, output)
    forward.assert_called_once()


def gpu_inputs(*args: object) -> None:
    """Check cuBLAS configuration before loading the MIL tensors on CUDA."""
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    raise RuntimeError("GPU input boundary reached")


def test_mil_prediction_sets_native_workspace_before_cuda_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPU input loading must observe the native workspace before CUDA initializes."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    monkeypatch.setattr(model_prediction, "read_manifest", Mock(return_value={}))

    monkeypatch.setattr(model_prediction, "load_response_data", gpu_inputs)
    with pytest.raises(RuntimeError, match="GPU input boundary"):
        model_prediction.mil_prediction(
            Path("model.pt"),
            {"manifest": Path("manifest.json"), "response_data": Path("data.pt")},
            "hold",
        )
