"""Exercise real pipeline declarations with fixture execution and saved CPU outputs."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from viper import execution
from viper.artifact_values import Artifact, ArtifactPointer, StageArtifactRef
from viper.authoring import ExperimentDraft, RunPlanDraft
from viper.benchmark import _SavedInput
from viper.references import BenchmarkFile
from viper.roles import DataRole

from rico.commands import (
    model_pipeline,
    model_prediction,
    rebuild_models,
    rebuild_response_sources,
    recover_model_sources,
)
from rico.commands.model_prediction import evaluate
from rico.plans.model_inputs import ModelName, read_references, write_references
from tests.stage_inputs import LocalInput
from tests.test_model_input_sources import archived_pointers
from tests.test_model_repository_source import init_workspace


class FixtureRuns:
    """Build real VIPER plans with saved output references in place of downloads and fits."""

    def __init__(self) -> None:
        self.reference = archived_pointers("mil")["response_data"].run
        self.captured: list[ExperimentDraft] = []
        self.roles: dict[tuple[str, str], DataRole] = {}

    def pointer(self, stage: str, name: str) -> ArtifactPointer:
        return ArtifactPointer(
            run=self.reference,
            artifact=StageArtifactRef(stage_id=stage, artifact_name=name),
        )

    def recover(self, root: Path, group: str) -> Path:
        path = root / "recovered" / f"{group}.json"
        pins = recover_model_sources.source_pins(root, group)
        write_references(
            path, {name: self.pointer("recover_rico_sources", name) for name in pins}
        )
        return path

    def artifact(self, pointer: ArtifactPointer, *, root: Path) -> Artifact:
        """Preserve the producer, output name and role when a consumer renames a file."""
        ref = pointer.artifact
        path = f"inputs/{ref.stage_id}/{ref.artifact_name}"
        saved = _SavedInput(
            run=pointer.run,
            artifact=ref,
            path=path,
            data_role=self.roles.get((ref.stage_id, ref.artifact_name), DataRole.TRAIN),
        )
        return Artifact(saved, "fixture", LocalInput(root / path))

    def execute(self, plan: RunPlanDraft, *, root: Path) -> SimpleNamespace:
        self.captured.append(plan.experiment)
        stages = plan.experiment.variants[plan.variant].stages
        outputs = {}
        for stage_id, stage in stages.items():
            for name, output in stage.spec.outputs.items():
                self.roles[stage_id, name] = output.data_role
                outputs[name] = self.artifact(self.pointer(stage_id, name), root=root)
        path = root / "experiments" / plan.experiment.experiment_id / "resolved.yaml"
        return SimpleNamespace(
            status="succeeded", path=path, reference=self.reference, outputs=outputs
        )


@pytest.mark.parametrize("refit", (False, True))
def test_original_source_commands_connect_and_resume_without_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refit: bool
) -> None:
    """Follow the prepared and refitted control banks through both dataset declarations."""
    repository = Path(__file__).parents[1]
    shutil.copytree(repository / "configs", tmp_path / "configs")
    shutil.copyfile(repository / "uv.lock", tmp_path / "uv.lock")
    runs = FixtureRuns()
    captured = runs.captured
    init_workspace(tmp_path)
    monkeypatch.setattr(recover_model_sources, "execute", runs.recover)
    monkeypatch.setattr("rico.plans.model_inputs.artifact", runs.artifact)
    monkeypatch.setattr(
        "rico.commands.rebuild_control_programs.artifact", runs.artifact
    )
    monkeypatch.setattr(rebuild_response_sources, "artifact", runs.artifact)
    monkeypatch.setattr(execution, "run", runs.execute)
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
        experiment.experiment_id: next(iter(experiment.variants.values())).stages
        for experiment in captured
    }
    assembly = graphs["model_mil_1703_source_rebuild"]["build_mil_dataset"].spec
    correction = assembly.inputs["control_components"]
    interactions = assembly.inputs["interaction_features"]
    assert isinstance(correction, _SavedInput)
    assert isinstance(interactions, _SavedInput)
    assert correction.artifact.artifact_name == "zero"
    assert interactions.artifact.stage_id == "fit_mil_interaction_identity"
    string = graphs["model_mil_interaction_source_rebuild"]
    assert (
        string["build_string_interactions"].spec.inputs["aliases"]
        == string["download_string_aliases"].outputs["source"]
    )
    assert "ppi_union" not in string["fit_mil_interaction_identity"].spec.inputs
    control = graphs["model_control_no_joung_source_rebuild"]["fit_control_family"].spec
    ppi = control.inputs["ppi_spectral"]
    corum = control.inputs["corum"]
    assert isinstance(ppi, _SavedInput) and isinstance(corum, _SavedInput)
    assert ppi.artifact.stage_id == "compress_ppi_spectral"
    assert corum.artifact.stage_id == "compress_corum"
    assert ("model_control_program_source_rebuild" in graphs) == refit
    membership = control.inputs["gene_annotations"]
    assert isinstance(membership, _SavedInput)
    assert membership.artifact.stage_id == "build_gene_annotations"
    for name, stage_id in {
        "depmap": "build_mil_depmap_relation",
        "genept": "fit_mil_genept_identity",
        "process": "build_mil_process_exposures",
        "regulatory": "build_mil_regulatory_evidence",
        "signed_edges": "build_mil_curated_regulation",
        "unsigned_edges": "build_mil_curated_regulation",
        "dictionary": "fit_hopfield_dictionary",
    }.items():
        value = assembly.inputs[name]
        assert isinstance(value, _SavedInput)
        assert value.artifact.stage_id == stage_id
    truth = "build_benchmark_truth"
    assert sum(truth in stages for stages in graphs.values()) == 1
    assert truth not in graphs["model_hopfield_1703_source_rebuild"]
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
    confirm = Mock(
        side_effect=[
            RuntimeError("interrupted confirmation"),
            {
                "status": "verified",
                "artifacts": {"checkpoint": {"benchmark_result": "fixture"}},
            },
        ]
    )
    monkeypatch.setattr(model_pipeline, "inference_index", confirm)
    directory = tmp_path / "experiments/fixture"
    with pytest.raises(RuntimeError, match="interrupted confirmation"):
        model_pipeline._train(tmp_path, directory, "mil", inputs)
    model_pipeline._train(tmp_path, directory, "mil", inputs)
    inputs.write_text('{"second":2,"first":1}')
    model_pipeline._train(tmp_path, directory, "mil", inputs)
    train.assert_called_once()
    assert confirm.call_count == 2
    assert train.call_args.kwargs["confirm"] is False
    inputs.write_text('{"second":3,"first":1}')
    with pytest.raises(ValueError, match="settings changed"):
        model_pipeline._train(tmp_path, directory, "mil", inputs)


@pytest.mark.parametrize("model", ["mil", "hopfield"])
def test_prediction_uses_confirmed_outputs_and_keeps_truth_separate(
    tmp_path: Path, model: ModelName
) -> None:
    """The serialized index should work without a local training directory."""
    sources = archived_pointers("mil")
    run = sources["manifest"].run
    benchmark = BenchmarkFile.at(sha256="d" * 64, bytes=71, stored_at=run.stored_at)
    stage = "train_shared_program" if model == "mil" else "train_hopfield"
    pin = ArtifactPointer(
        run=run,
        artifact=StageArtifactRef(stage_id=stage, artifact_name="model"),
        benchmark_result=benchmark,
    )
    inputs = tmp_path / "inputs.json"
    write_references(inputs, sources)
    confirmation = SimpleNamespace(
        status="verified", record=SimpleNamespace(run=run), reference=benchmark
    )
    with (
        patch("viper.execution.benchmark", return_value=confirmation),
        patch.object(model_pipeline, "artifact", return_value=Mock(pointer=pin)),
    ):
        data = model_pipeline.inference_index(
            tmp_path, model, Path("candidate"), inputs
        )
    assert str(tmp_path) not in json.dumps(data)
    index = tmp_path / "inference.json"
    index.write_text(json.dumps(data))
    output = tmp_path / "predictions.npz"
    with (
        patch.object(model_prediction, "artifact") as resolve,
        patch.object(
            model_prediction, "artifact_reference", return_value=Mock(sha256="e" * 64)
        ),
        patch.object(
            model_prediction,
            model + "_prediction",
            return_value={
                "prediction": np.ones((1, 2)),
                "perts": np.asarray(["A"]),
                "genes": np.asarray(["x", "y"]),
            },
        ) as forward,
    ):
        resolve.side_effect = ValueError("Checkpoint changed")
        with pytest.raises(ValueError, match="Checkpoint changed"):
            model_prediction.predict(index, output, root=tmp_path)
        forward.assert_not_called()
        resolve.reset_mock()
        resolve.side_effect = None
        model_prediction.predict(index, output, root=tmp_path)
        assert resolve.call_args_list[0].args == (pin,)
        if model == "hopfield":
            assert [c.args for c in resolve.call_args_list[1:]] == [
                (run, "fit_data"),
                (run, "queries"),
                (run, "keys"),
            ]
        else:
            assert [c.args for c in resolve.call_args_list[1:]] == [
                (sources["response_data"],),
                (sources["manifest"],),
            ]
        with np.load(output, allow_pickle=False) as saved:
            assert "target" not in saved.files
            assert str(saved["checkpoint_sha256"]) == "e" * 64
        with pytest.raises(FileExistsError):
            model_prediction.predict(index, output)
        forward.assert_called_once()


def test_resume_preserves_summary_when_training_fails(tmp_path: Path) -> None:
    directory = tmp_path / "experiments/resumed"
    directory.mkdir(parents=True)
    summary = directory / "pipeline.json"
    previous = {"model_inputs": {"mil": "old_mil"}, "mil": [{"inference": "completed"}]}
    summary.write_text(json.dumps(previous))
    with (
        patch.object(
            model_pipeline,
            "build_inputs",
            return_value={"hopfield": Path("new_hopfield")},
        ),
        patch.object(model_pipeline, "training_settings"),
        patch.object(
            model_pipeline, "_train", side_effect=ValueError("settings changed")
        ),
    ):
        with pytest.raises(ValueError, match="settings changed"):
            model_pipeline.run(tmp_path, "resumed", "hopfield", train=True, resume=True)
        assert json.loads(summary.read_bytes()) == previous
        model_pipeline.run(tmp_path, "resumed", "hopfield", resume=True)
    assert json.loads(summary.read_bytes())["mil"] == previous["mil"]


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


@pytest.mark.parametrize(
    "changes",
    [
        {"program_rank": 8},
        {"teacher_initial_epochs": 5},
        {"plateau_patience": 0},
        {"predictor_passes": 2, "minimum_passes": 3},
        {"predictor_pasess": 32},
    ],
)
def test_unsupported_mil_settings_fail_before_build(changes: dict[str, int]) -> None:
    """Reject settings that the teacher, decoder or stopping rule cannot use."""
    with pytest.raises(ValueError):
        model_pipeline.MILTrainConfig.model_validate(changes)


def test_study_expands_defaults_and_preserves_reference_curve() -> None:
    """Overriding a budget retains the recorded TUNE trajectory and seed order."""
    root = Path(__file__).parents[1]
    study = model_pipeline.TrainingStudy(mil_seeds=(7, 13), mil={"predictor_passes": 8})
    _, recipes = model_pipeline.training_settings(root, "mil", study)
    assert [item.seed for item in recipes] == [7, 13]
    assert all(
        isinstance(item, model_pipeline.MILTrainConfig)
        and item.predictor_passes == 8
        and len(item.reference_curve) == 9
        for item in recipes
    )
    _, hopfield = model_pipeline.training_settings(root, "hopfield", study)
    assert [item.seed for item in hopfield] == [123457, 123458, 123459]
    assert hopfield[0].model_dump(mode="json")["objective"] == "calibrated"


def test_study_distinguishes_subtraction_from_correction() -> None:
    """A spelling error must never select matched controls instead of global."""
    study = model_pipeline.TrainingStudy.model_validate_json(
        '{"reconstruction":{"subtraction":"global"}}', extra="forbid"
    )
    assert study.reconstruction.subtraction == "global"
    assert study.reconstruction.correction == "zero"
    with pytest.raises(ValueError):
        model_pipeline.TrainingStudy.model_validate_json(
            '{"reconstruction":{"substraction":"global"}}'
        )


def test_study_checks_hopfield_key_width_before_reconstruction() -> None:
    """The encoder layout requires one or two Family blocks for each key."""
    study = model_pipeline.TrainingStudy(hopfield={"keys": {"dimensions": 48}})
    with pytest.raises(ValueError, match="Hopfield key blocks"):
        model_pipeline.training_settings(Path(__file__).parents[1], "hopfield", study)


def test_partial_reconstruction_settings_preserve_study_defaults() -> None:
    """Each change should affect only the named parameter of the study."""
    study = model_pipeline.TrainingStudy.model_validate_json(
        '{"reconstruction":{"predictor":{"clusters":32},'
        '"projection":{"tolerance":0.0001},"dictionary":{"projection_ridge":0.01}}}',
        extra="forbid",
    )
    cfg = study.reconstruction
    assert cfg.predictor.clusters == 32
    assert cfg.predictor.device == "cuda"
    assert cfg.projection.tolerance == 0.0001
    assert cfg.projection.max_iterations == 1500
    assert cfg.dictionary.projection_ridge == 0.01
    assert cfg.dictionary.refit_scope == "fit_only"


@pytest.mark.parametrize("model", ["mil", "hopfield"])
def test_requested_model_owns_its_assembly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: ModelName
) -> None:
    """A single-model build never invokes the other model to get HOLD truth."""
    repository = Path(__file__).parents[1]
    shutil.copytree(repository / "configs", tmp_path / "configs")
    shutil.copyfile(repository / "uv.lock", tmp_path / "uv.lock")
    init_workspace(tmp_path)
    runs = FixtureRuns()
    monkeypatch.setattr(recover_model_sources, "execute", runs.recover)
    monkeypatch.setattr("rico.plans.model_inputs.artifact", runs.artifact)
    monkeypatch.setattr(rebuild_response_sources, "artifact", runs.artifact)
    monkeypatch.setattr(execution, "run", runs.execute)
    summary = model_pipeline.run(tmp_path, "only", model)
    outputs = json.loads(summary.read_bytes())["model_inputs"]
    assert set(outputs) == {model}
    stages = [
        stage
        for study in runs.captured
        for variant in study.variants.values()
        for stage in variant.stages
    ]
    assert stages.count("build_benchmark_truth") == 1
    assert ("build_mil_dataset" in stages) == (model == "mil")
    assert ("build_hopfield_dataset" in stages) == (model == "hopfield")
    assert ("fit_mil_interaction_identity" in stages) == (model == "mil")
    assert (
        read_references(Path(outputs[model]))["benchmark_truth"].artifact.stage_id
        == "build_benchmark_truth"
    )


def test_paper_study_reproduces_locked_tune_choices() -> None:
    """Both models used whitened RICO controls at epsilon one across three replicates."""
    root = Path(__file__).parents[1]
    study = model_pipeline.TrainingStudy.model_validate_json(
        (root / "configs/studies/paper.json").read_bytes(), extra="forbid"
    )
    assert study.reconstruction.transport.epsilon == 1
    assert study.reconstruction.transport.whiten
    assert study.reconstruction.predictor.clusters == 64
    _, mil = model_pipeline.training_settings(root, "mil", study)
    _, hop = model_pipeline.training_settings(root, "hopfield", study)
    assert [c.seed for c in mil] == [123464, 123465, 123466]
    assert [c.seed for c in hop] == [123457, 123458, 123459]
    assert all(
        isinstance(c, model_pipeline.HopfieldTrainConfig)
        and c.objective == "fixed"
        and c.fixed_mse_weight == 443.4873806627321
        for c in hop
    )
