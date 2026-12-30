"""Exercise real pipeline declarations with fixture execution and saved CPU outputs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from viper import execution
from viper.artifact_values import ArtifactPointer, StageArtifactRef
from viper.authoring import (
    ComputationDraft,
    StageDraft,
    download,
)
from viper.execution.errors import RunAdmissionError
from viper.http import HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import output
from viper.references import BenchmarkFile, PlanFile
from viper.roles import DataRole
from viper.storage import ArtifactStore

from rico.commands import (
    model_pipeline,
    model_prediction,
    rebuild_models,
    recover_model_sources,
    registered_mil,
)
from rico.commands.model_prediction import evaluate
from rico.hashing import sha256_file
from rico.plans.model_inputs import ModelName, read_references, write_references
from tests.test_model_input_sources import archived_pointers
from tests.test_model_repository_source import init_workspace


def archive_fixtures(root: Path, groups: tuple[str, ...]) -> dict[str, StageDraft]:
    """Replace only remote receipt lookups. VIPER still declares each download."""
    archives = {}
    for group in groups:
        pins = recover_model_sources.source_pins(root, group)
        archives[group] = download(
            stage_id="recover_" + group.replace("-", "_"),
            inputs={
                name: HttpRequestSpec.model_validate(
                    dict(
                        url=f"https://example.com/{name}",
                        version="fixture",
                        expected_body_bytes=1,
                        expected_body_sha256="a" * 64,
                    )
                )
                for name in pins
            },
            outputs={
                name: output(relative_path=name, data_role=DataRole.TRAIN)
                for name in pins
            },
            policy=HttpRetrievalPolicy(
                allowed_schemes=frozenset({"https"}),
                allowed_ports=frozenset({443}),
                allowed_hosts=frozenset({"example.com"}),
                max_redirects=0,
                max_body_bytes=1,
                timeout_seconds=60,
            ),
        )
    return archives


@pytest.mark.parametrize("refit", [False, True])
@pytest.mark.parametrize("model", ["both", "mil", "hopfield"])
def test_native_graph(tmp_path: Path, model: str, refit: bool) -> None:
    """Inspect the actual graph. Both assemblies share FIT stages and independent HOLD truth."""
    repository = Path(__file__).parents[1]
    shutil.copytree(repository / "configs", tmp_path / "configs")
    shutil.copyfile(repository / "uv.lock", tmp_path / "uv.lock")
    init_workspace(tmp_path)
    completed = archived_pointers("mil")["response_data"].run
    study = model_pipeline.TrainingStudy.model_validate_json(
        (tmp_path / "configs/studies/paper.json").read_bytes(), extra="forbid"
    )
    with (
        patch.object(
            recover_model_sources, "archived_downloads", side_effect=archive_fixtures
        ),
        patch.object(
            rebuild_models,
            "freeze_run_plan",
            return_value=SimpleNamespace(
                reference=PlanFile.at(
                    sha256="a" * 64, bytes=1, stored_at=completed.stored_at
                )
            ),
        ) as freeze,
        patch.object(rebuild_models, "execute_plan", return_value=completed) as execute,
    ):
        summary = model_pipeline.run(
            tmp_path, "fixture", model, refit_control_programs=refit, study=study
        )
        graphs = freeze.call_args.args[0].experiment.variants["canonical"].stages
        assert ("build_control_program_bank" in graphs) == refit
        assert ("recover_control_programs" in graphs) != refit
        assert ("build_mil_dataset" in graphs) == (model != "hopfield")
        assert ("build_hopfield_dataset" in graphs) == (model != "mil")
        assert ("fit_control_distribution" in graphs) == (model != "hopfield")
        assert ("fit_mil_interaction_identity" in graphs) == (model != "hopfield")
        if model != "mil":
            hopfield = graphs["build_hopfield_dataset"].spec
            assert isinstance(hopfield, ComputationDraft)
            assert "control_components" not in hopfield.inputs
        assert "build_benchmark_truth" in graphs
        for stage in graphs.values():
            if isinstance(stage.spec, ComputationDraft):
                assert all(
                    getattr(getattr(v, "producer", None), "stage_id", None)
                    != "build_benchmark_truth"
                    for v in stage.spec.inputs.values()
                )
        if model != "hopfield":
            mil = graphs["build_mil_dataset"].spec
            assert isinstance(mil, ComputationDraft)
            for name, producer in {
                "control_components": "fit_control_shift_baselines",
                "interaction_features": "fit_mil_interaction_identity",
                "depmap": "build_mil_depmap_relation",
                "genept": "fit_mil_genept_identity",
                "process": "build_mil_process_exposures",
                "regulatory": "build_mil_regulatory_evidence",
                "signed_edges": "build_mil_curated_regulation",
                "unsigned_edges": "build_mil_curated_regulation",
                "dictionary": "fit_hopfield_dictionary",
                "family": "fit_main_family",
            }.items():
                assert (
                    mil.inputs[name]
                    == graphs[producer].outputs[
                        "zero"
                        if name == "control_components"
                        else getattr(mil.inputs[name], "output_name")
                    ]
                )
            assert (
                graphs["build_string_interactions"].spec.inputs["aliases"]
                == graphs["download_string_aliases"].outputs["source"]
            )
        outputs = json.loads(summary.read_bytes())["model_inputs"]
        assert set(outputs) == ({"mil", "hopfield"} if model == "both" else {model})
        for name, path in outputs.items():
            pins = read_references(Path(path))
            assert pins["benchmark_truth"].artifact.stage_id == "build_benchmark_truth"
            assert pins["catalog"].artifact.stage_id == f"build_{name}_dataset"
            assert "benchmark_split" in pins
            if name == "hopfield":
                assert pins["split"] != pins["benchmark_split"]
        assert not list((summary.parent / "records").rglob("outputs.json"))
        model_pipeline.run(
            tmp_path,
            "fixture",
            model,
            resume=True,
            refit_control_programs=refit,
            study=study,
        )
        freeze.assert_called_once()
        assert execute.call_args.kwargs["resume"]
        with pytest.raises(ValueError, match="settings changed"):
            model_pipeline.run(
                tmp_path,
                "fixture",
                model,
                resume=True,
                refit_control_programs=not refit,
                study=study,
            )


def test_native_reconstruction_resume(tmp_path: Path) -> None:
    """Reuse a successful run, retry failed attempts and never admit edited plan bytes."""
    completed = archived_pointers("mil")["response_data"].run
    path = tmp_path / completed.stored_at.path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"frozen")
    ref = PlanFile.at(sha256=sha256_file(path), bytes=6, stored_at=completed.stored_at)
    with (
        patch.object(
            execution, "run", return_value=SimpleNamespace(reference=completed)
        ) as run,
        patch.object(
            execution, "retry", return_value=SimpleNamespace(reference=completed)
        ) as retry,
        patch.object(rebuild_models.runs, "resolve", return_value=completed) as resolve,
    ):
        assert rebuild_models.execute_plan(tmp_path, ref, resume=False) == completed
        assert rebuild_models.execute_plan(tmp_path, ref, resume=True) == completed
        retry.side_effect = RunAdmissionError(
            "done", reason="successful_history", run_id="01M49ZW4M1H2RX8QM447KP45C7"
        )
        assert rebuild_models.execute_plan(tmp_path, ref, resume=True) == completed
        resolve.assert_called_once_with(path.with_name("resolved.yaml"), root=tmp_path)
        path.write_bytes(b"replaced")
        with pytest.raises(ValueError, match="plan changed"):
            rebuild_models.execute_plan(tmp_path, ref, resume=True)
        run.assert_called_once()
        assert retry.call_count == 2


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


def bind_staging(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bucket = "vp-stage-" + "b" * 32
    monkeypatch.setenv("VIPER_STAGING_BUCKET", bucket)
    (root / "viper.toml").write_text(
        '[workspace]\nschema_version = 2\n[storage]\ndestination = "viper://rico/rebuild"\n'
        f'[viper_cloud]\nprovider = "gcs"\nbucket = "{bucket}"\n'
    )


def assert_prediction_only(root: Path, output: Path) -> None:
    (inventory,) = ArtifactStore(root).registry.inventories()
    (member,) = inventory.source_files
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    assert member.path == f"predictions/{digest}.npz"
    assert member.sha256 == digest
    with np.load(output, allow_pickle=False) as saved:
        assert set(saved.files) == {
            "prediction",
            "perts",
            "genes",
            "split",
            "checkpoint_sha256",
        }


def test_registered_prediction_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = {
        "prediction": np.ones((1, 2)),
        "perts": np.asarray(["A"]),
        "genes": np.asarray(["x", "y"]),
        "split": np.asarray("hold"),
        "checkpoint_sha256": np.asarray("a" * 64),
        "target": np.zeros((1, 2)),
        "historical": np.zeros((1, 2)),
    }
    with patch.object(registered_mil, "arrays", return_value=values):
        monkeypatch.delenv("VIPER_STAGING_BUCKET", raising=False)
        old = tmp_path / "historical.npz"
        registered_mil.predict_registered(tmp_path, old, "hold")
        assert not (tmp_path / ".viper").exists()
        np.savez(tmp_path / "labels.npz", target=values["target"])
        bind_staging(tmp_path, monkeypatch)
        with pytest.raises(FileExistsError):
            registered_mil.predict_registered(tmp_path, old, "hold")
        output = tmp_path / "private name credentials.npz"
        with monkeypatch.context() as wrong:
            wrong.setenv("VIPER_STAGING_BUCKET", "vp-stage-" + "c" * 32)
            with pytest.raises(ValueError, match="VIPER_STAGING_BUCKET"):
                registered_mil.predict_registered(tmp_path, output, "hold")
        assert not output.exists()
        assert not (tmp_path / ".viper").exists()
        registered_mil.predict_registered(tmp_path, output, "hold")
        assert_prediction_only(tmp_path, output)


@pytest.mark.parametrize("model", ["mil", "hopfield"])
def test_prediction_uses_confirmed_outputs_and_keeps_truth_separate(
    tmp_path: Path, model: ModelName, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The serialized index should work without a local training directory."""
    bind_staging(tmp_path, monkeypatch)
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
        assert_prediction_only(tmp_path, output)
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
    shutil.copytree(
        Path(__file__).parents[1] / "configs/studies", tmp_path / "configs/studies"
    )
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
        ) as build,
        patch.object(model_pipeline, "training_settings"),
        patch.object(
            model_pipeline, "_train", side_effect=ValueError("settings changed")
        ),
    ):
        with pytest.raises(ValueError, match="settings changed"):
            model_pipeline.run(tmp_path, "resumed", "hopfield", train=True, resume=True)
        assert json.loads(summary.read_bytes()) == previous
        model_pipeline.run(tmp_path, "resumed", "hopfield", resume=True)
        assert build.call_args.kwargs["settings"].transport.epsilon == 1.0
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


@pytest.mark.parametrize("name", model_pipeline.PAPER_ABLATIONS)
def test_paper_comparisons_keep_the_reference_seeds(name: str) -> None:
    root = Path(__file__).parents[1]
    model = "mil" if name == "all_cells" else "hopfield"
    study = model_pipeline.paper_ablation(root, name, model)
    reference = model_pipeline.TrainingStudy.model_validate_json(
        (root / "configs/studies/paper.json").read_bytes()
    )
    assert (study.mil_seeds, study.hopfield_seeds) == (
        reference.mil_seeds,
        reference.hopfield_seeds,
    )
    assert study != reference
    assert study.reconstruction.predictor == reference.reconstruction.predictor
    for selected in model_pipeline.selected_models(model):
        _, recipes = model_pipeline.training_settings(root, selected, study)
        assert len(recipes) == 3
    if name == "unwhitened":
        assert not study.reconstruction.transport.whiten
    if name == "global":
        assert study.reconstruction.subtraction == "global"
