"""Exercise the P7 declaration and VIPER handoff without private data or a worker."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from viper.authoring import ExternalInputDraft, expand, input
from viper.references import GitFileRef, GitSource
from viper.roles import DataRole
from viper.runtime import LocalEnvSpec, PythonEnvSpec

from rico.commands import compute, experiment, p7_process
from rico.experiments.p7_process_ablation import design

INTENTS = Path(__file__).resolve().parents[1] / "experiments" / design.STUDY / "intent"


def bindings() -> dict[str, ExternalInputDraft]:
    """Supply roles without creating the referenced files."""
    return {
        name: input(name, path=f"inputs/fixture/{name}", data_role=role)
        for name, role in design.INPUT_ROLES.items()
    }


def test_inspection_matches_reviewed_arms_without_a_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    with (
        patch.object(p7_process, "resolve_inputs", side_effect=AssertionError),
        patch.object(compute, "expand", side_effect=AssertionError),
        patch.object(compute.execution, "run", side_effect=AssertionError),
    ):
        experiment.main([design.STUDY, "inspect"])
        study = json.loads(capsys.readouterr().out)
        assert study == experiment.inspect_design(design.STUDY)
    assert not list(tmp_path.iterdir())
    assert study["experiment_id"] == "p7_process_ablation"
    assert study["replicates"] == {"seed_123465": 123465}
    assert study["factors"] == {"process": ["grouped", "identity", "causal"]}
    assert list(study["variants"]) == study["factors"]["process"]
    for name, arm in study["variants"].items():
        assert arm["levels"] == {"process": name}
        intent = json.loads((INTENTS / f"{name}.json").read_text())
        training = arm["stages"]["train_shared_program"]
        assert training["config"] == intent["config"]
        assert training["objective"] == {
            "direction": "max",
            "metric": "tune_pearson_delta",
        }
        assert arm["estimator"] == ["train_shared_program", "model"]
        replay = arm["stages"]["replay_selected_p7"]
        for key in ("model", "selection_predictions"):
            assert replay["sources"][key] == {
                "stage": "train_shared_program",
                "output": key,
            }
        assert replay["outputs"] == {
            "hold_predictions": "test",
            "tune_diagnostics": "tune",
        }
        for stage in arm["stages"].values():
            assert all(
                ref.get("role") in (None, "train", "tune")
                for ref in stage["sources"].values()
            )


def test_expansion_keeps_the_entire_design_when_selecting_one_arm() -> None:
    study = design.declare(bindings())
    source = GitSource.model_validate(
        {"repository": "https://github.com/pvd232/rico-rebuild", "commit": "a" * 40}
    )
    env = LocalEnvSpec(
        lockfile=GitFileRef(
            repository=source.repository, commit=source.commit, path="uv.lock"
        ),
        python_env=PythonEnvSpec(
            python_version="3.13.0", distributions=(("torch", "2.14.0"),)
        ),
    )
    plans = expand(study, source=source, env=env)
    assert [(p.variant, p.replicate) for p in plans] == [
        (name, "seed_123465") for name in design.ARMS
    ]
    (plan,) = expand(
        study, source=source, env=env, variants=("causal",), replicates=("seed_123465",)
    )
    assert plan.variant == "causal"
    assert plan.experiment == study


def test_declaration_rejects_hold_and_substituted_roles() -> None:
    truth = input("truth", path="inputs/truth", data_role=DataRole.BENCHMARK)
    with pytest.raises(ValueError, match="without HOLD"):
        design.declare({**bindings(), "truth": truth})
    with pytest.raises(ValueError, match="role for tune_truth"):
        design.declare({**bindings(), "tune_truth": truth})


def test_preflight_checks_unselected_arms_before_execution(tmp_path: Path) -> None:
    folder = tmp_path / "experiments" / design.STUDY / "intent"
    folder.mkdir(parents=True)
    for name in design.ARMS:
        (folder / f"{name}.json").write_bytes((INTENTS / f"{name}.json").read_bytes())
    (folder / "causal.json").write_text("{}")
    with pytest.raises(ValueError, match="causal"):
        experiment.main(
            [
                design.STUDY,
                "run",
                "--root",
                str(tmp_path),
                "--model-inputs",
                "absent.json",
                "--variant",
                "grouped",
            ]
        )


@pytest.mark.parametrize(
    "failure", [None, "execution", "receipt", "run_id", "benchmark"]
)
def test_runner_only_releases_verified_results(
    tmp_path: Path, failure: str | None
) -> None:
    study = design.declare(bindings())
    plan = SimpleNamespace(run_id="planned")
    result = SimpleNamespace(
        status="failed" if failure == "execution" else "succeeded",
        path=tmp_path / "resolved.yaml",
        reference=object(),
        run_id=plan.run_id,
    )
    receipt = SimpleNamespace(
        status="ok",
        run_status="failed" if failure == "receipt" else "succeeded",
        run_id="other" if failure == "run_id" else plan.run_id,
    )
    confirmation = SimpleNamespace(
        status="failed" if failure == "benchmark" else "verified",
        path=tmp_path / "benchmark.yaml",
    )
    with (
        patch.object(compute, "workflow", return_value=nullcontext()),
        patch.object(compute, "expand", return_value=(plan,)) as expand_study,
        patch.object(compute.execution, "run", return_value=result),
        patch.object(compute.api, "verify_run", return_value=receipt) as verify,
        patch.object(
            compute.execution, "benchmark", return_value=confirmation
        ) as score,
    ):
        benchmark = Mock(spec=compute.BenchmarkDraft)
        results = compute.run_experiment(
            tmp_path,
            study,
            compute=compute.GPU,
            variants=("identity",),
            benchmark=benchmark,
        )
        if failure:
            with pytest.raises(RuntimeError):
                next(results)
        else:
            assert list(results) == [result]
        expand_study.assert_called_once_with(
            study,
            compute=compute.GPU,
            variants=("identity",),
            replicates=None,
            benchmark=benchmark,
        )
        if failure == "execution":
            verify.assert_not_called()
        else:
            verify.assert_called_once_with(run=result.reference, root=tmp_path)
        if failure in (None, "benchmark"):
            score.assert_called_once_with(result.path, root=tmp_path)
        else:
            score.assert_not_called()


def test_cli_exports_the_selected_estimator_only_after_verification(
    tmp_path: Path,
) -> None:
    """A verification failure leaves the scorer without a new selection file."""
    inputs = {name: Mock(data_role=role) for name, role in design.INPUT_ROLES.items()}
    result = Mock(run_id="planned", status="succeeded", path=tmp_path / "resolved.yaml")
    result.outputs = {
        name: Mock()
        for name in ("training_record", "hold_predictions", "tune_diagnostics")
    }
    plan = SimpleNamespace(run_id=result.run_id)
    receipt = SimpleNamespace(status="ok", run_status="succeeded", run_id=result.run_id)
    argv = [
        design.STUDY,
        "run",
        "--root",
        str(tmp_path),
        "--model-inputs",
        "refs.json",
        "--variant",
        "identity",
        "--replicate",
        "seed_123465",
    ]
    with (
        patch.object(p7_process, "resolve_inputs", return_value=inputs),
        patch.object(design, "declare", return_value=design.declare(bindings())),
        patch.object(compute, "workflow", return_value=nullcontext()),
        patch.object(compute, "expand", return_value=(plan,)) as expand_study,
        patch.object(compute.execution, "run", return_value=result),
        patch.object(
            compute.api, "verify_run", side_effect=[ValueError("invalid run"), receipt]
        ),
        patch.object(p7_process, "artifact") as artifact,
        patch.object(p7_process, "write_references") as write,
    ):
        with pytest.raises(ValueError, match="invalid run"):
            experiment.main(argv)
        write.assert_not_called()
        experiment.main(argv)
        assert expand_study.call_args.kwargs["variants"] == ("identity",)
        assert expand_study.call_args.kwargs["replicates"] == ("seed_123465",)
        write.assert_called_once_with(
            tmp_path / "selected.json",
            {
                "response_data": inputs["response_data"].pointer,
                "manifest": inputs["manifest"].pointer,
                "model": result.output.pointer,
                "g_features": artifact.return_value.pointer,
                **{name: value.pointer for name, value in result.outputs.items()},
            },
        )
