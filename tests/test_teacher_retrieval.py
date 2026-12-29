"""Check the paired VIPER design and the computational paths on CPU fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from viper.artifact_values import Artifact, StageArtifactRef
from viper.authoring import ComputationDraft, _compile_metrics, _compile_variant, expand
from viper.benchmark import _SavedInput
from viper.references import (
    GitFileRef,
    GitSource,
    LocalStageResultSnapshotRef,
    RunFile,
    StoredFile,
)
from viper.roles import DataRole
from viper.runtime import LocalEnvSpec, PythonEnvSpec

from rico.domain.mil.context import configure_context
from rico.domain.mil.decoder import FixedBasisDecoder
from rico.domain.mil.graph_encoder import RegulatoryGraphEncoder
from rico.domain.mil.inference import coefficient_query, predict_split, prepare
from rico.domain.mil.inputs import PreparedResponseData, ResponseEnvironment
from rico.domain.mil.optimization import optimizers
from rico.domain.mil.programs import SourceProgramEncoder
from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval
from rico.domain.mil.settings import PredictorUpdates, TeacherUpdates
from rico.domain.mil.teacher import ResidentCellPool
from rico.domain.mil.training import TeacherSession, objective_inputs, start_teacher
from rico.experiments.p7_process_ablation import expected_intent
from rico.experiments.teacher_retrieval import (
    BANK_INTENT,
    SEEDS,
    STUDY,
    declare,
    variants,
)
from rico.loss.mil.teacher import teacher_terms
from rico.stages.mil.config import CellTeacherConfig, MILTrainConfig, stage_seed
from rico.stages.mil.training import training_recipe
from tests.mil_fixtures import dependency_state, prepared_episodes
from tests.test_mil_graph_encoder import make_base
from tests.test_p7_native import graph

ROOT = Path(__file__).resolve().parents[1]


def binding(name: str, role: DataRole) -> Artifact:
    """An in-memory declaration fixture only. No artifact is resolved or executed."""
    saved = _SavedInput(
        run=RunFile.at(
            sha256="a" * 64,
            bytes=1,
            stored_at=StoredFile(
                snapshot=LocalStageResultSnapshotRef(workspace=ROOT, commit="b" * 64),
                path="runs/prior/resolved.yaml",
            ),
        ),
        artifact=StageArtifactRef(stage_id="source", artifact_name=name),
        path=f"inputs/datasets/fixture/{name}.bin",
        data_role=role,
    )
    return Artifact(saved, "01ARZ3NDEKTSV4RRFFQ69G5FAV", {})


def test_one_study_and_only_selected_estimators_reach_hold():
    assert json.loads((ROOT / BANK_INTENT).read_text()) == expected_intent("grouped")
    inputs = {
        name: binding(name, DataRole.TUNE)
        for name in (
            "response_data",
            "cell_pool",
            "dependency",
            "manifest",
            "tune_truth",
        )
    }
    for name in ("annotations", "string_availability"):
        inputs[name] = binding(name, DataRole.TRAIN)
    split, truth = (
        binding("split", DataRole.BENCHMARK),
        binding("truth", DataRole.BENCHMARK),
    )
    with pytest.raises(ValueError, match="role"):
        declare({**inputs, "unwanted": truth}, split, truth)
    study, benchmark = declare(inputs, split, truth)
    assert study.experiment_id == benchmark.benchmark_id == STUDY
    assert tuple(study.replicates.values()) == (123464, 123465, 123466)
    assert set(study.variants) == {
        "reference",
        "no_direct",
        "no_retrieval",
        "frozen",
        "anchors",
        "direct_student",
    }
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
    plans = expand(study, benchmark=benchmark, source=source, env=env)
    assert len({plan.run_id for plan in plans}) == 18
    assert {(plan.variant, plan.replicate) for plan in plans} == {
        (name, f"seed_{seed}") for name in variants() for seed in SEEDS
    }
    metrics = _compile_metrics(ROOT, study)
    assert {"direct_student_objective", "learned_g_objective", "pearson_delta"} <= {
        m.metric_id for m in metrics
    }
    digests = set()
    for name, arm in study.variants.items():
        spec = _compile_variant(STUDY, name, arm)
        digests.add(spec.config_digests["train_shared_program"])
        training = arm.stages["train_shared_program"]
        assert isinstance(training.spec, ComputationDraft)
        config = training.spec.config
        assert isinstance(config, MILTrainConfig)
        assert config == variants()[name]
        assert MILTrainConfig.model_validate_json(config.model_dump_json()) == config
        assert config.replicate_seeds == SEEDS
        assert (
            config.program_fields == 6
            and config.program_routing == "historical_sigmoid"
        )
        assert (
            config.minimum_passes,
            config.plateau_patience,
            config.predictor_passes,
        ) == (8, 5, 32)
        assert arm.estimator == training.outputs["model"]
        for stage in arm.stages.values():
            assert isinstance(stage.spec, ComputationDraft)
            assert stage.spec.file_access == "declared"
            if stage.spec.kind == "eval":
                assert stage.spec.inputs["model"] == arm.estimator
                assert (
                    stage.spec.inputs["scoring_truth"]
                    == benchmark.splits["scoring_truth"]
                )
            else:
                assert not {"scoring_truth", "test"} & stage.spec.inputs.keys()
        teacher = arm.stages.get("initialize_cell_teacher")
        if name in ("anchors", "direct_student"):
            assert (
                teacher is None
                and not {"cell_pool", "teacher"} & training.spec.inputs.keys()
            )
        else:
            assert teacher is not None and isinstance(teacher.spec, ComputationDraft)
            init = teacher.spec.config
            assert isinstance(init, CellTeacherConfig)
            assert init.replicate_seeds == SEEDS and init.teacher == config.teacher
            assert init.epochs == 25
            assert init.teacher.objective == (
                name if name.startswith("no_") else "full"
            )
    assert len(digests) == 6


@pytest.mark.parametrize("seed", SEEDS)
def test_stage_seed_is_paired_and_checked(seed: int):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for config in variants().values():
            assert training_recipe(config).seed == seed
        torch.manual_seed(42)
        with pytest.raises(ValueError, match="replicate"):
            stage_seed(123465, SEEDS)
        assert stage_seed(123465, ()) == 123465


def test_teacher_omits_only_the_requested_gradients():
    torch.manual_seed(74)
    key = torch.randn(2, 4, requires_grad=True)
    z = torch.randn(2, 3, requires_grad=True)
    fit = dict(
        memory=torch.randn(5, 3),
        mean=torch.randn(3),
        std=torch.rand(3) + 1,
        decoder=torch.randn(8, 3),
        matched=torch.randn(5, 8),
        shift=torch.randn(5, 8),
        global_truth=torch.randn(5, 8),
    )
    bank, idx, anchors = torch.randn(5, 4), torch.tensor([1, 3]), torch.randn(5, 4)
    args = key, z, fit, bank, idx, anchors, 12
    full = teacher_terms(*args)
    assert len(full) == 6
    for objective, prefix in (("no_direct", "direct_"), ("no_retrieval", "retrieval_")):
        parts = teacher_terms(*args, settings=variants()[objective].teacher)
        expected = {k: v for k, v in full.items() if not k.startswith(prefix)}
        assert set(parts) == set(expected) and "anchor" in parts
        for k, v in parts.items():
            torch.testing.assert_close(v, expected[k], rtol=0, atol=0)
        grad, head_grad = torch.autograd.grad(
            torch.stack(list(parts.values())).sum(), (key, z), allow_unused=True
        )
        assert grad.isfinite().all() and grad.abs().sum() > 0
        assert (head_grad is None) == (objective == "no_direct")
    assert TeacherUpdates().model_dump().get("objective") is None


def test_no_update_controls_use_distinct_keys():
    torch.manual_seed(SEEDS[0])
    state = dependency_state(4, 6, 3)
    state["anchors"].normal_()
    data = cast(PreparedResponseData, SimpleNamespace())
    frozen = training_recipe(variants()["frozen"])
    session = TeacherSession()
    state["keys"] = torch.randn_like(state["anchors"])
    original = state["keys"].clone()
    session.refresh(data, state, None, frozen)
    torch.testing.assert_close(state["keys"], original)
    with pytest.raises(ValueError, match="restored teacher"):
        session.refresh(data, state, None, training_recipe(variants()["reference"]))
    for name in ("anchors", "direct_student"):
        recipe = training_recipe(variants()[name])
        with pytest.raises(ValueError, match="cannot consume"):
            start_teacher(data, state, cast(ResidentCellPool, object()), recipe, None)
        session = start_teacher(data, state, None, recipe, None)
        session.refresh(data, state, None, recipe)
        assert session.history == [] and session.model is None
        expected = (
            state["anchors"]
            if name == "anchors"
            else torch.zeros_like(state["anchors"])
        )
        torch.testing.assert_close(state["keys"], expected)


def test_direct_model_bypasses_poisoned_donors_in_calibration_training_and_hold():
    episodes = prepared_episodes()
    core = RegulatoryGraphEncoder(make_base(), episodes, 22, "regulatory", 4)
    configure_context(core, "affine")
    model = PriorWeightedDonorRetrieval(core)
    model.use_direct_coefficients(64)
    basis = torch.eye(64)
    model.shared_decoder = FixedBasisDecoder(basis, 6)
    model.activity = SourceProgramEncoder(graph(), basis, routing="historical_sigmoid")
    model.eval()
    optimizer, _ = optimizers(model)
    assert model.coefficient_head is not None
    assert any(
        p is model.coefficient_head.weight
        for g in optimizer.param_groups
        for p in g["params"]
    )
    assert not model.matrix.requires_grad
    features = {"fit": torch.randn(24, 128), "hold": torch.randn(3, 128)}
    poison = torch.full((24, 64), float("nan"))
    response = torch.randn(24, 64)
    env = ResponseEnvironment(
        core.layout,
        dict(
            memory=poison,
            decoder=basis,
            student_features=features,
            perts={},
            graph={"fit": prepare(episodes, episodes.roots["fit"])},
            off_basis={"bank": poison, "reliability": poison[:, 0]},
        ),
        dict(
            memory=poison,
            decoder=basis,
            matched=response,
            global_truth=response,
            reliability=torch.ones(24),
        ),
        episodes,
        torch.zeros(24, 128),
        {"fit": torch.zeros_like(response), "hold": torch.zeros(3, 64)},
        {},
        {"fit": 0, "hold": 0},
        graph(),
    )
    rows = torch.arange(3)
    assert coefficient_query(model, env, rows).isfinite().all()
    data = cast(
        PreparedResponseData,
        SimpleNamespace(
            normalized_responses=response, gene_mse_scale=torch.tensor(1.0)
        ),
    )
    hidden = torch.arange(24) < 3
    batch, weights = objective_inputs(
        data,
        model,
        env,
        rows,
        prepare(episodes, rows, hidden),
        hidden,
        PredictorUpdates(),
    )
    assert weights.numel() == 0 and batch.gene_prediction.isfinite().all()
    torch.testing.assert_close(batch.coefficients, model.coefficient_head(batch.query))
    batch.coefficients.square().mean().backward()
    assert model.coefficient_head.weight.grad is not None
    assert model.coefficient_head.weight.grad.abs().sum() > 0
    prediction = predict_split(model, env, "hold", adjust_residual=True)
    assert prediction.isfinite().all()
    env.keys.normal_()
    poison.normal_()
    torch.testing.assert_close(
        prediction, predict_split(model, env, "hold", adjust_residual=True)
    )
