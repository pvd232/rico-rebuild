"""Historical G identity equations, gradient boundary, and fail-closed intent."""

import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from torch.nn import functional as F

from rico.commands import p7_process as launch
from rico.domain.mil.config import ResponseProxy
from rico.domain.mil.graph_neighborhoods import RegulatoryNeighborhoods
from rico.domain.mil.learned_identity import (
    LearnedIdentity,
    annotation_pca,
    corrected_string,
    dynamic_seeds,
    masked_proxy_loss,
    normalize_fit,
    proxy_similarity,
    response_projection,
)
from rico.domain.mil.process_inputs import BANK_FILES
from rico.domain.mil.tensors import GraphPack
from rico.experiments.p7_process_ablation import design
from rico.loss.mil.objective import compute_objective
from tests.test_mil_objective import inputs


def test_annotation_pca_only_fit_sets_teacher_and_mask():
    torch.manual_seed(52)
    raw = torch.randn(24, 13, dtype=torch.float64)
    fit = torch.arange(20)
    raw[:20, -1] = 3
    raw[20:, -1] = 1000
    x, w = annotation_pca(raw, fit, 5)
    assert not x[:, -1].count_nonzero() and not w[-1].count_nonzero()
    teacher = normalize_fit(x @ w, fit)
    torch.testing.assert_close(teacher[fit].std(0, unbiased=False), torch.ones(5))
    modified = raw.clone()
    modified[20:] += 100
    x2, w2 = annotation_pca(modified, fit, 5)
    torch.testing.assert_close(x2[fit], x[fit], rtol=0, atol=0)
    torch.testing.assert_close(w2, w, rtol=0, atol=0)
    torch.testing.assert_close(
        normalize_fit(x2 @ w2, fit)[fit], teacher[fit], rtol=0, atol=0
    )


def test_response_projection_matches_archived_exact_module():
    path = (
        Path.home()
        / "Library/Application Support/RICO/g-production-1223/locked/placement/response_init.py"
    )
    if not path.exists():
        pytest.skip("historical G source not retained on this test host")
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "8228d7eef1c5bd6a2617ff2c4049319a9ebade1b72ca4eaf0525e91cf690553b"
    )
    ref = runpy.run_path(str(path))["fit_projection"]
    torch.manual_seed(8)
    x = torch.randn(20, 13)
    x[:, -1] = 0
    y = torch.randn(20, 17)
    actual = response_projection(x, y, 5)
    torch.testing.assert_close(actual, ref(x, y, 5), rtol=0, atol=0)
    assert not actual[-1].count_nonzero()


def test_string_correction_does_not_change_supported_rows():
    value = torch.arange(560, dtype=torch.float32).reshape(5, 112)
    missing = torch.tensor([True, False, False, True, False])
    value[missing] = 2
    corrected = corrected_string(value, missing)
    assert not corrected[missing].count_nonzero()
    torch.testing.assert_close(corrected[~missing], value[~missing], rtol=0, atol=0)
    with pytest.raises(ValueError, match="signature"):
        corrected_string(value, ~missing)


def test_live_proxy_geometry_and_head_gradient_exclude_masked_donors():
    torch.manual_seed(19)
    fit = torch.arange(20)
    x = torch.randn(24, 13)
    x[:, -1] = 0
    y = torch.randn(20, 17)
    model = LearnedIdentity(x, fit, response_projection(x[fit], y, 5), 4, 17)
    ep = cast(
        RegulatoryNeighborhoods,
        SimpleNamespace(
            gene_count=25,
            roots={
                "fit": fit,
                "tune": torch.arange(20, 22),
                "hold": torch.arange(22, 24),
            },
            row=torch.cat((fit, torch.full((5,), -1))),
            values=torch.randn(20, 64),
            proxy=ResponseProxy(),
        ),
    )
    split_rows = ep.roots
    z = model()
    sim = proxy_similarity(z, ep, split_rows)
    raw = torch.cat((z, z.new_zeros(1, 5)))
    unit = F.normalize(normalize_fit(raw, fit), dim=1)
    torch.testing.assert_close(sim, unit @ unit[fit].T, rtol=0, atol=0)
    hidden = torch.zeros(20, dtype=torch.bool)
    hidden[:3] = True
    rows = torch.arange(3)
    # One observed node, one hidden FIT node, and one unmeasured gene.
    pack = cast(
        GraphPack,
        {
            "nodes": torch.tensor([4, 2, 24]),
            "owner": torch.zeros(3, dtype=torch.long),
            "seed": torch.ones(3, 64),
        },
    )
    r = sim.masked_fill(hidden[None], -torch.inf).topk(17, dim=1)
    changed = dynamic_seeds(ep, pack, torch.tensor([0]), hidden, r)
    torch.testing.assert_close(changed["seed"][0], pack["seed"][0], rtol=0, atol=0)
    expected = (
        (r.values[[2, 24], :16] / 0.18).softmax(-1)[..., None]
        * ep.values[r.indices[[2, 24], :16]]
    ).sum(1)
    torch.testing.assert_close(changed["seed"][1:], expected, rtol=0, atol=0)
    loss = masked_proxy_loss(sim, fit, ep.values, rows, hidden)
    loss.backward()
    assert model.projection.grad is not None and model.projection.grad.abs().sum() > 0
    assert not model.projection.grad[-1].count_nonzero()
    batch = inputs(torch.float32)
    head = model.reconstruction
    # Direct head shape is 4x5 in this independent small objective fixture.
    direct = head[:, :5]
    p = loss.detach()
    result = compute_objective(batch, direct_head=direct, proxy_penalty=p)
    torch.testing.assert_close(
        result.terms["reconstruction"],
        0.1
        * (batch.full_queries @ direct - batch.reconstruction_target).square().mean(),
        rtol=0,
        atol=0,
    )
    result.total.backward()
    assert (
        model.reconstruction.grad is not None
        and model.reconstruction.grad.abs().sum() > 0
    )


def test_old_intent_and_bank_rejected_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    intent = design.expected_intent("grouped")
    old = design.arm_config("grouped").model_copy(
        update={"identity_encoder": "prepared_family"}
    )
    assert old.identity_encoder == "prepared_family"
    with pytest.raises(ValueError, match="intent"):
        launch.verify_intent("grouped", intent, b"obsolete", {}, old)
    called = []

    def execute(*a: object, **kw: object) -> None:
        called.append(True)

    monkeypatch.setattr(launch, "run_experiment", execute)
    intent["architecture"] = "prepared_family"
    path = tmp_path / "intent.json"
    path.write_text(json.dumps(intent))
    with pytest.raises(ValueError, match="learned-G intent"):
        launch.train_arm(tmp_path, "grouped", Path("old.json"), path)
    assert not called
    path.write_text(json.dumps(design.expected_intent("grouped")))

    def old_refs(_: Path) -> dict[str, None]:
        return {k: None for k in (*BANK_FILES, "manifest")}

    monkeypatch.setattr(launch, "read_references", old_refs)
    with pytest.raises(ValueError, match="prior pointers"):
        launch.train_arm(tmp_path, "grouped", Path("old.json"), path)
    assert not called


def test_g_teacher_zero_control_and_training_declaration():
    from viper.authoring import input
    from viper.roles import DataRole

    from rico.domain.mil.inputs import FeatureLayout, PreparedResponseData
    from rico.domain.mil.teacher import CellResponseTeacher, ResidentCellPool
    from rico.domain.mil.tensors import DependencyState
    from rico.plans.mil import declare_training_pipeline

    layout = FeatureLayout(256, 112)

    def feature_layout(_: DependencyState) -> FeatureLayout:
        return layout

    data = cast(
        PreparedResponseData,
        SimpleNamespace(
            split_rows={"fit": torch.arange(3)},
            gene_ids=["a", "b"],
            feature_layout=feature_layout,
        ),
    )
    state = cast(
        DependencyState,
        {
            "basis": torch.ones(2, 2),
            "anchors": torch.ones(3, 4),
            "memory": torch.ones(3, 2),
            "identity_encoder": "learned_g",
            "control": {"fit": torch.zeros(3, 0)},
        },
    )
    pool = cast(
        ResidentCellPool, SimpleNamespace(values=torch.ones(3, 2), offsets=[0, 1, 2, 3])
    )
    model = CellResponseTeacher.from_inputs(data, state, pool, 7)
    query, pred = model(
        torch.randn(3, 368), torch.randn(3, 2, 2), torch.ones(3, 2, dtype=torch.bool)
    )
    assert query.shape == (3, 4) and pred.shape == (3, 2)
    keys = (*BANK_FILES, "manifest", "annotations", "string_availability")
    bindings = {
        k: input(
            k,
            path=f"inputs/{k}.npz",
            data_role=DataRole.TRAIN
            if k in ("annotations", "string_availability")
            else DataRole.TUNE,
        )
        for k in keys
    }
    stages, train, prepared = declare_training_pipeline(
        bindings, design.arm_config("causal")
    )
    assert [s.stage_id for s in stages] == [
        "prepare_learned_g_identity",
        "initialize_cell_teacher",
        "train_shared_program",
    ]
    assert "g_features" in prepared
    assert "proxy_geometry" not in prepared and "control_components" not in prepared


def test_masked_proxy_weighting_only_changes_reduction():
    """Default preserves exact value/gradient; treatment weights query MSE."""
    from rico.domain.mil.learned_identity import masked_proxy_squared_error
    from rico.domain.mil.settings import PredictorLoss

    generator = torch.Generator().manual_seed(4)
    similarity = torch.randn(20, 20, generator=generator, requires_grad=True)
    values = torch.randn(20, 64, generator=generator)
    rows = torch.tensor([1, 3, 5])
    roots = torch.arange(20)
    hidden = torch.zeros(20, dtype=torch.bool)
    hidden[rows] = True
    logits, donors = (
        similarity[rows].masked_fill(hidden[None], -torch.inf).topk(16, dim=1)
    )
    old = (
        ((logits / 0.18).softmax(-1)[..., None] * values[donors]).sum(1) - values[rows]
    ).square().mean() / values.square().mean().clamp_min(1e-12)
    default = masked_proxy_loss(similarity, roots, values, rows, hidden)
    torch.testing.assert_close(default, old, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(default, similarity, retain_graph=True)[0],
        torch.autograd.grad(old, similarity, retain_graph=True)[0],
        rtol=0,
        atol=0,
    )
    squared, power = masked_proxy_squared_error(similarity, roots, values, rows, hidden)
    weight = torch.tensor([0.1, 1.0, 1.7])
    treatment = masked_proxy_loss(
        similarity, roots, values, rows, hidden, reliability=weight
    )
    torch.testing.assert_close(treatment, (squared.mean(1) * weight).mean() / power)
    assert "masked_proxy_reliability" not in PredictorLoss().model_dump()
    assert PredictorLoss(masked_proxy_reliability=True).model_dump()[
        "masked_proxy_reliability"
    ]
