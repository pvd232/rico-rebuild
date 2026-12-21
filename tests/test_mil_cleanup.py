"""Behavioral tests for the clean predictor and experimental branch points."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast, override

import numpy as np
import pytest
import torch

from rico.domain.mil.config import ModelConfig
from rico.domain.mil.context import (
    ContextCore,
    ContextLayer,
    configure_context,
    gene_context,
)
from rico.domain.mil.decoder import FixedBasisDecoder
from rico.domain.mil.graph_neighborhoods import pack_relation_edges
from rico.domain.mil.inference import predict_split
from rico.domain.mil.inputs import (
    FeatureLayout,
    PreparedRegulatoryEpisodes,
    PreparedResponseData,
    ResponseEnvironment,
)
from rico.domain.mil.model import construct_model
from rico.domain.mil.optimization import optimizers
from rico.domain.mil.programs import ProcessProgramEncoder
from rico.domain.mil.query import RetrievalQuery
from rico.domain.mil.stopping import StoppingPolicy, stop_reason
from rico.domain.mil.tensors import GraphPack, RegulatoryAssets, ResponseContext
from rico.stages.mil import MILTrainConfig


def graph_fixture() -> dict[str, np.ndarray]:
    return dict(
        state_ids=np.array(["g", "p1", "p2", "p3"]),
        process_ids=np.array(["p1", "p2", "p3"]),
        process_group=np.array([-1, 0, 1, -1]),
        hgnc_ids=np.array(["g", "q"]),
        seed_query=np.array([0, 0, 1]),
        seed_node=np.array([1, 3, 2]),
        seed_role=np.array([0, 2, 1]),
        seed_value=np.ones(3, np.float32),
        relation_names=np.array(["positive"]),
        edge_0_index=np.array([[1, 2], [3, 3]]),
        edge_0_weight=np.ones(2, np.float32),
    )


def basis():
    return torch.linalg.qr(torch.randn(50, 16)).Q


def test_decoder_initializes_from_response_inputs_and_has_fixed_basis():
    torch.manual_seed(44)
    d = basis()
    c = torch.randn(6, 16) * 0.1
    head = FixedBasisDecoder(d, 1, width=12)
    receipt = head.initialize(c)
    p = torch.zeros(6, 50, 1)
    torch.testing.assert_close(head(c, p), 2 * c @ d.T, atol=2e-6, rtol=2e-4)
    assert receipt["terminal_channels"] == 0
    assert "basis" in dict(head.named_buffers()) and "basis" not in dict(
        head.named_parameters()
    )
    assert head.input.in_features == 17
    head.activity_gain.data.fill_(0.3)
    c.requires_grad_()
    p = torch.randn_like(p, requires_grad=True)
    head(c, p).square().mean().backward()
    assert c.grad is not None and p.grad is not None
    assert c.grad.abs().sum() > 0 and p.grad.abs().sum() > 0
    assert head.basis.grad is None
    head.constrain()
    assert head.geometry().get("max_factor_gain_error", float("inf")) < 2e-5


@pytest.mark.parametrize("fields", [1])
def test_programs_use_process_memberships_without_terminal_routes(fields: int) -> None:
    g = graph_fixture()
    d = basis()
    p = ProcessProgramEncoder(g, d, 8, fields=fields)
    p.U.data.normal_()
    p.A.data.normal_()
    p.constrain()
    q = torch.tensor([0, 1])
    output = p(q)
    assert output.shape == (2, 50, fields)
    assert output.square().mean(1).sqrt().max() <= 1.000001
    output.square().sum().backward()
    assert p.activities_encoder.seed_logits.grad is not None
    assert p.U.grad is not None and p.A.grad is not None
    assert p.activities_encoder.seed_logits.grad.abs().sum() > 0
    assert p.U.grad.abs().sum() > 0 and p.A.grad.abs().sum() > 0
    assert not any("terminal" in k or "output_logits" in k for k in p.state_dict())


def test_query_projection_replaces_singleton_router():
    m = RetrievalQuery(10, 16, 8)
    x = torch.randn(4, 10)
    projected = torch.nn.functional.normalize(m.query_projection(m.body(x)), dim=1)
    previous = torch.nn.functional.normalize(torch.ones(4, 1) * projected, dim=1)
    torch.testing.assert_close(m(x), previous)
    assert set(dict(m.named_children())) == {"body", "query_projection"}


def test_affine_context_can_add_new_gene_coordinates():
    layer = SimpleNamespace(
        gate=torch.zeros(12, 128),
        regulatory_share_logit=torch.nn.Parameter(torch.zeros(())),
        self_projection=torch.nn.Identity(),
        mix_logit=torch.tensor(0.0),
    )
    core = SimpleNamespace(layers=[layer])
    configure_context(cast(ContextCore, core), "affine")
    target = torch.zeros(2, 64)
    target[:, 0] = 1
    message = torch.randn(2, 12, 64)
    present = torch.zeros(2, 12, dtype=torch.bool)
    present[:, 8:] = True
    e = torch.zeros(2, 8)
    r = torch.ones(2, 4) / 4
    gene = torch.ones(2, dtype=torch.bool)
    torch.testing.assert_close(
        gene_context(
            cast(ContextLayer, layer), target, message, present, e, r, target, gene
        ),
        target,
    )
    layer.context_shift.data.fill_(0.1)
    out = gene_context(
        cast(ContextLayer, layer), target, message, present, e, r, target, gene
    )
    assert out[:, 1:].abs().sum() > 0


def test_early_termination_requires_matched_persistent_negative_evidence():
    recipe = cast(
        StoppingPolicy,
        SimpleNamespace(
            minimum_passes=16,
            negative_margin=0.003,
            plateau_patience=8,
            reference_curve=(0.62,) * 32,
        ),
    )
    assert stop_reason([0.60] * 15, recipe) is None
    reason = stop_reason([0.60] * 16, recipe)
    assert reason is not None and reason.startswith("negative_branch")
    assert stop_reason([0.60 + 0.001 * i for i in range(16)], recipe) is None
    assert stop_reason([0.62] * 16, recipe) == "tune_plateau"


def test_no_old_basis_or_terminal_imports_in_active_model():
    root = Path(__file__).resolve().parents[1] / "src/rico/domain/mil"
    for name in (
        "model.py",
        "programs.py",
        "decoder.py",
        "training.py",
    ):
        text = (root / name).read_text()
        for retired in (
            "MechanismActivity",
            "SignedActivitySharedDecoder",
            "AdaptiveProgramDecoder",
            "FinalPrograms",
            "DirectMILStudent",
        ):
            assert retired not in text


@pytest.mark.parametrize(
    ("family_width", "interaction_width", "key_width"),
    [(64, 112, 128), (64, 128, 128), (128, 112, 96)],
)
def test_full_clean_constructor_optimizer_and_reload_cpu(
    family_width: int, interaction_width: int, key_width: int
):
    """Vary Family, interaction and teacher key widths independently on CPU."""
    torch.manual_seed(601)
    d = torch.linalg.qr(torch.randn(160, 128)).Q
    empty = torch.empty(0, dtype=torch.long)

    class Episodes(PreparedRegulatoryEpisodes):
        def __init__(self) -> None:
            pass

        gene_count = 2
        values = torch.randn(2, 64)
        roots = {"fit": torch.tensor([0, 1])}
        regulatory: RegulatoryAssets = RegulatoryAssets(
            profiles=torch.randn(1, 317, 16),
            element_profiles=torch.randn(1, 317, 16),
            occupancy_profiles=torch.randn(1, 51),
            context_occupancy_profiles=torch.randn(1, 48),
            measured=torch.zeros(1, 4),
            availability=torch.ones(1),
            region_log_length=torch.zeros(1),
            edge_features=torch.zeros(1, 6),
            occupancy_region=torch.tensor([0]),
            edge_regions=torch.tensor([0]),
            edge_genes=torch.tensor([0]),
            occupancy_gene=torch.tensor([0]),
            hgnc_ids=["g", "q"],
        )

        @override
        def prepare(
            self,
            roots: torch.Tensor,
            hidden: torch.Tensor | None = None,
            values: torch.Tensor | None = None,
        ) -> GraphPack:
            q = roots
            n = len(q)
            edges = [(empty, empty, torch.empty(0), empty) for _ in range(12)]
            packed = pack_relation_edges(edges, n, n)
            return GraphPack(
                seed=self.values[1 - q],
                text=torch.zeros(n, 64),
                nodes=q,
                owner=torch.arange(n),
                first=torch.arange(n),
                root_first=torch.arange(n),
                region_positions=empty,
                packed_edges=[packed, packed],
            )

    ep = Episodes()
    features = torch.randn(2, family_width + interaction_width)
    g = graph_fixture()
    g["output_genes"] = np.array([str(i) for i in range(160)])
    env = ResponseEnvironment(
        layout=FeatureLayout(family_width, interaction_width),
        fit={},
        context=ResponseContext(
            graph={},
            perts={"fit": ["g", "q"]},
            decoder=d,
            student_features={"fit": features},
            memory=torch.randn(2, 128),
        ),
        episodes=ep,
        keys=torch.nn.functional.normalize(torch.randn(2, key_width), dim=1),
        mechanism_graph=g,
        targets={"fit": torch.randn(2, 160)},
        shifts={"fit": torch.zeros(2, 160)},
        offsets={"fit": 0},
    )
    g.update(
        output_hgnc=np.array(["g", "q"] + [str(i) for i in range(158)]),
        output_relations=np.array(
            ["curated_signed_positive", "curated_signed_negative", "curated_unsigned"]
        ),
        query_gene_nodes=np.array([0, 0]),
        stress_nodes=np.array([], dtype=np.int64),
        stress_required_gene=np.array([], dtype=np.int64),
    )
    g["relation_names"] = np.array(["positive", "complex_required_component"])
    g["edge_1_index"] = np.empty((2, 0), dtype=np.int64)
    g["edge_1_weight"] = np.empty(0, np.float32)
    for k in range(3):
        g[f"output_{k}_index"] = np.array([[1], [0]])
        g[f"output_{k}_weight"] = np.ones(1, np.float32)
    data = PreparedResponseData(
        response_deltas=torch.zeros(2, 160),
        fit_truth=env.targets["fit"],
        fit_loss_targets=env.targets["fit"],
        identity=features,
        split_rows={"fit": torch.arange(2)},
        perturbations={"fit": ["g", "q"]},
        gene_ids=[str(i) for i in range(160)],
        episodes=ep,
        templates={},
        mechanism_graph=g,
        normalized_responses=torch.zeros(2, 160),
        gene_mse_scale=torch.tensor(1.0),
        interaction_scalar=4.0,
        offsets={"fit": 0},
    )
    model, receipt = construct_model(data, env, 123460)
    assert model.matrix.shape == (key_width + family_width + interaction_width,) * 2
    with torch.no_grad():
        model.log_family_interaction_ratio.fill_(np.log(4))
        torch.testing.assert_close(
            model.scales()[:family_width], torch.full((family_width,), 2.0)
        )
        torch.testing.assert_close(
            model.scales()[family_width:], torch.full((interaction_width,), 0.5)
        )
        model.log_family_interaction_ratio.zero_()
    assert receipt["terminal_channels_constructed"] == 0
    optimizers(model)  # verifies exact trainable-parameter coverage
    first = predict_split(model, env, "fit")
    restored, _ = construct_model(data, env, 123460)
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(
        first, predict_split(restored, env, "fit"), rtol=0, atol=0
    )
    affine, _ = construct_model(
        data, env, 123460, architecture=ModelConfig(ag_context="affine")
    )
    optimizers(affine)
    assert torch.isfinite(predict_split(affine, env, "fit")).all()


def test_legacy_initialization_is_rejected():
    with pytest.raises(ValueError, match="Only the current"):
        ModelConfig(initialization="terminal_reference").validate()
    with pytest.raises(ValueError):
        MILTrainConfig.model_validate({"initialization": "terminal_reference"})
