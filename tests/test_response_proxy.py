"""Check graph estimates for query exclusion and masked FIT observations."""

import pytest
import torch

from rico.domain.mil.config import ResponseProxy
from rico.domain.regulatory_response_graph import proxy_responses
from rico.stages.mil.config import MILTrainConfig


def test_response_proxy_excludes_query_and_withheld_measurements() -> None:
    """Change the number of matches and check both FIT and unseen queries."""
    policy = ResponseProxy(neighbors=2, temperature=0.5)
    scores = torch.tensor([[0.9, -torch.inf, 0.6, 0.5]])
    values = torch.tensor([[10.0], [999.0], [3.0], [4.0]])
    result = proxy_responses(
        scores.topk(policy.candidates),
        torch.tensor([0, 0]),
        torch.tensor([0, -1]),
        values,
        policy,
    )
    expected = (torch.tensor([[0.6, 0.5], [0.9, 0.6]]) / 0.5).softmax(-1)
    torch.testing.assert_close(
        result[:, 0], (expected * torch.tensor([[3.0, 4.0], [10.0, 3.0]])).sum(1)
    )


def test_proxy_parameters_survive_json_and_reject_invalid_temperature() -> None:
    """A saved experiment specifies how to estimate a missing response."""
    config = MILTrainConfig(proxy=ResponseProxy(neighbors=7))
    assert (
        MILTrainConfig.model_validate_json(config.model_dump_json()).proxy.neighbors
        == 7
    )
    with pytest.raises(ValueError):
        ResponseProxy(temperature=0)


def test_visible_response_budget() -> None:
    """Count rows withheld for the minibatch and the minimum hiding fraction."""
    ResponseProxy().check_batch(20, 4)
    with pytest.raises(ValueError):
        ResponseProxy().check_batch(20, 5)
    with pytest.raises(ValueError):
        ResponseProxy(hidden_fraction=0.5).check_batch(20, 4)


def test_masked_retrieval_remains_differentiable_at_high_temperature() -> None:
    """Softening gene predictions must leave masked entries and coefficient fits intact."""
    from typing import cast

    from rico.domain.mil.graph_encoder import RegulatoryGraphEncoder
    from rico.domain.mil.inputs import FeatureLayout
    from rico.domain.mil.query import QueryBackbone
    from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval

    core = QueryBackbone(FeatureLayout(2, 2), latent_dim=4)
    model = PriorWeightedDonorRetrieval(cast(RegulatoryGraphEncoder, core))
    query = torch.ones(1, 4, requires_grad=True)
    features = torch.eye(4)
    inputs = (query, features[:1], features, features, features)
    mask = torch.tensor([True, False, False, False])
    baseline, _ = model.retrieve(*inputs, hidden=mask)
    coefficient, weights = model.retrieve(
        *inputs, hidden=mask, gene_temperature_multiplier=1.5
    )
    torch.testing.assert_close(coefficient, baseline)
    assert weights[0, 0] == 0
    weights[0, 1].backward()
    assert query.grad is not None and torch.isfinite(query.grad).all()
