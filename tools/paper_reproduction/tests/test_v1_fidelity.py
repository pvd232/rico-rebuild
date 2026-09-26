"""Focused equation, gradient-estimator and supervision-boundary checks for v1."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from tools.paper_reproduction.v1_fidelity.model import (
    AdaPertV1, Equation6Encoder, ModelConfig, categorical_threshold,
    normalized_square_distance,
)
from tools.paper_reproduction.v1_fidelity.data import main_text_deg


def test_equation6_matches_explicit_one_hot_mean():
    """The compact embedding implementation equals the written one-hot linear graph rule."""
    edges = torch.tensor([[0, 2, 1, 1], [1, 1, 2, 2]])
    model = Equation6Encoder(edges, 4, 3, 2).double()
    a = torch.tensor([[0., 0., 0., 0.], [.5, 0., .5, 0.],
                      [0., 1., 0., 0.], [0., 0., 0., 0.]], dtype=torch.double)
    expected = a @ (a @ torch.eye(4, dtype=torch.double) @ model.first_projection.weight)
    expected = expected @ model.layers[0].weight.T
    torch.testing.assert_close(model(), expected, rtol=1e-12, atol=1e-12)
    model().square().sum().backward()
    assert model.first_projection.weight.grad is not None
    assert model.layers[0].weight.grad.norm() > 0


def test_binary_forward_and_declared_categorical_gradient():
    """Hard selection is binary; backward equals the declared categorical surrogate."""
    scores = torch.tensor([[2., 0., -1.], [0., 1., 2.]], requires_grad=True)
    gates, counts, probability = categorical_threshold(scores, 1., .3, False)
    assert torch.equal(gates.detach(), (scores.softmax(-1) > .3).float())
    assert torch.equal(counts, gates.detach().sum(-1))
    weights = torch.tensor([1., 3., -2.])
    actual = torch.autograd.grad((gates * weights).sum(), scores, retain_graph=True)[0]
    expected = torch.autograd.grad((probability * weights).sum(), scores)[0]
    torch.testing.assert_close(actual, expected)
    assert actual.norm() > 0


def test_threshold_shift_invariance_and_explicit_noise():
    """Fixed Gumbel noise and adding a constant logit preserve the selected set."""
    scores = torch.tensor([[3., 0., -2.]])
    noise = torch.tensor([[.1, -.2, .3]])
    a = categorical_threshold(scores, .7, .2, True, noise)
    b = categorical_threshold(scores+10, .7, .2, True, noise)
    assert torch.equal(a[0], b[0])
    torch.testing.assert_close(a[2], b[2])


def test_empty_selection_is_not_silently_filled():
    """An empty set stays empty rather than receiving an undocumented top-one fallback."""
    gates, counts, _ = categorical_threshold(torch.zeros(2, 5), 1., .9, False)
    assert torch.equal(gates, torch.zeros_like(gates))
    assert counts.sum() == 0


def test_normalized_square_distance_zero_convention():
    """The literal normalized-vector distance differs from 2(1−cos) at a zero vector."""
    zero = torch.zeros(1, 3)
    nonzero = torch.tensor([[1., 2., -3.]])
    torch.testing.assert_close(normalized_square_distance(zero, nonzero), torch.ones(1))
    assert normalized_square_distance(zero, zero).item() == 0
    torch.testing.assert_close(normalized_square_distance(nonzero, -nonzero), torch.tensor([4.]))


def test_eq14_does_not_add_fdr_or_fold_change_filters():
    """Main-text DEG membership depends only on the stated unadjusted p-value threshold."""
    np.testing.assert_array_equal(main_text_deg(np.array([.001, .049, .05, .9, np.nan])),
                                   np.array([True, True, False, False, False]))


def test_reconstruction_gene_sum_and_component_scales():
    """Equation 15 sums genes, Eq16 sums masked Huber, and Eq20 uses normalized distance."""
    semantics = torch.randn(4, 6)
    semantics[-1] = 0
    config = ModelConfig(latent_dim=3, graph_layers=1, hidden_dim=8, dropout=0.)
    model = AdaPertV1(torch.tensor([[0, 1, 2], [1, 2, 0]]), 3, semantics, 4, config)
    truth = torch.tensor([[1., 2., 3., 4.], [1., 0., 1., 0.]])
    prediction = truth + 1
    control = torch.zeros_like(truth)
    deg = torch.tensor([[True, False, True, False], [False, False, False, False]])
    extra = {'context':torch.tensor([[1., 2., 1.], [0., 0., 0.]]),
             'perturbed':torch.tensor([True, False]), 'selected_nodes':torch.tensor([2., 0.])}
    total, terms = model.loss(prediction, truth, control, deg, extra, .5)
    assert terms['reconstruction'].item() == 4
    assert terms['reconstruction_per_gene_MSE'].item() == 1
    nondeg = (F.huber_loss(prediction, control, delta=.5, reduction='none') * ~deg).sum(-1).mean()
    torch.testing.assert_close(terms['nonDEG_Huber_sum'], nondeg)
    torch.testing.assert_close(total, terms['reconstruction']+.01*nondeg+.1*terms['response_alignment'])
    assert model.decoder[0].in_features == 2*config.latent_dim


def test_deterministic_inference_and_model_reload():
    """Evaluation and reloaded weights return identical predictions and context counts."""
    config = ModelConfig(latent_dim=3, graph_layers=2, hidden_dim=8, dropout=.2)
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]])
    semantics = torch.randn(4, 6); semantics[-1] = 0
    model = AdaPertV1(edges, 3, semantics, 4, config).eval()
    replica = AdaPertV1(edges, 3, semantics, 4, config).eval()
    replica.load_state_dict(model.state_dict())
    control, ids = torch.randn(2, 4), torch.tensor([0, 3])
    with torch.no_grad():
        a, ax = model(control, ids)
        b, bx = replica(control, ids)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert torch.equal(ax['selected_nodes'], bx['selected_nodes'])
    assert ax['context'][1].count_nonzero() == 0


@pytest.mark.parametrize('temperature,threshold', [(0., .2), (1., 0.), (1., 1.)])
def test_invalid_selector_contract_rejected(temperature, threshold):
    """Invalid threshold and temperature values fail before training."""
    with pytest.raises(ValueError):
        categorical_threshold(torch.zeros(1, 3), temperature, threshold, False)
