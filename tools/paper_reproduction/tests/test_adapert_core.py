"""Focused observers for sparse forward semantics, gradients and prediction metrics."""
import torch
from tools.paper_reproduction.adapert_model import sparse_selection


def test_sparse_forward_and_gradient():
    """Hard pooling uses binary gates while its declared surrogate reaches the scorer."""
    scores = torch.tensor([[2., 0., -1.], [0., 1., 2.]], requires_grad=True)
    gates, counts = sparse_selection(scores, 1., .3, False)
    assert torch.equal(gates.detach(), (scores.softmax(-1) > .3).float())
    assert torch.equal(counts, torch.tensor([1., 1.]))
    (gates * torch.tensor([1., 2., 4.])).sum().backward()
    assert torch.isfinite(scores.grad).all() and scores.grad.abs().sum() > 0


def test_empty_context_is_not_silently_replaced():
    """A uniform categorical distribution below threshold selects nothing."""
    gates, counts = sparse_selection(torch.zeros(2, 10), 1., .2, False)
    assert counts.sum() == 0 and gates.sum() == 0


def test_repeated_deterministic_selection():
    """Inference adds no Gumbel randomness and repeats the same selected set."""
    scores = torch.arange(20.).reshape(2, 10)
    assert torch.equal(sparse_selection(scores, 1., .1, False)[0],
                       sparse_selection(scores, 1., .1, False)[0])
