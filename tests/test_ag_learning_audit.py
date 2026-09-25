import torch
from rico.research.ag_context_pair.learning_audit import donor_logprob, tune_reference


def test_self_exclusion_and_finite_kl():
    sim = torch.eye(4, requires_grad=True)
    logw = donor_logprob(sim, True)
    assert torch.count_nonzero(logw.exp().diag()) == 0
    torch.testing.assert_close(logw.exp().sum(1), torch.ones(4))
    target = (1 - torch.eye(4)) / 3
    loss = torch.nn.functional.kl_div(logw, target, reduction='batchmean')
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(sim.grad).all()


def test_tune_reference_is_rectangular_and_detached():
    fit = torch.tensor([[1., 2., -1.], [-1., 0., 4.]])
    tune = torch.tensor([[2., 1., -2.]], requires_grad=True)
    target = tune_reference(fit, tune)
    assert target.shape == (1, 2) and not target.requires_grad
    torch.testing.assert_close(target.sum(1), torch.ones(1))
