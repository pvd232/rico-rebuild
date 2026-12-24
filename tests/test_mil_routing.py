"""Verify budget-preserving process routing independently of training."""

import torch

from rico.domain.mil.decoder import FixedBasisDecoder


def head() -> FixedBasisDecoder:
    torch.manual_seed(7)
    basis = torch.linalg.qr(torch.randn(32, 8)).Q
    decoder = FixedBasisDecoder(basis, fields=6, width=8)
    with torch.no_grad():
        decoder.activity_gain.copy_(torch.tensor([0.4, -0.3, 0.2, 0.0, 0.1, 0.3]))
        decoder.activity_cap.fill_(0.25)
    return decoder


def test_relative_routing_preserves_gain_budget_and_sign() -> None:
    decoder = head()
    logits = torch.tensor(
        [[5.0, -2.0, 1.0, 7.0, 0.0, 1.0], [-2.0, 5.0, 1.0, 0.0, 1.0, -1.0]]
    )
    global_weights = decoder.activity_weights()
    weights = decoder.activity_weights(logits)
    torch.testing.assert_close(
        weights.abs().sum(-1), global_weights.abs().sum().expand(2)
    )
    torch.testing.assert_close(weights, decoder.activity_weights(logits + 8.0))
    assert (weights * global_weights >= 0).all()
    assert weights[:, 3].abs().sum() == 0
    assert weights[0, 0] > weights[1, 0]
    assert weights[1, 1].abs() > weights[0, 1].abs()


def test_neutral_routing_recovers_original_decoder_and_gradients() -> None:
    decoder = head()
    coefficients = torch.randn(4, 8)
    activity = torch.randn(4, 32, 6)
    logits = torch.zeros(4, 6, requires_grad=True)
    baseline = decoder(coefficients, activity)
    routed = decoder(coefficients, activity, gate_logits=logits)
    torch.testing.assert_close(routed, baseline)
    routed.square().mean().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0
    torch.testing.assert_close(logits.grad.sum(-1), torch.zeros(4), atol=1e-7, rtol=0)
    assert decoder.activity_gain.grad is not None
    assert decoder.activity_gain.grad[3] != 0


def test_empty_gain_budget_is_finite_with_neutral_gradient() -> None:
    decoder = head()
    with torch.no_grad():
        decoder.activity_gain.zero_()
    logits = torch.randn(2, 6, requires_grad=True)
    weights = decoder.activity_weights(logits)
    torch.testing.assert_close(weights, torch.zeros_like(weights))
    weights.sum().backward()
    assert decoder.activity_gain.grad is not None
    torch.testing.assert_close(decoder.activity_gain.grad, 2 * decoder.activity_cap)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_underflow_recovers_global_weights() -> None:
    decoder = head()
    logits = torch.tensor([[-1000.0, -1000.0, -1000.0, 1000.0, -1000.0, -1000.0]])
    torch.testing.assert_close(
        decoder.activity_weights(logits)[0], decoder.activity_weights()
    )
