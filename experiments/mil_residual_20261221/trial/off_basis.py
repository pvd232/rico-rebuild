"""Extend a fixed response basis with a donor-weighted correction.

A row of the FIT bank is the average response to a measured perturbation.
The learned retrieval distribution selects rows. Removing their projection
onto the decoder basis keeps only coordinates outside that linear space.
The decoder itself can already emit off-basis signal via its nonlinearities.
"""

import torch

ALPHA = 0.75


@torch.no_grad()
def residual_bank(responses: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Precompute FIT residuals in double precision once per model.

    Inputs have shapes [FIT perturbations, genes] and [genes, basis width].
    The returned rows follow the original FIT order and use the basis dtype.
    A dependent column would make reduced QR project out arbitrary extra
    directions, so require the same full column rank as the inference study.
    """
    if responses.ndim != 2 or basis.ndim != 2 or responses.shape[1] != basis.shape[0]:
        raise ValueError("FIT responses and decoder must share the gene axis")
    if not torch.isfinite(basis).all() or not torch.isfinite(responses).all():
        raise ValueError("Nonfinite response or basis")
    q, r = torch.linalg.qr(basis.double(), mode="reduced")
    if torch.linalg.matrix_rank(r) != basis.shape[1]:
        raise ValueError("Decoder columns are linearly dependent")
    y = responses.double()
    residuals = y - (y @ q) @ q.T
    torch.testing.assert_close(
        residuals @ q, torch.zeros_like(y @ q), rtol=0, atol=1e-8
    )
    return residuals.to(dtype=basis.dtype)


def recover(
    prediction: torch.Tensor, weights: torch.Tensor, bank: torch.Tensor
) -> torch.Tensor:
    """Use the model's masked, temperature-adjusted probabilities as supplied.

    The projection is fixed. Autograd must reach the query through the
    weights, so the gene-level loss can train the choice of FIT donors.
    """
    return prediction + ALPHA * (weights @ bank)
