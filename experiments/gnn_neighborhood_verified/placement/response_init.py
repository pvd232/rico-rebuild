"""FIT-only response initialization of the student annotation projection."""

import torch
from torch import Tensor


@torch.no_grad()
def fit_projection(x: Tensor, y: Tensor, width: int) -> Tensor:
    """Map supported annotations to centered response PC scores in two gradient steps."""
    assert x.ndim == y.ndim == 2 and len(x) == len(y) and 0 < width < len(y)
    a = x.detach().cpu().double()
    b = y.detach().cpu().double()
    b = b - b.mean(0)
    values, vectors = torch.linalg.eigh(b @ b.T)
    assert values[-width] > 0 and values[-width] > values[-width - 1]
    scores = vectors[:, -width:].flip(1) * values[-width:].flip(0).sqrt()
    # Fix signs by the largest absolute FIT score on each axis.
    scores *= scores.gather(0, scores.abs().argmax(0, keepdim=True)).sign()
    rate = torch.linalg.eigvalsh(a @ a.T)[-1].reciprocal()
    w = rate * (a.T @ scores)
    w += rate * (a.T @ (scores - a @ w))
    scale = (a @ w).std(0, unbiased=False)
    assert torch.isfinite(scale).all() and (scale > 0).all()
    return (w / scale).to(x)


@torch.no_grad()
def install(x: Tensor, y: Tensor, weight: Tensor, inactive: Tensor) -> None:
    """Keep optimizer ownership, noise calibration, teacher and masking hook intact."""
    assert x.shape == (1703, 6766) and y.shape == (1703, 5000)
    assert weight.shape == (6766, 256) and int(inactive.sum()) == 403
    assert torch.equal(inactive, x.abs().amax(0) == 0)
    assert not weight[inactive].count_nonzero()
    w = fit_projection(x, y, 256)
    assert not w[inactive].count_nonzero() and not torch.equal(weight, w)
    sd = (x.cpu().double() @ w.cpu().double()).std(0, unbiased=False)
    torch.testing.assert_close(sd, torch.ones_like(sd), atol=2e-5, rtol=0)
    weight.copy_(w)
