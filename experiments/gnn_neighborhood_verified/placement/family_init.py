"""Seed the v2 student with FIT-only ridge Family64 at fixed network width."""

import torch
from torch import Tensor


@torch.no_grad()
def ridge(x: Tensor, memory: Tensor, width: int) -> Tensor:
    """Recover the centered, whitened family frame and standardize its ridge map."""
    assert x.ndim == memory.ndim == 2 and len(x) == len(memory)
    assert 0 < width < min(memory.shape)
    a = x.cpu().double()
    b = memory.cpu().float()
    b = b - b.mean(0, keepdim=True)
    _, s, right = torch.linalg.svd(b.double(), full_matrices=False)
    assert s[width - 1] > s[width] > 0
    p = right[:width].T.float() / s[:width].float().clamp_min(1e-6)
    p *= p.gather(0, p.abs().argmax(0, keepdim=True)).sign()
    y = (b @ p).double()
    # The archived trainer divides standardized X by sqrt(number of features).
    k = a @ a.T
    k.diagonal().add_(100_000.0 / a.shape[1])
    w = a.T @ torch.cholesky_solve(y - y.mean(0), torch.linalg.cholesky(k))
    sd = (a @ w).std(0, unbiased=False)
    assert torch.isfinite(sd).all() and (sd > 0).all()
    return (w / sd).to(x)


@torch.no_grad()
def install(x: Tensor, memory: Tensor, weight: Tensor, inactive: Tensor) -> None:
    """Duplicate each axis four times at step zero, then train all columns freely."""
    assert x.shape == (1703, 6766) and memory.shape == (1703, 128)
    assert weight.shape == (6766, 256) and int(inactive.sum()) == 403
    assert torch.equal(inactive, x.abs().amax(0) == 0)
    small = ridge(x, memory, 64)
    assert not small[inactive].count_nonzero()
    weight.copy_(small.repeat(1, 4))
    z = x.cpu().double() @ weight.cpu().double()
    torch.testing.assert_close(z, z[:, :64].repeat(1, 4), rtol=0, atol=1e-10)
    torch.testing.assert_close(
        z.std(0, unbiased=False), torch.ones(256, dtype=z.dtype), rtol=0, atol=2e-5
    )
