"""Check the v2 Family64 initialization against an independent primal solve."""

import torch
from torch.nn.functional import normalize

from .family_init import ridge


def test_family_ridge() -> None:
    g = torch.Generator().manual_seed(20261222)
    x = torch.randn(60, 34, generator=g, dtype=torch.float64)
    x = x - x.mean(0)
    x[:, 7] = 0
    m = torch.randn(60, 19, generator=g)
    rng = torch.get_rng_state()
    actual = ridge(x, m, 8)
    assert torch.equal(rng, torch.get_rng_state())
    assert not actual[7].count_nonzero()
    b = (m - m.mean(0)).double()
    values, vectors = torch.linalg.eigh(b.T @ b)
    p = vectors[:, -8:].flip(1) / values[-8:].flip(0).sqrt()
    p *= p.gather(0, p.abs().argmax(0, keepdim=True)).sign()
    y = (b.float() @ p.float()).double()
    a = x * x.shape[1] ** 0.5
    w = torch.linalg.solve(
        a.T @ a + 100000 * torch.eye(a.shape[1]), a.T @ (y - y.mean(0))
    )
    expected = (a @ w) / (a @ w).std(0, unbiased=False)
    torch.testing.assert_close(x @ actual, expected, rtol=0, atol=2e-6)
    unit = normalize(x @ actual, dim=1)
    tiled = normalize(x @ actual.repeat(1, 4), dim=1)
    torch.testing.assert_close(unit @ unit.T, tiled @ tiled.T)
