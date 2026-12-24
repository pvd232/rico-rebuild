from __future__ import annotations

import torch

from rico.experiments.txpert_adapter import fit_alignment, fit_pca, fit_standardize


def test_adapter_preparation_is_fit_only() -> None:
    rng = torch.Generator().manual_seed(1)
    x = torch.randn(40, 12, generator=rng)
    y = torch.randn(40, 5, generator=rng)
    a, variance = fit_pca(x, 30, 8)
    changed = x.clone()
    changed[30:] += 100
    b, changed_variance = fit_pca(changed, 30, 8)
    torch.testing.assert_close(a[:30], b[:30], rtol=0, atol=0)
    assert variance == changed_variance
    a, b = fit_standardize(a, 30), fit_standardize(b, 30)
    torch.testing.assert_close(a[:30], b[:30], rtol=0, atol=0)
    changed_y = y.clone()
    changed_y[30:] -= 100
    w, bias = fit_alignment(a, y, 30)
    w2, bias2 = fit_alignment(b, changed_y, 30)
    torch.testing.assert_close(w, w2, rtol=0, atol=0)
    torch.testing.assert_close(bias, bias2, rtol=0, atol=0)
    assert w.shape == (5, 8)
