from __future__ import annotations

import torch
import torch.nn.functional as functional

from rico.domain.hopfield.training import (
    _apply_coefficient_geometry,
    _fit_coefficient_geometry,
    centered_l2,
)


def test_centered_l2_geometry_preserves_canonical_row_centering() -> None:
    coefficients = torch.tensor([[1.0, 3.0, 5.0], [2.0, 2.0, 8.0]], dtype=torch.float32)
    geometry = _fit_coefficient_geometry(coefficients, "centered_l2")

    assert torch.allclose(
        _apply_coefficient_geometry(coefficients, geometry),
        centered_l2(coefficients),
    )


def test_zscore_geometry_matches_fit_mean_std_then_row_normalize() -> None:
    coefficients = torch.tensor(
        [[1.0, 3.0, 5.0], [2.0, 2.0, 8.0], [4.0, 1.0, 11.0]],
        dtype=torch.float32,
    )
    held_out = torch.tensor([[3.0, 5.0, 6.0]], dtype=torch.float32)
    geometry = _fit_coefficient_geometry(coefficients, "zscore")

    mean = coefficients.mean(dim=0, keepdim=True)
    std = coefficients.std(dim=0, correction=0, keepdim=True).clamp_min(1.0e-6)
    expected = functional.normalize((held_out - mean) / std, dim=1)

    assert torch.allclose(_apply_coefficient_geometry(held_out, geometry), expected)
