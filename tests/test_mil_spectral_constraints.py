import pytest
import torch

from rico.domain.mil.spectral_constraints import (
    project_spectral_ball_,
    signed_gain_pressure,
)


def test_projection_preserves_small_modes_and_caps_composition():
    a = torch.diag(torch.tensor([3.0, 0.7, 0.2], dtype=torch.float64))
    b = torch.diag(torch.tensor([2.0, 0.9, 0.1], dtype=torch.float64))
    state = torch.random.get_rng_state().clone()
    project_spectral_ball_((a, b), 1.0)
    torch.testing.assert_close(
        a, torch.diag(torch.tensor([1.0, 0.7, 0.2], dtype=torch.float64))
    )
    torch.testing.assert_close(
        b, torch.diag(torch.tensor([1.0, 0.9, 0.1], dtype=torch.float64))
    )
    assert torch.linalg.matrix_norm(b @ a, 2) <= 1.0 + 1e-12
    assert torch.equal(state, torch.random.get_rng_state())
    before = (a.clone(), b.clone())
    project_spectral_ball_((a, b), 1.0)
    assert all(torch.equal(x, y) for x, y in zip(before, (a, b)))
    with pytest.raises(ValueError):
        project_spectral_ball_((a, b), 0.0)


def test_signed_pressure_matches_finite_difference_of_composed_gain():
    gen = torch.Generator().manual_seed(12)
    a = torch.randn(5, 5, generator=gen, dtype=torch.float64)
    b = torch.randn(5, 5, generator=gen, dtype=torch.float64)
    ga = torch.randn(5, 5, generator=gen, dtype=torch.float64)
    gb = torch.randn(5, 5, generator=gen, dtype=torch.float64)
    result = signed_gain_pressure((a, b), (ga, gb))
    eps = 1e-6
    plus = torch.linalg.matrix_norm((b - eps * gb) @ (a - eps * ga), 2).log()
    minus = torch.linalg.matrix_norm((b + eps * gb) @ (a + eps * ga), 2).log()
    assert result["combined_log_gain_descent"] == pytest.approx(
        float((plus - minus) / (2 * eps)), rel=1e-6
    )
    assert result["dominant_direction_unique"]


def test_uniform_pressure_and_unused_gradient():
    a = torch.diag(torch.tensor([2.0, 1.0], dtype=torch.float64))
    b = torch.diag(torch.tensor([3.0, 0.5], dtype=torch.float64))
    result = signed_gain_pressure((a, b), (-a, None))
    assert result["first"]["log_scale_pressure"] == pytest.approx(5.0)
    assert result["second"]["gradient_norm"] == 0.0
    assert result["combined_log_gain_descent"] == pytest.approx(1.0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_float32_repeated_boundary_projection_remains_feasible(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    generator = torch.Generator(device=device).manual_seed(4017)
    weights = tuple(
        torch.randn(64, 64, device=device, generator=generator) / 4 for _ in range(2)
    )
    for _ in range(4):
        project_spectral_ball_(weights, 1.0)
        # Independent double-precision measurement avoids a float32 SVD
        # measurement error being mistaken for an infeasible projection.
        for w in weights:
            assert float(torch.linalg.matrix_norm(w.double(), 2)) <= 1.0 + 1e-6
        assert (
            float(
                torch.linalg.matrix_norm(weights[1].double() @ weights[0].double(), 2)
            )
            <= 1.0 + 2e-6
        )
        for w in weights:
            w.add_(torch.randn(64, 64, device=device, generator=generator) * 0.001)
