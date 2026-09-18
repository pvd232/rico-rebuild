from typing import Any, cast

import numpy as np
import torch

from rico.config import (
    MatchedControlTransportConfig,
    ResponseCoordinateConfig,
    ResponseProgramBankConfig,
)
from rico.domain.k562.control_programs import _root_mean_square_error
from rico.domain.k562.response40 import _components, _mapper, _signed_channels
from rico.domain.k562.response_coordinates import _CoordinateInputs, _fit_coordinates
from rico.domain.k562.response_programs import _fit_response_programs
from rico.domain.k562.transport_residuals import _sinkhorn_plan
from rico.solvers.nnls import prepare_dense_nnls, solve_dense_nnls_tensor


def test_control_rmse_identity_matches_direct_reconstruction() -> None:
    generator = torch.Generator().manual_seed(7)
    values = torch.rand((9, 11), generator=generator)
    usages = torch.rand((3, 9, 4), generator=generator)
    programs = torch.rand((3, 4, 11), generator=generator)

    expected = torch.sqrt(
        (values.unsqueeze(0) - usages @ programs).square().sum(dim=(1, 2))
        / values.numel()
    )

    torch.testing.assert_close(
        _root_mean_square_error(values, usages, programs),
        expected,
        rtol=2.0e-5,
        atol=2.0e-6,
    )


def test_tensor_nnls_retains_device_and_fixed_iteration_count() -> None:
    basis = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    expression = torch.tensor([[1.0, 2.0, 1.5], [0.5, 0.25, 0.375]])
    kernel = prepare_dense_nnls(basis, device="cpu")

    result = solve_dense_nnls_tensor(
        expression,
        kernel,
        max_iterations=25,
        tolerance=1.0e-5,
    )

    assert result.coefficients.device == expression.device
    assert result.reconstruction_rmse.device == expression.device
    assert result.completed_iterations == 25
    assert torch.isfinite(result.coefficients).all()
    assert torch.all(result.coefficients >= 0.0)


def test_response_program_fit_uses_signed_codes_and_one_input_transfer() -> None:
    residuals = np.random.default_rng(11).normal(size=(18, 12)).astype(np.float32)
    fit = _fit_response_programs(
        residuals,
        ResponseProgramBankConfig(
            expected_gene_count=12,
            component_count=5,
            coefficient_threshold=0.15,
            dictionary_ridge=1.0e-3,
        ),
        device="cpu",
    )

    assert fit.programs.shape == (12, 5)
    assert fit.coefficients.shape == (18, 5)
    assert np.any(fit.coefficients < 0.0)
    assert np.any(fit.coefficients > 0.0)
    assert fit.input_transfer_count == 1


def test_hard_response_blocks_consume_rotated_poles() -> None:
    coefficients = np.asarray([[1.0, -2.0]], dtype=np.float32)
    rotation = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    hard_mapper = _mapper(np.asarray([0, 1, 2, 3]), 4)

    observed = _components(
        coefficients,
        rotation,
        hard_mapper,
        hard_mapper,
        hard_mapper,
    )["hard16"]
    expected = _signed_channels(coefficients @ rotation)
    expected /= expected.sum(axis=1, keepdims=True)

    np.testing.assert_allclose(observed, expected)


def test_sinkhorn_uses_historical_normalized_initial_scalings() -> None:
    cost = torch.tensor([[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]])
    treated_mass = torch.full((2,), 0.5)
    control_mass = torch.full((3,), 1.0 / 3.0)
    config = MatchedControlTransportConfig(iterations=3)

    observed = _sinkhorn_plan(cost, treated_mass, control_mass, config)
    relaxation = config.marginal_relaxation / (
        config.marginal_relaxation + config.epsilon
    )
    kernel = torch.exp(-cost * config.cost_scale / config.epsilon).clamp_min(1.0e-30)
    treated_scaling = torch.ones_like(treated_mass) / treated_mass.numel()
    control_scaling = torch.ones_like(control_mass) / control_mass.numel()
    for _ in range(config.iterations):
        treated_scaling = torch.pow(
            treated_mass / (kernel @ control_scaling).clamp_min(1.0e-30),
            relaxation,
        )
        control_scaling = torch.pow(
            control_mass / (kernel.T @ treated_scaling).clamp_min(1.0e-30),
            relaxation,
        )
    expected = treated_scaling[:, None] * kernel * control_scaling[None, :]

    torch.testing.assert_close(observed.plan, expected)


def test_coordinates_use_persisted_decoder_and_centered_encoding_basis() -> None:
    residuals = np.random.default_rng(19).normal(size=(13, 7)).astype(np.float32)
    decoder = np.random.default_rng(23).normal(size=(7, 3)).astype(np.float32)
    inputs = _CoordinateInputs(
        cellwise_residuals=residuals,
        cell_ids=np.asarray([f"cell-{index}" for index in range(13)]),
        perturbation_labels=np.asarray(["p"] * 13),
        split_labels=np.asarray(["fit"] * 13),
        response_gene_ids=np.asarray([f"gene-{index}" for index in range(7)]),
        response_programs=decoder,
        residual_metadata=cast(Any, None),
        program_metadata=cast(Any, None),
    )
    config = ResponseCoordinateConfig(component_count=3, encoding_ridge=1.0e-3)

    fit = _fit_coordinates(inputs, config, device="cpu")

    centered = decoder - decoder.mean(axis=0, keepdims=True)
    expected_projection = centered @ np.linalg.solve(
        centered.T @ centered + np.eye(3, dtype=np.float32) * 1.0e-3,
        np.eye(3, dtype=np.float32),
    )
    np.testing.assert_allclose(
        fit.coefficients,
        residuals @ expected_projection,
        rtol=2.0e-5,
        atol=2.0e-5,
    )
    np.testing.assert_array_equal(fit.decoder, decoder)
    assert fit.input_transfer_count == 2
