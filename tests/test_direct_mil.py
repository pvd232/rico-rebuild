"""Test Direct MIL retrieval, memory, and train/inference unification."""

from __future__ import annotations

import numpy as np
import torch

from rico.domain.direct_mil import (
    DONOR_TEMPERATURE,
    DirectMILStudent,
    coefficient_readout,
    coefficient_teacher_embedding,
    direct_mil_logits,
    fit_standardize,
    ridge_whiten_teacher_smooth,
)


def test_direct_mil_logits_match_selected_formula() -> None:
    query = torch.tensor([[3.0, 4.0]], dtype=torch.float32)
    donor = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    query_family = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    donor_family = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    logits = direct_mil_logits(
        query,
        donor,
        query_family,
        donor_family,
        family_weight=12.0,
    )
    expected = (
        torch.nn.functional.normalize(query, dim=1)
        @ torch.nn.functional.normalize(donor, dim=1).T
    ) / DONOR_TEMPERATURE + 12.0 * (
        torch.nn.functional.normalize(query_family, dim=1)
        @ torch.nn.functional.normalize(donor_family, dim=1).T
    )
    torch.testing.assert_close(logits, expected)


def test_family64_standardization_uses_fit_only() -> None:
    fit = np.asarray([[0.0, 10.0], [2.0, 14.0], [4.0, 18.0]], dtype=np.float32)
    hold = np.asarray([[100.0, -100.0]], dtype=np.float32)
    standardized_fit = fit_standardize(fit, fit)
    standardized_hold = fit_standardize(fit, hold)
    np.testing.assert_allclose(standardized_fit.mean(axis=0), 0.0, atol=1.0e-6)
    np.testing.assert_allclose(standardized_fit.std(axis=0), 1.0, atol=1.0e-6)
    assert np.abs(standardized_hold).max() > 10.0


def test_coefficient_readout_backpropagates_through_exact_logits() -> None:
    torch.manual_seed(4)
    student = DirectMILStudent(6, hidden_dim=8, latent_dim=4)
    values = torch.randn(3, 6, requires_grad=True)
    identity = student(values)
    teacher = torch.randn(5, 4)
    query_family = torch.randn(3, 2)
    donor_family = torch.randn(5, 2)
    memory = torch.randn(5, 3)
    logits = direct_mil_logits(
        identity,
        teacher,
        query_family,
        donor_family,
        family_weight=12.0,
    )
    prediction = coefficient_readout(logits, memory)
    prediction.square().mean().backward()
    assert values.grad is not None
    assert torch.isfinite(values.grad).all()


def test_ridge_whiten_teacher_smooth_is_deterministic() -> None:
    rng = np.random.default_rng(9)
    coefficients = rng.normal(size=(12, 5)).astype(np.float32)
    teacher = rng.normal(size=(12, 4)).astype(np.float32)
    first = ridge_whiten_teacher_smooth(coefficients, teacher)
    second = ridge_whiten_teacher_smooth(coefficients, teacher)
    np.testing.assert_array_equal(first, second)
    assert first.shape == coefficients.shape


def test_fit_self_donor_mask_removes_diagonal() -> None:
    identity = torch.eye(3, dtype=torch.float32)
    family = torch.eye(3, dtype=torch.float32)
    logits = direct_mil_logits(
        identity,
        identity,
        family,
        family,
        family_weight=12.0,
        self_donor_index=torch.arange(3),
    )
    assert torch.isneginf(torch.diagonal(logits)).all()


def test_live_coefficient_teacher_embedding_is_deterministic_and_normalized() -> None:
    rng = np.random.default_rng(17)
    coefficients = rng.normal(size=(40, 18)).astype(np.float32)
    first = coefficient_teacher_embedding(coefficients, dimensions=12)
    second = coefficient_teacher_embedding(coefficients, dimensions=12)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(
        np.linalg.norm(first, axis=1),
        np.ones(first.shape[0], dtype=np.float32),
        atol=1.0e-5,
    )
    assert first.shape == (40, 12)
