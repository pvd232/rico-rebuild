"""Focused admission tests for full-residency CUDA execution."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rico.cuda_capacity import (
    CudaCapacityError,
    evaluate_cuda_capacity,
    require_cuda_capacity,
)
from rico.domain.hopfield import (
    HopfieldArrays,
    HopfieldEncoder,
    HopfieldTrainingConfig,
    hopfield_training_workload_bytes,
    resolve_device,
)


def test_capacity_requires_workload_and_reserve_to_fit() -> None:
    check = evaluate_cuda_capacity(
        operation="test",
        device="cuda:0",
        free_bytes=100,
        total_bytes=120,
        workload_bytes=70,
        reserve_bytes=30,
    )

    assert check.ready
    assert check.required_bytes == 100
    assert check.as_dict()["ready"] is True


def test_capacity_rejects_inconsistent_device_observation() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        evaluate_cuda_capacity(
            operation="test",
            device="cuda:0",
            free_bytes=121,
            total_bytes=120,
            workload_bytes=70,
            reserve_bytes=30,
        )


def _arrays(rows: int, feature_width: int, coefficient_width: int) -> HopfieldArrays:
    split_rows = {"fit": rows, "tune": rows // 2, "hold": rows // 3}
    feature = {
        split: np.zeros((count, feature_width), dtype=np.float32)
        for split, count in split_rows.items()
    }
    coefficient = {
        split: np.zeros((count, coefficient_width), dtype=np.float32)
        for split, count in split_rows.items()
    }
    matched_delta = {
        split: np.zeros((count, 5), dtype=np.float32)
        for split, count in split_rows.items()
    }
    perturbations = {
        split: np.asarray([f"{split}_{index}" for index in range(count)])
        for split, count in split_rows.items()
    }
    return HopfieldArrays(
        feature=feature,
        coefficient=coefficient,
        matched_delta=matched_delta,
        gene_shift=matched_delta,
        perturbations=perturbations,
        genes=np.asarray([f"gene_{index}" for index in range(5)]),
        response_decoder=np.zeros((coefficient_width, 5), dtype=np.float32),
        response_rotation=np.eye(coefficient_width, dtype=np.float32),
        bundle_digest="0" * 64,
        response_target_bundle_id="bundle",
        source_digests={},
    )


def test_hopfield_budget_grows_with_full_batch_row_count() -> None:
    model = HopfieldEncoder(in_dim=6, hidden_dim=8, latent_dim=4)
    config = HopfieldTrainingConfig(device="cuda")

    small = hopfield_training_workload_bytes(model, _arrays(8, 6, 4), config)
    large = hopfield_training_workload_bytes(model, _arrays(16, 6, 4), config)

    assert large > small


def test_cuda_admission_fails_before_oversized_workload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (99, 120))

    with pytest.raises(CudaCapacityError, match="requires 100 free CUDA bytes"):
        require_cuda_capacity(
            torch.device("cuda"),
            operation="test",
            workload_bytes=70,
            reserve_bytes=30,
        )


def test_resolve_device_accepts_available_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert resolve_device("mps") == torch.device("mps")
