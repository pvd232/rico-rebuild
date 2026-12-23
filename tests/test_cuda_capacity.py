"""Focused admission tests for full-residency CUDA execution."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from rico.cuda_capacity import (
    CudaCapacityError,
    evaluate_cuda_capacity,
    require_cuda_capacity,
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


def test_cuda_admission_fails_before_oversized_workload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", Mock(return_value=(99, 120)))

    with pytest.raises(CudaCapacityError, match="requires 100 free CUDA bytes"):
        require_cuda_capacity(
            torch.device("cuda"),
            operation="test",
            workload_bytes=70,
            reserve_bytes=30,
        )
