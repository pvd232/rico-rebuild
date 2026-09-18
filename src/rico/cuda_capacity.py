"""Reject CUDA work that exceeds its declared full-residency budget."""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Covers the reviewed 257,507 x 5,000 response tensor, retained
# 246,931 x 5,000 residual tensor, and perturbation-local transport workspace.
REPLAY_REQUIRED_BYTES = 16_000_000_000
REPLAY_RESERVE_BYTES = 4_000_000_000
HOPFIELD_RESERVE_BYTES = 2_000_000_000


class CudaCapacityError(RuntimeError):
    """Raised before CUDA allocation when the declared workload cannot fit."""


@dataclass(frozen=True)
class CudaCapacityCheck:
    operation: str
    device: str
    free_bytes: int
    total_bytes: int
    workload_bytes: int
    reserve_bytes: int

    @property
    def required_bytes(self) -> int:
        return self.workload_bytes + self.reserve_bytes

    @property
    def ready(self) -> bool:
        return self.free_bytes >= self.required_bytes

    def as_dict(self) -> dict[str, int | str | bool]:
        return {
            "operation": self.operation,
            "device": self.device,
            "free_bytes": self.free_bytes,
            "total_bytes": self.total_bytes,
            "workload_bytes": self.workload_bytes,
            "reserve_bytes": self.reserve_bytes,
            "required_bytes": self.required_bytes,
            "ready": self.ready,
        }


def evaluate_cuda_capacity(
    *,
    operation: str,
    device: str,
    free_bytes: int,
    total_bytes: int,
    workload_bytes: int,
    reserve_bytes: int,
) -> CudaCapacityCheck:
    """Evaluate one declared workload against observed device capacity."""
    if min(free_bytes, total_bytes, workload_bytes, reserve_bytes) < 0:
        raise ValueError("CUDA capacity values must be nonnegative")
    if free_bytes > total_bytes:
        raise ValueError("free CUDA memory cannot exceed total memory")
    return CudaCapacityCheck(
        operation=operation,
        device=device,
        free_bytes=free_bytes,
        total_bytes=total_bytes,
        workload_bytes=workload_bytes,
        reserve_bytes=reserve_bytes,
    )


def require_cuda_capacity(
    device: torch.device,
    *,
    operation: str,
    workload_bytes: int,
    reserve_bytes: int,
) -> CudaCapacityCheck:
    """Inspect one CUDA device and reject an oversized resident workload."""
    if device.type != "cuda":
        raise ValueError("CUDA capacity checks require a CUDA device")
    if not torch.cuda.is_available():
        raise CudaCapacityError(f"{operation} requires an available CUDA device")
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    check = evaluate_cuda_capacity(
        operation=operation,
        device=str(device),
        free_bytes=int(free_bytes),
        total_bytes=int(total_bytes),
        workload_bytes=workload_bytes,
        reserve_bytes=reserve_bytes,
    )
    if not check.ready:
        raise CudaCapacityError(
            f"{operation} requires {check.required_bytes:,} free CUDA bytes "
            f"({check.workload_bytes:,} workload + {check.reserve_bytes:,} reserve); "
            f"{check.free_bytes:,} of {check.total_bytes:,} bytes are free on "
            f"{check.device}"
        )
    return check


def require_replay_cuda_capacity(device: torch.device) -> CudaCapacityCheck:
    """Apply the reviewed full-replay admission floor before execution."""
    return require_cuda_capacity(
        device,
        operation="K562 source replay",
        workload_bytes=REPLAY_REQUIRED_BYTES,
        reserve_bytes=REPLAY_RESERVE_BYTES,
    )
