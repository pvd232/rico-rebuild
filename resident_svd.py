"""CUDA Jacobi SVD with a device-side solver-status check."""

import ctypes as ct
import sys
from pathlib import Path
from types import TracebackType

import torch
from torch import Tensor

Pointer = ct.c_void_p
Integer = ct.c_int


class ResidentSVD:
    """Run cuSOLVER's reduced SVD on the current PyTorch CUDA stream."""

    def __init__(self) -> None:
        cuda = Path(sys.prefix) / "lib/python3.13/site-packages/nvidia/cu13/lib"
        self.lib = ct.CDLL(str(cuda / "libcusolver.so.12"))
        self.handle = Pointer()
        self.options = Pointer()

    @staticmethod
    def require(status: int) -> None:
        if status:
            raise RuntimeError(f"cuSOLVER API status {status}")

    def __enter__(self) -> "ResidentSVD":
        self.require(self.lib.cusolverDnCreate(ct.byref(self.handle)))
        try:
            self.require(self.lib.cusolverDnCreateGesvdjInfo(ct.byref(self.options)))
        except Exception:
            self.lib.cusolverDnDestroy(self.handle)
            raise
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.lib.cusolverDnDestroyGesvdjInfo(self.options)
        self.lib.cusolverDnDestroy(self.handle)

    def __call__(self, a: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if a.device.type != "cuda" or a.dtype != torch.float64 or a.ndim != 2:
            raise ValueError("The solver takes a CUDA float64 matrix")
        swapped = a.shape[0] < a.shape[1]
        matrix = a.T if swapped else a
        rows, cols = matrix.shape
        column_major = matrix.T.contiguous().T.clone()
        left = torch.empty_strided((rows, cols), (1, rows), device=a.device, dtype=a.dtype)
        right = torch.empty_strided((cols, cols), (1, cols), device=a.device, dtype=a.dtype)
        values = a.new_empty(cols)
        size = Integer()
        stream = torch.cuda.current_stream(a.device)
        self.require(self.lib.cusolverDnSetStream(self.handle, Pointer(stream.cuda_stream)))
        arguments = (
            self.handle, 1, 1, rows, cols, Pointer(column_major.data_ptr()), rows,
            Pointer(values.data_ptr()), Pointer(left.data_ptr()), rows, Pointer(right.data_ptr()), cols,
        )
        self.require(self.lib.cusolverDnDgesvdj_bufferSize(*arguments, ct.byref(size), self.options))
        workspace = a.new_empty(size.value)
        status = torch.empty((), device=a.device, dtype=torch.int32)
        self.require(self.lib.cusolverDnDgesvdj(
            *arguments, Pointer(workspace.data_ptr()), size.value, Pointer(status.data_ptr()), self.options,
        ))
        torch.ops.aten._assert_async.msg(status == 0, "Device SVD failed to converge")
        if swapped:
            return right, values, left.T
        return left, values, right.T
