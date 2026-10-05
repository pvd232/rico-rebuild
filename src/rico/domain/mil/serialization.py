"""Serialization and reproducible initialization for shared-program models."""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
from collections.abc import Iterable
from pathlib import Path
from typing import TypeAlias

import numpy as np
import torch

TensorData: TypeAlias = (
    torch.Tensor
    | None
    | bool
    | int
    | float
    | str
    | bytes
    | list["TensorData"]
    | tuple["TensorData", ...]
    | dict[str | int, "TensorData"]
)


def seed_all(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def state_sha256(items: Iterable[tuple[str, torch.Tensor]]) -> str:
    h = hashlib.sha256()
    for name, value in sorted(items):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def tensor_tree(value: object) -> TensorData:
    """Serialize data only: no executable class instances or NumPy pickle objects."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous().clone()
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "US":
            return value.tolist()
        if value.dtype.kind == "O":
            raise TypeError("Object arrays are not a prepared-input representation")
        return torch.from_numpy(np.ascontiguousarray(value)).clone()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {
            k: tensor_tree(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (tuple, list)):
        return type(value)(tensor_tree(v) for v in value)
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    raise TypeError(f"Unsupported prepared-input value: {type(value).__name__}")


def save_tensor_file(path: str | Path, payload: object) -> None:
    buffer = io.BytesIO()
    torch.save(tensor_tree(payload), buffer)
    Path(path).write_bytes(buffer.getvalue())


def json_dumps(value: object, *, indent: int | None = None) -> str:
    return json.dumps(
        value,
        default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        indent=indent,
    )
