"""Serialization and reproducible initialization for shared-program models."""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import torch

from rico.files import FileSource, open_binary
from rico.hashing import sha256_stream


def file_sha256(path: FileSource) -> str:
    """Hash the exact file bytes used by the prepared-input manifest."""
    with open_binary(path) as stream:
        return sha256_stream(stream)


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


def load_tensor_file(
    source: FileSource,
    *,
    device: str,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load a tensor archive on the requested device.

    When the prepared-input manifest pins a digest, check the stream before
    deserializing it. Rewind that same stream so the check and the load refer
    to the same open file. PyTorch requires a seekable stream for its ZIP format.
    """
    with open_binary(source) as stream:
        if expected_sha256 is not None:
            if sha256_stream(stream) != expected_sha256:
                raise ValueError("Prepared input hash mismatch")
            stream.seek(0)
        payload = torch.load(stream, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or not all(
        isinstance(key, str) for key in payload
    ):
        raise ValueError("Expected a tensor archive with named fields")
    return payload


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


def save_tune_checkpoint(
    checkpoint: dict[str, object],
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    model_path: Path,
    predictions_path: Path,
    manifest_sha256: str,
    axes: tuple[list[str], list[str]] | None = None,
) -> None:
    """Save the MIL weights and TUNE profiles from the same selected epoch.

    The VIPER stage supplies the perturbation and gene names for the rows and
    columns of both matrices. The standalone TxPert runner keeps the original
    two-array archive consumed by its evaluation script.
    """
    if prediction.ndim != 2 or prediction.shape != target.shape:
        raise ValueError("TUNE predictions and targets must share both axes")
    if axes is not None and prediction.shape != (len(axes[0]), len(axes[1])):
        raise ValueError("TUNE labels must match the perturbation and gene axes")
    predicted = prediction.detach().cpu().numpy()
    measured = target.detach().cpu().numpy()
    save_tensor_file(
        model_path, dict(checkpoint, input_manifest_sha256=manifest_sha256)
    )
    if axes is None:
        np.savez(predictions_path, prediction=predicted, target=measured)
    else:
        perturbations, genes = axes
        np.savez_compressed(
            predictions_path,
            prediction=predicted,
            target=measured,
            perts=np.asarray(perturbations),
            genes=np.asarray(genes),
            split="tune",
        )


def json_dumps(value: object, *, indent: int | None = None) -> str:
    return json.dumps(
        value,
        default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        indent=indent,
    )
