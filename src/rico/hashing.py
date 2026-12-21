"""Own the distinct SHA-256 contracts used by persisted RICO artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import BinaryIO

import numpy as np


def sha256_bytes(payload: bytes) -> str:
    """Return the SHA-256 digest of an exact byte sequence."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream one file and return the SHA-256 digest of its bytes."""
    with path.open("rb") as stream:
        return sha256_stream(stream, chunk_size=chunk_size)


def sha256_stream(stream: BinaryIO, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Hash the remaining bytes of an open stream in bounded chunks."""
    if chunk_size <= 0:
        raise ValueError("Digest chunk size must be positive")
    digest = hashlib.sha256()
    while chunk := stream.read(chunk_size):
        digest.update(chunk)
    return digest.hexdigest()


def write_hashed_chunks(
    chunks: Iterable[bytes],
    destination: BinaryIO,
) -> tuple[int, str]:
    """Write byte chunks while returning their total size and SHA-256 digest."""
    digest = hashlib.sha256()
    size = 0
    for chunk in chunks:
        if not isinstance(chunk, bytes):
            raise TypeError("hashed stream must produce bytes")
        destination.write(chunk)
        digest.update(chunk)
        size += len(chunk)
    return size, digest.hexdigest()


def ordered_strings_sha256(values: Sequence[str]) -> str:
    """Digest an ordered string axis with its canonical compact JSON encoding."""
    payload = json.dumps(tuple(values), ensure_ascii=False, separators=(",", ":"))
    return sha256_bytes(payload.encode("utf-8"))


def array_bytes_sha256(value: np.ndarray) -> str:
    """Digest only the contiguous bytes of one NumPy array."""
    return sha256_bytes(np.ascontiguousarray(value).tobytes())


def typed_array_sha256(value: np.ndarray) -> str:
    """Digest an array's dtype, shape, and contiguous bytes."""
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode())
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode())
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()
