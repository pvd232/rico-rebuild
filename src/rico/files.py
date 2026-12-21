"""Read declared files and publish complete local artifacts."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import BinaryIO, Protocol, cast

import numpy as np


class BinaryInput(Protocol):
    """A declared artifact exposes a scoped stream without exposing its storage path."""

    def open(self) -> AbstractContextManager[BinaryIO]: ...

    def read_bytes(self) -> bytes: ...


type FileSource = str | Path | BinaryInput


def open_binary(source: FileSource) -> AbstractContextManager[BinaryIO]:
    """Open a local file or VIPER input for the lifetime of a single read.

    A local path defaults to text mode. VIPER supplies a binary stream and
    verifies the artifact within the scope of its own context manager.
    """
    if isinstance(source, (str, Path)):
        return Path(source).open("rb")
    return source.open()


class _NpzWriter(Protocol):
    """Describe NumPy's file-object archive writer despite its narrower stub."""

    def __call__(self, file: BinaryIO, /, **arrays: np.ndarray) -> None: ...


@contextmanager
def atomic_output(destination: Path) -> Iterator[Path]:
    """Yield a temporary sibling and replace the destination only on success."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        yield temporary
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_bytes_atomic(destination: Path, payload: bytes) -> None:
    """Atomically replace one file with the supplied bytes."""
    with atomic_output(destination) as temporary:
        temporary.write_bytes(payload)


def write_npz_compressed_atomic(
    destination: Path,
    arrays: Mapping[str, np.ndarray],
) -> None:
    """Atomically publish one compressed NumPy archive."""
    writer = cast(_NpzWriter, np.savez_compressed)
    with atomic_output(destination) as temporary:
        with temporary.open("wb") as stream:
            writer(stream, **arrays)


def write_json_atomic(destination: Path, value: object) -> None:
    """Replace a JSON document only after its complete UTF-8 encoding succeeds."""
    write_bytes_atomic(destination, (json.dumps(value, indent=2) + "\n").encode())
