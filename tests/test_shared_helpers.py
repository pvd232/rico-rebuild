"""Verify the shared hashing and atomic-publication boundaries."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from rico.files import atomic_output, write_bytes_atomic
from rico.hashing import (
    array_bytes_sha256,
    ordered_strings_sha256,
    sha256_bytes,
    sha256_file,
    typed_array_sha256,
)


def test_hash_contracts_preserve_distinct_byte_semantics(tmp_path: Path) -> None:
    """Match standard SHA-256 while separating raw and typed array identity."""
    payload = b"rico\n"
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()

    assert sha256_bytes(payload) == expected
    assert sha256_file(source, chunk_size=2) == expected
    assert (
        ordered_strings_sha256(("A", "B")) == hashlib.sha256(b'["A","B"]').hexdigest()
    )

    integers = np.asarray([1, 2], dtype=np.int32)
    floats = integers.view(np.float32)
    assert array_bytes_sha256(integers) == array_bytes_sha256(floats)
    assert typed_array_sha256(integers) != typed_array_sha256(floats)


def test_atomic_output_replaces_only_after_success(tmp_path: Path) -> None:
    """Preserve the previous artifact and remove temporary bytes on failure."""
    destination = tmp_path / "artifact.bin"
    write_bytes_atomic(destination, b"accepted")

    with pytest.raises(RuntimeError, match="failed build"):
        with atomic_output(destination) as temporary:
            temporary.write_bytes(b"partial")
            raise RuntimeError("failed build")

    assert destination.read_bytes() == b"accepted"
    assert not destination.with_suffix(".bin.tmp").exists()
