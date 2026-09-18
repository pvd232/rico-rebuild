"""Restore provider bytes that cannot be reacquired with a public GET request."""

from __future__ import annotations

import gzip
import shutil

from viper.stages import StageContext, build

from rico.config import GzipDecompressionConfig, PriorSourceRestoreConfig
from rico.files import atomic_output
from rico.hashing import sha256_file, write_hashed_chunks


@build(config=PriorSourceRestoreConfig)
def restore_prior_source(context: StageContext[PriorSourceRestoreConfig]) -> None:
    """Verify retained bytes before atomically publishing a primitive-source file."""
    source = context.inputs["retained_source"]
    observed_bytes = source.stat().st_size
    observed_sha256 = sha256_file(source)
    if observed_bytes != context.config.expected_bytes:
        raise ValueError(
            f"{context.config.source_id} byte count changed: "
            f"{observed_bytes} != {context.config.expected_bytes}"
        )
    if observed_sha256 != context.config.expected_sha256:
        raise ValueError(
            f"{context.config.source_id} SHA-256 changed: "
            f"{observed_sha256} != {context.config.expected_sha256}"
        )

    destination = context.outputs["source"]
    with atomic_output(destination) as temporary:
        shutil.copyfile(source, temporary)


@build(config=GzipDecompressionConfig)
def decompress_gzip_source(context: StageContext[GzipDecompressionConfig]) -> None:
    """Expand one verified gzip body and atomically publish its reviewed bytes."""
    source = context.inputs["compressed_source"]
    destination = context.outputs["decompressed_source"]
    with atomic_output(destination) as temporary:
        with gzip.open(source, "rb") as compressed, temporary.open("wb") as output:
            observed_bytes, observed_sha256 = write_hashed_chunks(
                iter(lambda: compressed.read(8 * 1024 * 1024), b""),
                output,
            )
        if observed_bytes != context.config.expected_bytes:
            raise ValueError(
                f"decompressed byte count changed: "
                f"{observed_bytes} != {context.config.expected_bytes}"
            )
        if observed_sha256 != context.config.expected_sha256:
            raise ValueError(
                f"decompressed SHA-256 changed: "
                f"{observed_sha256} != {context.config.expected_sha256}"
            )
