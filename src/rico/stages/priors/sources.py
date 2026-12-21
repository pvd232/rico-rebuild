"""Restore provider bytes that cannot be reacquired with a public GET request."""

from __future__ import annotations

import gzip
from functools import partial

from viper.stages import StageContext, build

from rico.config import GzipDecompressionConfig, PriorSourceRestoreConfig
from rico.files import atomic_output
from rico.hashing import write_hashed_chunks


@build(config=PriorSourceRestoreConfig)
def restore_prior_source(context: StageContext[PriorSourceRestoreConfig]) -> None:
    """Verify retained bytes before atomically publishing a primitive-source file."""
    source = context.input_file("retained_source")
    with atomic_output(context.outputs["source"]) as temporary:
        with source.open() as stream, temporary.open("wb") as output:
            observed_bytes, observed_sha256 = write_hashed_chunks(
                iter(partial(stream.read, 8 * 1024 * 1024), b""), output
            )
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


@build(config=GzipDecompressionConfig)
def decompress_gzip_source(context: StageContext[GzipDecompressionConfig]) -> None:
    """Expand one verified gzip body and atomically publish its reviewed bytes."""
    source = context.input_file("compressed_source")
    destination = context.outputs["decompressed_source"]
    with atomic_output(destination) as temporary:
        with (
            source.open() as stream,
            gzip.open(stream, "rb") as compressed,
            temporary.open("wb") as output,
        ):
            observed_bytes, observed_sha256 = write_hashed_chunks(
                iter(partial(compressed.read, 8 * 1024 * 1024), b""),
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
