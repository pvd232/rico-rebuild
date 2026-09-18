"""Restore provider bytes that cannot be reacquired with a public GET request."""

from __future__ import annotations

import gzip
import hashlib
import shutil

from viper.stages import StageContext, build

from rico.config import GzipDecompressionConfig, PriorSourceRestoreConfig


@build(config=PriorSourceRestoreConfig)
def restore_prior_source(context: StageContext[PriorSourceRestoreConfig]) -> None:
    """Verify retained bytes before atomically publishing a primitive-source file."""
    source = context.inputs["retained_source"]
    observed_bytes = source.stat().st_size
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    observed_sha256 = digest.hexdigest()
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
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


@build(config=GzipDecompressionConfig)
def decompress_gzip_source(context: StageContext[GzipDecompressionConfig]) -> None:
    """Expand one verified gzip body and atomically publish its reviewed bytes."""
    source = context.inputs["compressed_source"]
    destination = context.outputs["decompressed_source"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    digest = hashlib.sha256()
    observed_bytes = 0
    with gzip.open(source, "rb") as compressed, temporary.open("wb") as output:
        while chunk := compressed.read(8 * 1024 * 1024):
            if not isinstance(chunk, bytes):
                raise TypeError("gzip source must produce bytes")
            output.write(chunk)
            digest.update(chunk)
            observed_bytes += len(chunk)

    observed_sha256 = digest.hexdigest()
    if observed_bytes != context.config.expected_bytes:
        temporary.unlink(missing_ok=True)
        raise ValueError(
            f"decompressed byte count changed: "
            f"{observed_bytes} != {context.config.expected_bytes}"
        )
    if observed_sha256 != context.config.expected_sha256:
        temporary.unlink(missing_ok=True)
        raise ValueError(
            f"decompressed SHA-256 changed: "
            f"{observed_sha256} != {context.config.expected_sha256}"
        )
    temporary.replace(destination)
