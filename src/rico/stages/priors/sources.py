"""Restore provider bytes that cannot be reacquired with a public GET request."""

from __future__ import annotations

import hashlib
import shutil

from rico.config import PriorSourceRestoreConfig
from viper.stages import build


@build(config=PriorSourceRestoreConfig)
def restore_prior_source(context) -> None:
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
