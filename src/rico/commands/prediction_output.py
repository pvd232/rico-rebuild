"""Keep prediction files local until a regional workspace is handed off."""

import hashlib
import os
import re
from pathlib import Path

import numpy as np
from viper.storage import ArtifactStore, load_storage_settings


def write_prediction(
    root: Path | None,
    output: Path,
    *,
    prediction: np.ndarray,
    perts: np.ndarray,
    genes: np.ndarray,
    split: str | np.ndarray,
    checkpoint_sha256: str | np.ndarray,
) -> Path:
    """Register only the newly written, label-free NPZ in a bound VP workspace."""
    bucket = os.environ.get("VIPER_STAGING_BUCKET")
    if bucket:
        settings = load_storage_settings(root)
        repo = settings.repository
        if (
            not re.fullmatch(r"vp-stage-[0-9a-f]{32}", bucket)
            or settings.destination == "local"
            or repo is None
            or repo.provider != "gcs"
            or repo.bucket != bucket
        ):
            raise ValueError(
                "VIPER_STAGING_BUCKET does not match the regional workspace"
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x+b" if bucket else "xb") as stream:
        np.savez_compressed(
            stream,
            prediction=prediction,
            perts=perts,
            genes=genes,
            split=split,
            checkpoint_sha256=checkpoint_sha256,
        )
        if bucket:
            # Read this exact file descriptor, never a user-selected path or directory.
            stream.seek(0)
            payload = stream.read()
            name = f"predictions/{hashlib.sha256(payload).hexdigest()}.npz"
            ArtifactStore(root).write({name: payload}, destination="local")
    return output
