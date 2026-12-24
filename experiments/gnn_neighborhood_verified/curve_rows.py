"""Recover per-perturbation TUNE scores from archived scheduled predictions."""

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np


def unit(x: np.ndarray) -> np.ndarray:
    """Normalize gene profiles for an unweighted mean of Pearson correlations."""
    y = x.astype(np.float64)
    y -= y.mean(1, keepdims=True)
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def extract(root: Path, truth: Path) -> None:
    """Use receipt-checked arrays only; skip archives still being collected."""
    with np.load(truth) as ref:
        target = unit(ref["historical"])
    for folder in sorted(root.iterdir()):
        data = folder / "b_123464"
        if not (data / "epochs.jsonl").is_file():
            continue
        archive = folder / "retained.tar"
        if archive.exists() and not (folder / "ready").is_file():
            continue
        if archive.exists():
            with tarfile.open(archive) as tar:
                for member in tar:
                    name = Path(member.name).name
                    if not name.startswith("epoch") or not name.endswith(".npz"):
                        continue
                    handle = tar.extractfile(member)
                    assert handle is not None
                    emit(folder.name, name, handle.read(), target)
        elif (data / "receipt.sha").exists():
            hashes = {
                n: h
                for h, n in map(
                    str.split, (data / "receipt.sha").read_text().splitlines()
                )
            }
            for path in sorted(data.glob("epoch*.npz")):
                raw = path.read_bytes()
                assert hashlib.sha256(raw).hexdigest() == hashes[path.name]
                emit(folder.name, path.name, raw, target)


def emit(key: str, name: str, raw: bytes, target: np.ndarray) -> None:
    """Keep only row scores and the original prediction hash for verification."""
    with np.load(io.BytesIO(raw)) as z:
        values = (unit(z["adjusted"]) * target).sum(1)
    print(
        json.dumps(
            [key, name, hashlib.sha256(raw).hexdigest(), values.tolist()],
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
