"""Compare the frozen query intervention to matched original predictions."""

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

KEYS = ("zero", "mlp", "gnn", "shuffled")
TARGETS = {
    "tune": "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",
    "hold": "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8",
}


def corr(x: NDArray[Any], y: NDArray[Any]) -> NDArray[np.float64]:
    a = x.astype(np.float64) - x.mean(1, keepdims=True, dtype=np.float64)
    b = y.astype(np.float64) - y.mean(1, keepdims=True, dtype=np.float64)
    return (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)


def main(root: Path) -> None:
    parent = root.parent
    maskfile = parent / "stringmask-1221-2206/availability.npz"
    assert (
        hashlib.sha256(maskfile.read_bytes()).hexdigest()
        == "ff6c1db3f024c9b7b5b0455f46ad739b3f36781090688a9f796d2a37b6d92ea9"
    )
    missing = ~np.load(maskfile)["string"]
    results: dict[str, Any] = {}
    meta = json.loads((root / "checkpoints.json").read_text())
    for split, digest in TARGETS.items():
        ref = parent / f"string112-1221-2106/refs/{split}.npz"
        assert hashlib.sha256(ref.read_bytes()).hexdigest() == digest
        truth = np.load(ref)
        select = missing[1703:1785] if split == "tune" else missing[1785:]
        names = truth["perts"][select].tolist()
        y = truth["historical"][select]
        assert len(names) == (2 if split == "tune" else 5)
        by_seed = []
        for seed in (123464, 123465, 123466):
            r = np.load(root / f"reco/response_{seed}.npz")
            assert r[split + "_names"].tolist() == names
            raw = (root / f"results/dual_{seed}/metrics.tar").read_bytes()
            assert (
                hashlib.sha256(raw).hexdigest()
                == meta[f"dual_{seed}"]["sha256"]["metrics.tar"]
            )
            with tarfile.open(fileobj=io.BytesIO(raw)) as t:
                f = t.extractfile("predictions.npz")
                assert f is not None
                original = np.load(io.BytesIO(f.read()))[split][select]
            np.testing.assert_array_equal(r[split], original)
            by_seed.append(
                [corr(r[split if k == "zero" else split + "_" + k], y) for k in KEYS]
            )
        values = np.array(by_seed)
        results[split] = dict(
            names=names,
            mean=dict(zip(KEYS, values.mean((0, 2)).tolist(), strict=True)),
            per_gene={
                n: dict(zip(KEYS, v.tolist(), strict=True))
                for n, v in zip(names, values.mean(0).T, strict=True)
            },
            seed_by_arm_by_gene=values.tolist(),
        )
    (root / "reco/probe.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )
    print(json.dumps({s: v["mean"] for s, v in results.items()}))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
