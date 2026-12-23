"""Reconstruct the paper branch's graph comparison from per-perturbation scores."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np


def summarize() -> dict:
    """Pair by perturbation, averaging each model's three scores within a row.

    The percentile intervals describe variation over the sampled perturbations
    conditional on these fits. They do not include hyperparameter search or
    uncertainty across datasets.
    """
    path = Path(__file__).parent / "archives/graph.zip"
    with zipfile.ZipFile(path) as z:
        lock = json.loads(z.read("graph/lock.json"))
        reference = json.loads(z.read("graph/hold.json"))
        report = {}
        for split, n in (("tune", 82), ("hold", 272)):
            a = np.load(io.BytesIO(z.read(f"graph/{split}.npz")))
            assert len(set(a["perts"])) == n
            means = lock["means"] if split == "tune" else reference
            values = {
                key: np.stack([a[f"{key}_{s}"] for s in range(123464, 123467)])
                for key in means
            }
            ix = np.random.default_rng(1221).integers(0, n, (20000, n))
            table = {}
            for key, v in values.items():
                assert v.shape == (3, n) and abs(v.mean() - means[key]) < 1e-12
                baseline = "control" if key == "control_noise" else "joint"
                difference = (v - values[baseline]).mean(0)
                table[key] = dict(
                    mean=float(v.mean()),
                    seeds=v.mean(1).tolist(),
                    reference=baseline,
                    delta=float(difference.mean()),
                    interval=np.quantile(
                        difference[ix].mean(1), [0.025, 0.975]
                    ).tolist(),
                    wins=int((difference > 0).sum()),
                )
            report[split] = table
    return dict(selected=lock["selected"], reliability=lock["reliability"], **report)


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2, allow_nan=False))
