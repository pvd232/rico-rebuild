"""Recompute the paired comparison from the six runs and the original score CSVs.

Use one observation per perturbation after averaging the three paired seed
differences. The conditional interval does not cover model selection uncertainty.
"""

import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).parent
SEEDS = (123464, 123465, 123466)
ARMS = ("selection", "joint")


def compare(a: np.ndarray, b: np.ndarray, draws: np.ndarray) -> dict[str, Any]:
    delta = a - b
    per_gene = delta.mean(0)
    means = per_gene[draws].mean(1)
    return dict(
        change=float(per_gene.mean()),
        interval=np.quantile(means, [0.025, 0.975]).tolist(),
        seed_changes=delta.mean(1).tolist(),
        wins=int((per_gene > 0).sum()),
        improved_in_every_seed=int((delta > 0).all(0).sum()),
    )


def collect(split: str, z: ZipFile, lock: dict[str, Any]) -> dict[str, Any]:
    previous = list(csv.DictReader((HERE / f"{split}.csv").read_text().splitlines()))
    n = {"tune": 82, "hold": 272}[split]
    arrays = np.load(BytesIO(z.read(f"paired_{split}.npz")))
    ids = arrays["perts"].tolist()
    assert len(set(ids)) == len(ids) == n
    table = {
        (int(r["seed"]), r["perturbation"]): float(r["family_selected"])
        for r in previous
    }
    assert len(table) == len(previous) == 3 * n
    values = {"reference": np.array([[table[s, g] for g in ids] for s in SEEDS])}
    for arm in ARMS:
        values[arm] = np.stack([arrays[f"{arm}_{seed}"] for seed in SEEDS])
    for name, x in values.items():
        assert x.shape == (3, n) and np.isfinite(x).all()
        if split == "tune":
            assert abs(float(x.mean()) - lock["means"][name]) < 1e-7
    draws = np.random.default_rng(20261221).integers(n, size=(10000, n))
    pairs = [("joint", "selection"), ("selection", "reference"), ("joint", "reference")]
    metrics = {
        name: dict(mean=float(x.mean()), by_seed=x.mean(1).tolist())
        for name, x in values.items()
    }
    contrasts = {
        f"{a} minus {b}": compare(values[a], values[b], draws) for a, b in pairs
    }
    with (HERE / f"paired_{split}.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["perturbation", "seed", *values])
        for i, s in enumerate(SEEDS):
            for j, g in enumerate(ids):
                writer.writerow([g, s, *[x[i, j] for x in values.values()]])
    return {"metrics": metrics, "contrasts": contrasts}


def main() -> None:
    with ZipFile(HERE / "archives/paired_scores.zip") as z:
        assert z.testzip() is None
        lock = json.loads(z.read("paired_lock.json"))
        best = max(("reference", *ARMS), key=lambda a: lock["means"][a])
        assert best == lock["selected"]
        for key, item in lock["records"].items():
            name = f"results/{key}/training.json"
            assert (
                hashlib.sha256(z.read(name)).hexdigest()
                == item["hashes"]["training.json"]
            )
            history = json.loads(z.read(name))["history"]
            scores = [r["metrics"]["pearson_delta"] for r in history]
            assert (
                int(np.argmax(scores)) + 1 == item["epoch"]
                and max(scores) == item["tune"]
            )
        assert len(lock["records"]) == 6
        result = {
            "selected": best,
            "tune": collect("tune", z, lock),
            "hold": collect("hold", z, lock),
        }
        (HERE / "paired_lock.json").write_bytes(z.read("paired_lock.json"))
        (HERE / "paired_summary.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
