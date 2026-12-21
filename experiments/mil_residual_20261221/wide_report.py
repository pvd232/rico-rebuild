"""Compare five single-model MIL fits with paired perturbation resampling.

Supply the checked archive alongside raw.zip and final.zip. The fixed nine-
epoch controls allow a within-arm duration contrast. Scores at epoch sixteen
compare architectures on the same training budget and perturbation order.
"""

import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ARMS = ("base", "control", "learn256", "graph256", "mask256")
SEEDS = (123464, 123465, 123466)
PAIRS = (
    ("base", "base9"),
    ("control", "control9"),
    ("learn256", "learn2569"),
    ("graph256", "learn256"),
    ("mask256", "graph256"),
    ("mask256", "learn256"),
    ("learn256", "control"),
    ("graph256", "control"),
    ("mask256", "control"),
    ("control", "base"),
    ("learn256", "base"),
    ("graph256", "base"),
    ("mask256", "base"),
)
ROOT = Path(__file__).resolve().parent / "archives"


def trajectories(
    current: ZipFile, prior: ZipFile, reference: ZipFile
) -> dict[str, object]:
    """Check common minibatch order and compare the shared training prefix."""
    output: dict[str, object] = {}
    for seed in SEEDS:
        traces = []
        for arm in ARMS:
            key = f"{arm}_{seed}"
            report = json.loads(current.read(f"wide/{key}/training.json"))
            seq = report["history"]
            assert len(seq) == report["selected_epoch"] == 16 and report["seed"] == seed
            assert report["selection"]["rule"] == "fixed_epoch_16"
            assert not report["HOLD_outcome_access"]
            traces.append([r["stream_sha256"] for r in seq])
            assert all(
                ("masked_proxy" in r["losses"]) == (arm == "mask256") for r in seq
            )
            native_tune = [r["metrics"]["pearson_delta"] for r in seq]
            row: dict[str, list[float] | float] = dict(
                native_tune=native_tune,
                alignment=[r["losses"]["alignment"] for r in seq],
                seconds=sum(r["pass_seconds"] for r in seq),
            )
            if arm == "mask256":
                row["proxy"] = [r["losses"]["masked_proxy"] for r in seq]
            if arm in ARMS[:3]:
                archive, folder = (
                    (prior, "raw") if arm == "learn256" else (reference, "final")
                )
                old = json.loads(archive.read(f"{folder}/{key}/training.json"))
                assert [r["stream_sha256"] for r in old["history"]] == traces[-1][:9]
                delta = np.array(native_tune[:9]) - [
                    r["metrics"]["pearson_delta"] for r in old["history"]
                ]
                row["prefix_max_abs"] = float(np.abs(delta).max())
            output[key] = row
        assert all(t == traces[0] for t in traces)
    return output


def paired(current: ZipFile, prior: ZipFile, split: str, n: int) -> dict[str, object]:
    """Bootstrap paired score changes across genes after averaging over seeds."""
    values: dict[str, np.ndarray] = {}
    with np.load(io.BytesIO(prior.read(f"raw/paired/{split}.npz"))) as old:
        names = np.asarray(old["perts"])
        assert len(names) == len(set(names)) == n
        for arm in ARMS[:3]:
            values[arm + "9"] = np.stack([old[f"{arm}_{s}"] for s in SEEDS])
    pairs = list(PAIRS)
    for arm in ARMS:
        with np.load(
            io.BytesIO(current.read(f"wide/paired/{arm}_{split}.npz"))
        ) as data:
            np.testing.assert_array_equal(data["perts"], names)
            values[arm] = np.stack([data[f"{arm}_{s}"] for s in SEEDS])
            if arm in ARMS[-2:]:
                for probe in ("initial", "silenced"):
                    label = f"{arm}_{probe}"
                    values[label] = np.stack([data[f"{probe}_{s}"] for s in SEEDS])
                    pairs.append((arm, label))
    assert all(x.shape == (3, n) and np.isfinite(x).all() for x in values.values())
    scores = {
        k: dict(mean=float(x.mean()), seeds=x.mean(1).tolist())
        for k, x in values.items()
    }
    draws = np.random.default_rng(1221).integers(n, size=(20000, n), dtype=np.int32)
    stats = {}
    for a, b in pairs:
        diff = values[a] - values[b]
        d = diff.mean(0)
        stats[f"{a}-{b}"] = dict(
            mean=float(d.mean()),
            wins=int((d > 0).sum()),
            seeds=diff.mean(1).tolist(),
            interval=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
        )
    return dict(scores=scores, contrasts=stats)


if __name__ == "__main__":
    with (
        ZipFile(ROOT / "wide.zip") as fresh,
        ZipFile(ROOT / "raw.zip") as previous,
        ZipFile(ROOT / "final.zip") as ref,
    ):
        result = dict(
            history=trajectories(fresh, previous, ref),
            tune=paired(fresh, previous, "tune", 82),
            hold=paired(fresh, previous, "hold", 272),
        )
        print(json.dumps(result, indent=2, allow_nan=False))
