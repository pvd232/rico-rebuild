"""Reconstruct the fixed-epoch comparisons from per-perturbation scores.

Run with Python and NumPy. All three seeds see the same perturbations.
Average their scores before resampling those perturbations in pairs.
The intervals describe sensitivity to perturbation sampling within a split.
They exclude uncertainty from refitting and from repeated model exploration.
"""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
MIL = (123464, 123465, 123466)
HOP = (123457, 123458, 123459)
ARMS = (
    "base",
    "refresh",
    "fixed",
    "slow",
    "residual",
    "frozen",
    "control",
    "control_residual",
)
PAIRS = (
    ("refresh", "base"),
    ("fixed", "refresh"),
    ("fixed", "base"),
    ("slow", "fixed"),
    ("slow", "base"),
    ("residual", "base"),
    ("control", "frozen"),
    ("frozen", "base"),
    ("control_residual", "control"),
    ("control_residual", "residual"),
    ("control", "control_noise"),
    ("base", "joint_noise"),
    ("base", "learned"),
    ("base", "direct"),
    ("hop_response", "prior_response"),
    ("hop_control", "prior_control"),
    ("hop_control", "hop_response"),
)


def arrays(bundle: ZipFile, member: str, names: np.ndarray) -> dict[str, np.ndarray]:
    """A row mismatch would invalidate the pairing even if means agreed."""
    with np.load(BytesIO(bundle.read(member)), allow_pickle=False) as data:
        np.testing.assert_array_equal(data["perts"], names)
        return {k: data[k] for k in data.files if k != "perts"}


def collect(bundle: ZipFile, split: str, count: int) -> dict[str, np.ndarray]:
    """Verify replay digests and align three individual runs per model."""
    audit = json.loads(bundle.read("final/paired/scores.json"))
    scores = bundle.read(f"final/paired/{split}.npz")
    assert sha256(scores).hexdigest() == audit["scores"][split]
    assert len(audit["records"]) == len(ARMS) * len(MIL)
    for arm in ARMS:
        for seed in MIL:
            key = f"{arm}_{seed}"
            row = audit["records"][key]
            assert row["epoch"] == 9
            for field, filename in (("report", "training.json"), ("spec", "spec.json")):
                assert (
                    sha256(bundle.read(f"final/{key}/{filename}")).hexdigest()
                    == row[field]
                )
            assert (
                bundle.read(f"final/{key}/model.sha").decode().split()[0]
                == row["model"]
            )
    with np.load(BytesIO(scores), allow_pickle=False) as data:
        names = data["perts"]
        assert names.shape == (count,) and len(set(names)) == count
        result = {
            arm: np.stack([data[f"{arm}_{s}"] for s in MIL])
            for arm in (*ARMS, "joint_noise", "learned")
        }
    for arm, m in result.items():
        np.testing.assert_allclose(m.mean(), audit["means"][split][arm], atol=1e-7)
    # Post hoc timing diagnostic. Compare trajectories before attributing
    # a difference in scores to the epoch at which weights were retained.
    with ZipFile(ROOT / "archives/mask.zip") as mask:
        early = arrays(mask, f"mask/{split}.npz", names)
        result["direct"] = np.stack([early[f"direct_{s}"] for s in MIL])
        for s in MIL:
            before = json.loads(mask.read(f"mask/direct_{s}/training.json"))
            now = json.loads(bundle.read(f"final/base_{s}/training.json"))
            for x, y in zip(before["history"][:9], now["history"], strict=True):
                x.pop("pass_seconds")
                y.pop("pass_seconds")
                assert x == y
    with ZipFile(ROOT / "archives/graph.zip") as graph:
        old = arrays(graph, f"graph/{split}.npz", names)
        result["control_noise"] = np.stack([old[f"control_noise_{s}"] for s in MIL])
    with ZipFile(ROOT / "archives/four.zip") as four:
        prior = arrays(four, f"hop_weights_{split}.npz", names)
        for identity in ("response", "control"):
            keys = [f"{identity}_{s}" for s in HOP]
            result[f"prior_{identity}"] = np.stack(
                [prior[k + "_sqrt_rms"] for k in keys]
            )
            rows = []
            for k in keys:
                row = arrays(bundle, f"final/hop/{k}/{split}.npz", names)["score"]
                np.testing.assert_allclose(
                    row.mean(),
                    json.loads(bundle.read(f"final/hop/{k}/run.json"))[split],
                )
                rows.append(row)
            result[f"hop_{identity}"] = np.stack(rows)
    assert all(m.shape == (3, count) and np.isfinite(m).all() for m in result.values())
    return {k: m.astype(np.float64) for k, m in result.items()}


def report(values: dict[str, np.ndarray]) -> dict:
    """Resample the same row indices on either side of every comparison."""
    count = values["base"].shape[1]
    draws = np.random.default_rng(1221).integers(
        count, size=(20000, count), dtype=np.int32
    )
    means = {
        k: dict(mean=float(x.mean()), seeds=x.mean(axis=1).tolist())
        for k, x in values.items()
    }
    contrasts = {}
    for left, right in PAIRS:
        changes = values[left] - values[right]
        delta = changes.mean(axis=0)
        limits = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        contrasts[f"{left}-{right}"] = dict(
            mean=float(delta.mean()),
            seeds=changes.mean(axis=1).tolist(),
            interval=limits.tolist(),
            improved=int((delta > 0).sum()),
        )
    return dict(perturbations=count, scores=means, contrasts=contrasts)


if __name__ == "__main__":
    with ZipFile(ROOT / "archives/final.zip") as archive:
        print(
            json.dumps(
                {
                    s: report(collect(archive, s, n))
                    for s, n in (("tune", 82), ("hold", 272))
                },
                indent=2,
                allow_nan=False,
            )
        )
