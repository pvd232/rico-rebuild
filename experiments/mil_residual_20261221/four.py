"""Summarize the four-way identity comparison from the archived score vectors.

Every number in the tables is a mean of scores of individual models.
Bootstrap differences average seeds per query first and resample identities
jointly. Intervals describe this split conditional on these fitted models.
"""

import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent


def contrast(after: np.ndarray, before: np.ndarray) -> dict:
    """Compare two [seed, perturbation] arrays with 10,000 paired resamples."""
    assert after.shape == before.shape == (3, 272)
    d = after - before
    avg = d.mean(axis=0)
    rng = np.random.default_rng(20261221)
    sample = avg[rng.integers(0, 272, (10000, 272))].mean(1)
    return dict(
        delta=float(avg.mean()),
        ci=np.quantile(sample, [0.025, 0.975]).tolist(),
        wins=int((avg > 0).sum()),
        seed_delta=d.mean(1).tolist(),
    )


def verify_sources(archive: ZipFile) -> None:
    """Verify exact driver bytes and agreement on query IDs across architectures."""
    for file, value in json.loads(archive.read("source.json")).items():
        assert hashlib.sha256((HERE / file).read_bytes()).hexdigest() == value, file
    for split in ("tune", "hold"):
        names = [
            np.load(io.BytesIO(archive.read(f"{a}_weights_{split}.npz")))["perts"]
            for a in ("hop", "mil")
        ]
        np.testing.assert_array_equal(names[0], names[1])


def summarize(archive: ZipFile) -> dict:
    """Check the identity pairing, saved policy locks and TUNE selection."""
    summary = {}
    table = []
    verify_sources(archive)
    for arch in ("hop", "mil"):
        rule = json.loads(archive.read(arch + "_weights.json"))
        arms = ("response", "control") if arch == "hop" else ("joint", "control")
        seeds = (123457, 123458, 123459) if arch == "hop" else (123464, 123465, 123466)
        picked = rule["selected"]
        by_tune = rule["tune"][arms[0]]
        assert picked == max(by_tune, key=by_tune.__getitem__)
        stats = {"selected": picked, "candidate_tune": rule["tune"]}
        for split, n in [("tune", 82), ("hold", 272)]:
            source = np.load(io.BytesIO(archive.read(f"{arch}_weights_{split}.npz")))
            ids = source["perts"].astype(str)
            assert len(set(ids)) == len(ids) == n
            ordered = np.argsort(ids)
            values = {}
            for arm, label in zip(arms, ["response", "control"], strict=True):
                values[label] = {}
                for mode, k in [("fixed", "original"), ("selected", picked)]:
                    a = np.stack([source[f"{arm}_{s}_{k}"][ordered] for s in seeds])
                    assert a.shape == (3, n) and np.isfinite(a).all()
                    if split == "tune":
                        assert abs(a.mean() - rule["tune"][arm][k]) < 1e-10
                    values[label][mode] = a
                    stats.setdefault(label, {}).setdefault(mode, {})[split] = {
                        "mean": float(a.mean()),
                        "seeds": a.mean(1).tolist(),
                    }
                    for j, gene in enumerate(ids[ordered]):
                        table.append([arch, label, mode, k, split, gene, *a[:, j]])
            if split == "hold":
                for label in values:
                    stats[label]["gain"] = contrast(
                        values[label]["selected"], values[label]["fixed"]
                    )
                for mode in ("fixed", "selected"):
                    stats[mode + "_control_minus_response"] = contrast(
                        values["control"][mode], values["response"][mode]
                    )
        summary[arch] = stats
    with (HERE / "four.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "model",
                "identity",
                "comparison",
                "rule",
                "split",
                "perturbation",
                "seed1",
                "seed2",
                "seed3",
            ]
        )
        w.writerows(table)
    return summary


if __name__ == "__main__":
    with ZipFile(HERE / "archives/four.zip") as z:
        result = summarize(z)
    (HERE / "four.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for model, item in result.items():
        print(model, item["selected"], item["candidate_tune"])
        for identity in ["response", "control"]:
            row = item[identity]
            for mode in ["fixed", "selected"]:
                print(identity, mode, row[mode]["tune"]["mean"], row[mode]["hold"])
            print(row["gain"])
        print(
            "identity effect",
            item["fixed_control_minus_response"],
            item["selected_control_minus_response"],
        )
