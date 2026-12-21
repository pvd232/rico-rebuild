"""Rebuild the matched, graph-route and inference sensitivity tables.

Pair by perturbation ID. Average *scores* across seeds before resampling
perturbations so that the three fits never count as independent genes.
The trajectories are native training metrics before donor reliability.
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent / "archives"
main = zipfile.ZipFile(root / "raw.zip")
route = zipfile.ZipFile(root / "rawroute.zip")
probe = zipfile.ZipFile(root / "rawprobe.zip")
previous = zipfile.ZipFile(root / "final.zip")
audit = json.loads(main.read("raw/paired/scores.json"))
seeds = [123464, 123465, 123466]
report: dict = {}
pairs = [
    ("learn64", "base"),
    ("graph64", "learn64"),
    ("graph64", "initial"),
    ("graph64", "silenced"),
    ("route", "graph64"),
    ("route", "route_silenced"),
    ("route", "route_initial"),
    ("learn128", "fixed128"),
    ("learn64", "fixed64"),
    ("learn256", "fixed256"),
    ("learn256", "base"),
    ("learn256", "control"),
    ("learn256", "learn64"),
    ("random64", "learn64"),
    ("proxy100", "graph64"),
    ("proxy50", "graph64"),
    ("keys100", "graph64"),
    ("subtract100", "base"),
    ("subtract50", "base"),
    ("control", "base"),
]
for split, n in [("tune", 82), ("hold", 272)]:
    names: np.ndarray | None = None
    values: dict[str, np.ndarray] = {}
    for source, key, prefix in [
        (main, "raw/paired/", ""),
        (route, "raw/route/paired/graph64_", "route_"),
        (probe, "raw/probe/graph64_", "graph_"),
        (probe, "raw/probe/base_", "base_"),
    ]:
        payload = source.read(key + split + ".npz")
        if source is main:
            assert hashlib.sha256(payload).hexdigest() == audit["scores"][split]
        with np.load(io.BytesIO(payload)) as table:
            if source is main:
                names = np.asarray(table["perts"])
                assert len(set(names)) == n
            assert names is not None
            np.testing.assert_array_equal(table["perts"], names)
            for tag in sorted(
                {k.rsplit("_", 1)[0] for k in table.files if k != "perts"}
            ):
                rows = np.stack([table[f"{tag}_{s}"] for s in seeds])
                assert rows.shape == (3, n) and np.isfinite(rows).all()
                if tag == "original":
                    np.testing.assert_allclose(
                        rows,
                        values["base" if prefix == "base_" else "graph64"],
                        rtol=1e-5,
                        atol=1e-6,
                    )
                    continue
                label = (
                    (prefix + tag if tag != "graph64" else "route")
                    if source is route
                    else tag
                )
                values[label] = rows
    scores = {
        k: dict(mean=float(x.mean()), seeds=x.mean(1).tolist())
        for k, x in values.items()
    }
    draws = np.random.default_rng(1221).integers(n, size=(20000, n), dtype=np.int32)
    contrasts = {}
    for a, b in pairs:
        x = values[a] - values[b]
        d = x.mean(0)
        contrasts[a + "-" + b] = dict(
            mean=float(d.mean()),
            wins=int((d > 0).sum()),
            seeds=x.mean(1).tolist(),
            interval=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
        )
    report[split] = dict(scores=scores, contrasts=contrasts)


def curve(records: list, group: str, key: str, field: str) -> list:
    """Average the per-epoch training metrics across the three fixed seeds."""
    return np.mean([[e[key][field] for e in h[group]] for h in records], 0).tolist()


report["trajectory"] = {}
for tag in [
    "base",
    "frozen",
    "control",
    "fixed64",
    "learn64",
    "graph64",
    "random64",
    "learn128",
    "learn256",
    "route",
]:
    z, place = (
        (previous, "final")
        if tag in ("base", "frozen", "control")
        else (route, "raw/route")
        if tag == "route"
        else (main, "raw")
    )
    histories = [
        json.loads(
            z.read(f"{place}/{'graph64' if tag == 'route' else tag}_{s}/training.json")
        )
        for s in seeds
    ]
    assert all(len(h["history"]) == 9 and h["selected_epoch"] == 9 for h in histories)

    report["trajectory"][tag] = dict(
        teacher=curve(histories, "teacher_history", "losses", "retrieval_coefficient"),
        alignment=curve(histories, "history", "losses", "alignment"),
        native_tune=curve(histories, "history", "metrics", "pearson_delta"),
    )
print(json.dumps(report, indent=2, allow_nan=False))
