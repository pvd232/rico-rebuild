"""Freeze the TUNE ranking and epoch-16 files before grading on the scoring host."""

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .compare_e import truth, unit
from .replicate import ROOT, SEEDS, digest, folder

OUT = Path(__file__).parent / "replication"
PAIRS = ("G-U", "H-U", "H-G")
EIGHT = "ZCRB1 MTPAP GFER ELP5 SRBD1 RNMT SAP18 CDC123".split()


def lock() -> dict[str, Any]:
    p = OUT / "tune.json"
    r = json.loads(p.read_text())
    runs = r["runs"]
    assert r["seeds"] == list(SEEDS) and r["epoch"] == 16 and len(runs) == 9
    means = {
        a: float(np.mean([runs[a + str(s)]["adjusted"] for s in SEEDS])) for a in "UGH"
    }
    eligible = ["U"] + [
        a
        for a in "GH"
        if means[a] > means["U"]
        and sum(
            runs[a + str(s)]["adjusted"] > runs["U" + str(s)]["adjusted"] for s in SEEDS
        )
        >= 2
    ]
    files: dict[str, dict[str, str]] = {}
    for arm in "UGH":
        for seed in SEEDS:
            tag = f"{arm}{seed}"
            files[tag] = {}
            for f in (
                "predictions.npz",
                "model.pt",
                "config.json",
                "spec.json",
                "training.json",
            ):
                sha = digest(folder(arm, seed) / f)
                assert sha == runs[tag]["files"][f]
                files[tag][f] = sha
    return dict(
        epoch=16,
        tune_sha256=digest(p),
        tune_means=means,
        tune_choice=max(eligible, key=means.__getitem__),
        contrasts=list(PAIRS),
        selected=EIGHT,
        bootstrap_seed=1221,
        draws=20000,
        files=files,
    )


def summary(d: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    y = d.mean(0)
    k = np.argsort(y, kind="stable")
    boot = np.random.default_rng(1221).choice(y, (20000, len(y))).mean(1)
    record = dict(
        mean=float(y.mean()),
        per_seed=d.mean(1).tolist(),
        wins=int((y > 0).sum()),
        median=float(np.median(y)),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
    )
    if len(y) > 5:
        record["drop_five_gains"] = float(y[k[:-5]].mean())
    if len(y) == 272:
        record["top_five"] = {str(labels[i]): float(y[i]) for i in k[:-6:-1]}
        record["bottom_five"] = {str(labels[i]): float(y[i]) for i in k[:5]}
        record["trim_both"] = float(y[k[5:-5]].mean())
    return record


def grade() -> None:
    path = OUT / "lock.json"
    assert json.loads(path.read_text()) == lock()
    src = truth.with_name("hold.npz")
    assert (
        digest(src)
        == "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8"
    )
    with np.load(src) as data:
        y = data["historical"]
        labels = data["perts"]
    assert y.shape == (272, 5000) and len(set(labels)) == 272
    scores = {a: np.empty((3, 272)) for a in "UGH"}
    discrepancy = 0.0
    ref = np.load(folder("U", 123464) / "predictions.npz")["hold_names"].tolist()
    assert len(ref) == 272 and set(labels) == set(ref)
    idx = [ref.index(g) for g in labels]
    for a in scores:
        for i, s in enumerate(SEEDS):
            with np.load(folder(a, s) / "predictions.npz") as p:
                assert p["hold_names"].tolist() == ref
                pred = p["hold"][idx]
            assert pred.shape == y.shape
            score = (unit(pred) * unit(y)).sum(1)
            independent = np.array(
                [np.corrcoef(u, v)[0, 1] for u, v in zip(pred, y, strict=True)]
            )
            assert np.isfinite(score).all()
            discrepancy = max(discrepancy, float(np.abs(score - independent).max()))
            assert discrepancy < 1e-12
            scores[a][i] = score
    availability = ROOT / "reference/availability.npz"
    correction = json.loads((OUT.parent / "evidence/correction.json").read_text())
    assert digest(availability) == correction["availability"]
    with np.load(availability) as prior:
        assert prior["ids"].tolist() == correction["hgnc_order"]
        covered = prior["string"][-272:][idx]
    eight = np.isin(labels, EIGHT)
    assert int(eight.sum()) == 8 and int(covered.sum()) == 267 and covered[eight].all()
    groups = dict(
        all=np.ones(272, dtype=bool),
        selected=eight,
        other=~eight,
        covered=covered,
        missing=~covered,
    )
    result: dict[str, Any] = dict(
        lock=digest(path), hold_sha256=digest(src), max_correlation_error=discrepancy
    )
    for group, mask in groups.items():
        panel: dict[str, Any] = dict(n=int(mask.sum()))
        for a, v in scores.items():
            panel[a] = dict(
                mean=float(v[:, mask].mean()), per_seed=v[:, mask].mean(1).tolist()
            )
        for pair in PAIRS:
            panel[pair] = summary(
                (scores[pair[0]] - scores[pair[-1]])[:, mask], labels[mask]
            )
        result[group] = panel
    with (OUT / "paired.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            [
                "gene",
                "selected_eight",
                "string_covered",
                *[a + str(s) for a in scores for s in SEEDS],
                *PAIRS,
            ]
        )
        for i, g in enumerate(labels):
            w.writerow(
                [
                    g,
                    eight[i],
                    covered[i],
                    *[x for v in scores.values() for x in v[:, i]],
                    *[(scores[p[0]][:, i] - scores[p[-1]][:, i]).mean() for p in PAIRS],
                ]
            )
    (OUT / "hold.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(json.dumps(result["all"], indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["lock"]:
        with (OUT / "lock.json").open("x") as f:
            print(json.dumps(lock(), allow_nan=False, indent=2), file=f)
    elif sys.argv[1:] == ["grade"]:
        grade()
    else:
        raise SystemExit("use lock or grade")
