"""Lock the three-seed TUNE decision before opening HOLD on the scoring host."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .monitor import check

SEEDS = (123464, 123465, 123466)
SPLITS = {
    "tune": "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",
    "hold": "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8",
}
CONTRASTS = [
    ("C", "B"),
    ("C", "U"),
    ("C", "A"),
    ("D", "B"),
    ("D", "C"),
    ("A", "U"),
    ("B", "U"),
    ("U", "R"),
]


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def choose(scores: dict[str, np.ndarray]) -> dict[str, Any]:
    assert all(v.shape == (3,) and np.isfinite(v).all() for v in scores.values())
    means = {arm: float(v.mean()) for arm, v in scores.items()}

    def wins(a: str, b: str) -> bool:
        return means[a] > means[b] and int((scores[a] > scores[b]).sum()) >= 2

    incumbent = max(("R", "R+180"), key=means.__getitem__)
    fallback = "U" if wins("U", incumbent) else incumbent
    eligible = [a for a in "ABCD" if wins(a, "U") and wins(a, incumbent)]
    selected = max(eligible, key=means.__getitem__, default=fallback)
    return dict(
        selected=selected,
        means=means,
        by_seed={k: v.tolist() for k, v in scores.items()},
        eligible=eligible,
        placement=wins("C", "B") and wins("C", "U"),
        complementary=wins("D", "B") and wins("D", "C"),
    )


def paired(delta: np.ndarray, names: np.ndarray) -> dict[str, Any]:
    d = delta.mean(0)
    i = d.argsort()
    draws = np.random.default_rng(1221).integers(0, len(d), size=(20000, len(d)))
    return dict(
        by_seed=delta.mean(1).tolist(),
        mean=float(d.mean()),
        median=float(np.median(d)),
        wins=int((d > 0).sum()),
        n=len(d),
        ci=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
        trimmed=float(d[i[:-5]].mean()) if len(d) > 5 else None,
        gains=[(str(names[j]), float(d[j])) for j in i[::-1][:5]],
        losses=[(str(names[j]), float(d[j])) for j in i[:5]],
    )


def predict_path(arm: str, seed: int) -> Path:
    return (
        Path("fit_" + ("U" if arm == "A" else arm))
        / f"b_{seed}"
        / ("A.npz" if arm == "A" else "predictions.npz")
    )


def certify() -> dict[str, str]:
    files = {}
    for seed in SEEDS:
        for arm in "UBCD":
            assert not check(arm, seed, 16)["alarms"]
            folder = predict_path(arm, seed).parent
            train = json.loads((folder / "training.json").read_text())
            assert (
                train["seed"] == seed
                and train["selected_epoch"] == 16
                and not train["HOLD_outcome_access"]
            )
            for name in [
                "predictions.npz",
                "spec.json",
                "config.json",
                "training.json",
                "receipt.sha",
                "steps.jsonl",
                "epochs.jsonl",
                "init.json",
            ]:
                files[str(folder / name)] = sha(folder / name)
            for line in (folder / "receipt.sha").read_text().splitlines():
                expected, name = line.split()
                if str(folder / name) in files:
                    assert files[str(folder / name)] == expected
        path = predict_path("A", seed)
        files[str(path)] = sha(path)
        assert (
            files[str(path)] + "  A.npz"
            in (path.parent / "receipt.sha").read_text().splitlines()
        )
    return files


def score(p: Path, split: str, names: np.ndarray, truth: np.ndarray) -> np.ndarray:
    with np.load(p) as z:
        order = z[split + "_names"].tolist()
        assert len(set(order)) == len(order) == len(names) and set(order) == set(names)
        x = z[split][[order.index(g) for g in names]].astype(float)
    assert x.shape == truth.shape == (len(names), 5000)
    x -= x.mean(1, keepdims=True)
    y = truth.astype(float)
    y -= y.mean(1, keepdims=True)
    result = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    assert np.isfinite(result).all()
    return result


def load(root: Path, split: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    path = root / "string112-1221-2106" / "refs" / (split + ".npz")
    assert sha(path) == SPLITS[split]
    data = np.load(path)
    names = data["perts"]
    rows = {
        arm: np.stack(
            [
                score(predict_path(arm, seed), split, names, data["historical"])
                for seed in SEEDS
            ]
        )
        for arm in "UABCD"
    }
    with (root / "neighborhood180-replay-1221" / "paired.csv").open() as f:
        baseline = {
            (r["checkpoint"], r["perturbation"]): r
            for r in csv.DictReader(f)
            if r["split"] == split and r["checkpoint"].startswith("direct_")
        }
    assert len(baseline) == 3 * len(names)
    for key, tag in [("R", "before"), ("R+180", "after")]:
        rows[key] = np.array(
            [
                [float(baseline[f"direct_{seed}", name][tag]) for name in names]
                for seed in SEEDS
            ]
        )
    return rows, names


def lock(root: Path) -> dict[str, Any]:
    files = certify()
    scores, names = load(root, "tune")
    return dict(
        files=files,
        contrasts=CONTRASTS,
        paired_tune={
            a + "-" + b: paired((scores[a] - scores[b]), names) for a, b in CONTRASTS
        },
        decision=choose({k: x.mean(1) for k, x in scores.items()}),
    )


def report(root: Path, selected: str) -> dict[str, Any]:
    scores, names = load(root, "hold")
    design = json.loads((root / "string112-1221-2106" / "design.json").read_text())
    eight = np.isin(names, design["eight"])
    availability = root / "stringmask-1221-2206" / "availability.npz"
    assert (
        sha(availability)
        == "ff6c1db3f024c9b7b5b0455f46ad739b3f36781090688a9f796d2a37b6d92ea9"
    )
    coverage = np.load(availability)["string"][1785:]
    order = np.load(predict_path("U", SEEDS[0]))["hold_names"].tolist()
    covered = coverage[[order.index(n) for n in names]]
    assert len(names) == 272 and eight.sum() == 8 and covered.sum() == 267
    result = {}
    for label, m in dict(
        all=np.ones(272, bool),
        eight=eight,
        other=~eight,
        covered=covered,
        missing=~covered,
    ).items():
        pairs = CONTRASTS + [(selected, "R+180"), (selected, "R")]
        result[label] = dict(
            scores={k: v[:, m].mean(1).tolist() for k, v in scores.items()},
            means={k: float(v[:, m].mean()) for k, v in scores.items()},
            contrasts={
                a + "-" + b: paired((scores[a] - scores[b])[:, m], names[m])
                for a, b in pairs
            },
        )
    np.savez("per_query.npz", names=names, allow_pickle=False, **scores)
    return result


def main() -> None:
    mode, source = sys.argv[1:]
    root = Path(source)
    body = json.dumps(lock(root), sort_keys=True, indent=2, allow_nan=False)
    path = Path("decision.json")
    if mode == "lock":
        with path.open("x") as f:
            f.write(body)
        print(sha(path))
    elif mode == "hold" and path.read_text() == body:
        raise RuntimeError("HOLD sealed until all run and metric proofs are reviewed")
    else:
        raise RuntimeError("Missing or modified TUNE selection")


if __name__ == "__main__":
    main()
