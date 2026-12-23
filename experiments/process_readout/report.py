"""Make the decision from paired TUNE runs before attaching descriptive HOLD results."""

import json
from pathlib import Path

import numpy as np

from experiments.process_readout.collect import fit, p, sha


def decision(prefix: str) -> dict[str, object]:
    runs = [json.loads(Path(f"{prefix}{i}.json").read_text()) for i in (4, 5, 6)]
    assert [r["seed"] for r in runs] == [123464, 123465, 123466]
    deltas = np.array([r["paired_delta"] for r in runs])
    avg = deltas.mean(0)
    by_seed = deltas.mean(1)
    ci = np.quantile(
        np.random.default_rng(34).choice(avg, (20000, 82)).mean(1), [0.025, 0.975]
    )
    keep = avg.mean() > 0 and (by_seed > 0).sum() >= 2 and ci[0] > 0
    return dict(
        tune=float(np.mean([r["tune"] for r in runs])),
        gain=float(avg.mean()),
        wins=int((avg > 0).sum()),
        seed_gains=by_seed.tolist(),
        interval=ci.tolist(),
        include=bool(keep),
        runs=[r["run"] for r in runs],
    )


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    def unit(v: np.ndarray) -> np.ndarray:
        z = v.astype(np.float64)
        z -= z.mean(1, keepdims=True)
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    return float((unit(x) * unit(y)).sum(1).mean())


def scores(k: str) -> tuple[float, float]:
    folder = Path("..") / "prior" / k
    old = Path("../prior") / k / "predictions.npz"
    remote = Path("../small/replay") / k / "b_123464/predictions.npz"
    if remote.exists():
        old = remote
    if k == "B4":
        b = p.parent / "src" / "baseline16.npz"
    else:
        folder, _, _ = fit(k)
        b = folder / "epoch16.npz"
    with np.load(old if old.exists() else folder / "predictions.npz") as d:
        values = []
        for split, n in [("tune", 82), ("hold", 272)]:
            path = (
                p / "g/corrected/work/M/tune_truth.npz"
                if split == "tune"
                else p.parent.parent / "string112-1221-2106/refs/hold.npz"
            )
            if split == "hold":
                assert (
                    sha(path)
                    == "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8"
                )
            truth = np.load(path)
            ids = d[split + "_names"].tolist()
            assert len(set(ids)) == len(ids) == n and set(ids) == set(
                truth["perts"].tolist()
            )
            targets = truth["historical"][
                [truth["perts"].tolist().index(i) for i in ids]
            ]
            assert d[split].shape == targets.shape == (n, 5000)
            if split == "tune" and b.exists():
                np.testing.assert_allclose(
                    d[split], np.load(b)["adjusted"], rtol=1e-5, atol=1e-6
                )
            values.append(correlation(d[split], targets))
        return values[0], values[1]
