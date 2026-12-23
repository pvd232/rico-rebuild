"""Report both evaluation splits for every P7 influence fit, ordered by dose."""

import csv
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from viper import artifact

from experiments.p7_influence.run import ROOT, SOURCE, STORE, sha, unpack


def profiles(data: bytes, truth: Path, split: str) -> np.ndarray:
    """Score held predictions only after exact perturbation alignment."""
    with np.load(io.BytesIO(data)) as pred, np.load(truth) as ref:
        names = pred[split + "_names"].tolist()
        ids = ref["perts"].tolist()
        assert (
            len(names)
            == len(set(names))
            == len(ids)
            == (82 if split == "tune" else 272)
        )
        assert set(names) == set(ids)
        y = pred[split].astype(float)
        t = ref["historical"][[ids.index(n) for n in names]].astype(float)
    assert y.shape == t.shape == (len(names), 5000)
    y -= y.mean(1, keepdims=True)
    t -= t.mean(1, keepdims=True)
    values = (y * t).sum(1) / (np.linalg.norm(y, axis=1) * np.linalg.norm(t, axis=1))
    assert np.isfinite(values).all()
    return values


def cell(seed: int, dose: int) -> dict[str, Any]:
    """Read a verified prediction packet and compare its gates to fixed strengths."""
    r = json.loads((STORE / str(seed) / f"score-{dose}.json").read_text())
    raw = artifact(r["run"], "packet", stage="fit").read_bytes()
    folder = f"p7_{dose}/"
    packet = unpack(raw, {folder + "packet.tar", folder + "trial.json"})
    body = unpack(packet[folder + "packet.tar"], {"remote.json", "evidence.tgz"})
    z = unpack(
        body["evidence.tgz"],
        {
            "receipt.sha",
            "steps.jsonl",
            "epochs.jsonl",
            "training.json",
            "replay.json",
            "gates.npz",
            "predictions.npz",
        },
    )
    assert sha(z["receipt.sha"]) == r["receipt"]
    hashes = {n: h for h, n in map(str.split, z["receipt.sha"].decode().splitlines())}
    assert sha(z["predictions.npz"]) == hashes["predictions.npz"]
    t = profiles(
        z["predictions.npz"],
        ROOT / "activity-1223/p6/g/corrected/work/M/tune_truth.npz",
        "tune",
    )
    h = profiles(
        z["predictions.npz"], ROOT / "string112-1221-2106/refs/hold.npz", "hold"
    )
    np.testing.assert_allclose(t, r["score"], atol=1e-7, rtol=0)
    with np.load(SOURCE / f"scores/P7{seed % 10}/b_{seed}/gates.npz") as baseline:
        assert np.array_equal(r["names"], baseline["names"])
    g = np.array(r["gate"])[np.array(r["support"])]
    return dict(
        dose=dose,
        seed=seed,
        tune=t.mean(),
        hold=h.mean(),
        gate=g.mean(),
        saturation=(g > 0.99).mean(),
        adaptive_tune=(t - r["constant"]).mean(),
        run=r["run"],
    )


if __name__ == "__main__":
    assert (
        sha((ROOT / "string112-1221-2106/refs/hold.npz").read_bytes())
        == "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8"
    )
    rows = [cell(seed, dose) for dose in (5, 10, 20) for seed in range(123464, 123467)]
    with Path(__file__).with_name("scores.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for dose in (5, 10, 20):
        print(
            dose,
            {
                k: float(np.mean([r[k] for r in rows if r["dose"] == dose]))
                for k in ("tune", "hold", "gate", "saturation", "adaptive_tune")
            },
        )
