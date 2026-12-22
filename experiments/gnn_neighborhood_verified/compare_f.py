"""Score the fixed-weight pilot against its paired U and E predictions on TUNE."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .compare_e import job, truth, unit
from .placement.monitor import check_coefficients, lines

pilot = Path("inputs/gnn_uncapped")


def score(
    arm: str, t: np.lib.npyio.NpzFile
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    p = (pilot if arm == "F" else job) / f"fit_{arm}/b_123464"
    pred = np.load(p / "predictions.npz")
    end = np.load(p / "epoch16.npz")
    assert np.array_equal(t["perts"], pred["tune_names"])
    assert np.array_equal(pred["tune"], end["adjusted"])
    values = (unit(t["historical"]) * unit(pred["tune"])).sum(1)
    assert values.shape == (82,)
    epochs = lines(p, "epochs.jsonl")
    assert len(epochs) == 16 and abs(values.mean() - epochs[-1]["adjusted"]) < 1e-10
    steps = lines(p, "steps.jsonl")
    assert len(steps) == 224
    check_coefficients(arm, steps)
    stats: dict[str, Any] = dict(
        pearson=float(values.mean()),
        raw=epochs[-1]["raw"],
        effective_donors=epochs[-1]["donors"],
        mass96=float(end["similarity_mass"].mean()),
        hits=int(end["similarity_hits"].sum()),
        ties=int(end["similarity_ties"].sum()),
        clipped=sum(r["clip"] < 1 for r in steps),
        trajectory=[r["adjusted"] for r in epochs],
    )
    if arm != "U":
        assert steps[44]["score_parity"]
        active = steps[44:]
        stats.update(
            nonzero=sum(r["branches"]["retrieval"]["weight"] > 0 for r in active),
            conflicts=sum(
                bool(r["branches"]["retrieval"]["conflicts"]) for r in active
            ),
            median_query_ratio=float(
                np.median(
                    [
                        r["dose"]["query_projection"]["net"]
                        / r["dose"]["query_projection"]["reference"]
                        for r in active
                    ]
                )
            ),
        )
    return values, end["weights"].astype(float), end["similarity_top"], stats


def main() -> None:
    assert (
        hashlib.sha256(truth.read_bytes()).hexdigest()
        == "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d"
    )
    t = np.load(truth)
    runs = {a: score(a, t) for a in "UEF"}
    report: dict[str, Any] = {
        "seed": 123464,
        "split": "TUNE",
        "epoch": 16,
        "queries": 82,
        "arms": {a: v[3] for a, v in runs.items()},
    }
    f, w, top, _ = runs["F"]
    for arm in "UE":
        base, q, prior, _ = runs[arm]
        delta = f - base
        report["F_minus_" + arm] = dict(
            delta=float(delta.mean()),
            wins=int((delta > 0).sum()),
            median=float(np.median(delta)),
            donor_tv=float(np.abs(w - q).sum(1).mean() / 2),
            retained=int((top[:, :, None] == prior[:, None, :]).any(2).sum()),
            slots=int(top.size),
        )
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
