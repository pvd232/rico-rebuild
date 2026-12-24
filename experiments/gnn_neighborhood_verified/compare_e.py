"""Compare paired U and E outcomes on TUNE. Run from the repository root."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

here = Path(__file__).parent
job = Path("inputs/gnn_retrieval")
truth = (
    Path.home() / "Library/Application Support/RICO/string112-1221-2106/refs/tune.npz"
)


def unit(a: np.ndarray) -> np.ndarray:
    x = a.astype(np.float64)
    x -= x.mean(1, keepdims=True)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main() -> None:
    assert (
        hashlib.sha256(truth.read_bytes()).hexdigest()
        == "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d"
    )
    t = np.load(truth)
    scores = {}
    weights = {}
    report: dict[str, Any] = {"seed": 123464, "split": "TUNE", "queries": 82}
    for arm in ("U", "E"):
        p = job / f"fit_{arm}/b_123464"
        pred = np.load(p / "predictions.npz")
        assert np.array_equal(t["perts"], pred["tune_names"])
        end = np.load(p / "epoch16.npz")
        assert np.array_equal(pred["tune"], end["adjusted"])
        scores[arm] = (unit(t["historical"]) * unit(pred["tune"])).sum(1)
        assert scores[arm].shape == (82,)
        epochs = [json.loads(s) for s in (p / "epochs.jsonl").read_text().splitlines()]
        assert len(epochs) == 16
        value = float(scores[arm].mean())
        assert abs(value - epochs[-1]["adjusted"]) < 1e-10
        weights[arm] = end["weights"].astype(float)
        report[arm] = dict(
            pearson=value,
            raw=epochs[-1]["raw"],
            effective_donors=epochs[-1]["donors"],
            top16_hits=float(end["similarity_hits"].mean()),
            mass96=float(end["similarity_mass"].mean()),
            adjusted_mass96=float(end["adjusted_weights_mass"].mean()),
            epoch_scores=[r["adjusted"] for r in epochs],
        )
    delta = scores["E"] - scores["U"]
    rows = [
        json.loads(line)
        for line in (job / "fit_E/b_123464/steps.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 224 and rows[44]["score_parity"]
    active = rows[44:]
    report.update(
        delta=float(delta.mean()),
        wins=int((delta > 0).sum()),
        median_delta=float(np.median(delta)),
        mean_donor_tv=float(np.abs(weights["E"] - weights["U"]).sum(1).mean() / 2),
        first_head_norms=active[0]["head_norms"],
        nonzero_steps=sum(r["branches"]["retrieval"]["weight"] > 0 for r in active),
        conflict_steps=sum(
            bool(r["branches"]["retrieval"]["conflicts"]) for r in active
        ),
    )
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
