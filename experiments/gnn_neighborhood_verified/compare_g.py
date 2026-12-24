"""Score G vs U at the fixed endpoint and audit the annotation support mask."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .compare_e import truth, unit
from .placement.monitor import lines, match

job = Path("inputs/gnn_init")


def audit_weights(p: Path) -> tuple[torch.Tensor, torch.Tensor]:
    w = torch.load(p / "initial.pt", weights_only=True, map_location="cpu")[
        "step_weight"
    ]
    v = torch.load(p / "model.pt", weights_only=True, map_location="cpu")["model"][
        "step_weight"
    ]
    assert w.shape == v.shape == (6766, 256)
    inactive = w.abs().amax(1) == 0
    assert int(inactive.sum()) == 403
    assert torch.equal(inactive, v.abs().amax(1) == 0)
    return w, inactive


def main() -> None:
    assert (
        hashlib.sha256(truth.read_bytes()).hexdigest()
        == "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d"
    )
    t = np.load(truth)
    folders = {a: job / f"fit_{a}/b_123464" for a in "UG"}
    match("G", folders["U"], folders["G"], 16)
    u, mask = audit_weights(folders["U"])
    g, other = audit_weights(folders["G"])
    assert torch.equal(mask, other) and not torch.equal(u, g)
    scores = {}
    weights = {}
    report: dict[str, Any] = dict(
        seed=123464, split="TUNE", epoch=16, queries=82, zero_rows=int(mask.sum())
    )
    for arm, p in folders.items():
        pred = np.load(p / "predictions.npz")
        result = np.load(p / "epoch16.npz")
        assert np.array_equal(t["perts"], pred["tune_names"])
        assert np.array_equal(pred["tune"], result["adjusted"])
        scores[arm] = (unit(t["historical"]) * unit(pred["tune"])).sum(1)
        assert scores[arm].shape == (82,)
        epochs = lines(p, "epochs.jsonl")
        assert len(epochs) == 16
        pearson = float(scores[arm].mean())
        assert abs(pearson - epochs[-1]["adjusted"]) < 1e-10
        weights[arm] = result["weights"].astype(float)
        report[arm] = dict(
            pearson=pearson,
            raw=epochs[-1]["raw"],
            effective_donors=epochs[-1]["donors"],
            mass96=float(result["similarity_mass"].mean()),
            hits=int(result["similarity_hits"].sum()),
            trajectory=[e["adjusted"] for e in epochs],
        )
    delta = scores["G"] - scores["U"]
    report.update(
        delta=float(delta.mean()),
        median=float(np.median(delta)),
        wins=int((delta > 0).sum()),
        donor_tv=float(np.abs(weights["G"] - weights["U"]).sum(1).mean() / 2),
    )
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
