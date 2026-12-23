"""Check the original deterministic L4 run before changing the student."""

import json
from pathlib import Path
from typing import Any

import numpy as np


def check(path: Path, expected: Path) -> dict[str, Any]:
    tr = json.loads((path / "training.json").read_text())
    old = json.loads((expected / "training.json").read_text())
    assert tr["deterministic_algorithms"] and not tr["HOLD_outcome_access"]
    assert tr["completed_passes"] == tr["selected_epoch"] == len(tr["history"]) == 16
    assert tr["selection"]["rule"] == "fixed_epoch_16"
    assert (
        len(tr["teacher_history"]) == 41
        and tr["history"][-1]["learning_rate_multiplier"] == 0.775
    )
    for k in [
        "teacher_initial_sha256",
        "teacher_history",
        "basis_sha256",
        "seed",
        "initialization",
    ]:
        assert tr[k] == old[k], k
    for a, b in zip(tr["history"], old["history"], strict=True):
        for k in (
            "stream_sha256",
            "epoch",
            "losses",
            "metrics",
            "learning_rate_multiplier",
        ):
            assert a[k] == b[k], (a["epoch"], k, a[k], b[k])
    report = dict(
        seed=tr["seed"],
        epochs=16,
        matched_streams=16,
        teacher_epochs=41,
        steps_from_batches=16 * ((1703 + 127) // 128),
        lr_fraction=0.775,
    )
    ref = np.load(expected / "baseline.npz")
    for name, key in [("tune_predictions", "prediction"), ("predictions", "tune")]:
        y = np.load(path / (name + ".npz"))[key]
        assert y.shape == (82, 5000) and np.isfinite(y).all()
        np.testing.assert_array_equal(y, ref[key])
        report[key + "_max_abs"] = float(np.max(np.abs(y - ref[key])))
    return report


if __name__ == "__main__":
    root = Path.cwd()
    result = check(root / "string/b_123464", root)
    print(result)
    (root / "parity.json").write_text(json.dumps(result, indent=2))
