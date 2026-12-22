"""Check the selected checkpoint, optimizer ownership, counters and learning rates."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(folder: Path) -> dict[str, Any]:
    if not __debug__:
        raise RuntimeError("assertions required")
    torch.set_num_threads(1)
    ref = {
        n: h
        for h, n in (
            line.split("  ")
            for line in (folder / "receipt.sha").read_text().splitlines()
        )
    }
    for name, h in ref.items():
        assert Path(name).name == name and digest(folder / name) == h, name

    def load(name: str) -> dict[str, Any]:
        return torch.load(
            folder / name, map_location="cpu", weights_only=True, mmap=True
        )

    ck = load("model.pt")
    state = load("training_snapshot.pt")
    spec = json.loads((folder / "spec.json").read_bytes())
    assert ck["input_manifest_sha256"] == spec["manifest"]
    assert (
        ck["epoch"] == state["completed_epoch"] == 16
        and ck["seed"] == state["seed"] == 123464
    )
    assert ck["model"].keys() == state["model"].keys() and len(ck["model"]) == 196
    for k, v in ck["model"].items():
        t = state["model"][k]
        assert v.dtype == t.dtype and v.shape == t.shape and torch.isfinite(t).all(), k
        assert v.contiguous().numpy().tobytes() == t.contiguous().numpy().tobytes(), k
    final = json.loads((folder / "steps.jsonl").read_text().splitlines()[-1])
    groups = (
        state["optimizer"]["param_groups"] + state["gain_optimizer"]["param_groups"]
    )
    owners = json.loads((folder / "init.json").read_bytes())["owners"]
    assert [g["lr"] for g in groups] == final["lr"]
    assert [len(g["params"]) for g in groups] == [len(names) for names in owners]
    counters = {}
    for kind, n, steps in (
        ("optimizer", 175, 224),
        ("gain_optimizer", 1, 16),
        ("teacher_optimizer", 27, 574),
    ):
        items = state[kind]["state"]
        declared = [j for g in state[kind]["param_groups"] for j in g["params"]]
        assert len(set(declared)) == len(declared) and set(items) <= set(declared)
        assert len(items) == n
        for entry in items.values():
            assert float(entry["step"]) == steps
            assert (
                torch.isfinite(entry["exp_avg"]).all()
                and torch.isfinite(entry["exp_avg_sq"]).all()
            )
            assert (entry["exp_avg_sq"] >= 0).all()
        counters[kind] = [int(v["step"]) for v in items.values()]
    with (
        np.load(folder / "epoch16.npz") as last,
        np.load(folder / "predictions.npz") as predicted,
    ):
        np.testing.assert_array_equal(last["adjusted"], predicted["tune"])
    return dict(
        receipt=digest(folder / "receipt.sha"),
        counters=counters,
        states=len(ck["model"]),
        learning_rates=final["lr"],
        predictions=ref["predictions.npz"],
        model=ref["model.pt"],
        snapshot=ref["training_snapshot.pt"],
        manifest=spec["manifest"],
        checker=digest(Path(__file__)),
    )


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]))))
