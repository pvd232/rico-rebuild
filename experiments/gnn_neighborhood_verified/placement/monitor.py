"""Audit matched inputs, pilot alarms and completion before expanding."""

import json
import sys
from pathlib import Path
from typing import Any


def lines(d: Path, name: str) -> list[dict[str, Any]]:
    return [json.loads(v) for v in (d / name).read_text().splitlines()]


def check_coefficients(arm: str, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if arm == "F" and row["step"] >= 45:
            branch = row["branches"]["retrieval"]
            assert branch["weight"] == 0.01 * min(1.0, (row["step"] - 44) / 14)
            assert branch["limiting"] == "fixed"
        if any(v["weight"] != v["before"] for v in row["branches"].values()):
            raise ValueError("coefficient changed")


def match(
    arm: str, u: Path, folder: Path, epochs: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    a, b0 = lines(u, "init.json")[0], lines(folder, "init.json")[0]
    if arm in ("G", "H"):
        assert a["initial"].pop("step_weight") != b0["initial"].pop("step_weight")
    assert a == b0
    rows = lines(folder, "steps.jsonl")[: epochs * 14]
    ref = lines(u, "steps.jsonl")[: epochs * 14]
    assert len(rows) == len(ref) == epochs * 14
    for i, (r, b) in enumerate(zip(rows, ref, strict=True), 1):
        assert i == r["step"] and r["hidden_retrieval_max"] == 0
        for k in ("n", "rows", "hidden", "noise", "rng", "rng_end", "lr"):
            assert r[k] == b[k], (i, k)
        if arm in ("G", "H"):
            assert not r["branches"]
            continue
        if i <= 44:
            assert r["total"] == b["total"] and r["delta"] == b["delta"], i
        if i == 1:
            assert r["updated"] == b["updated"] and r["gradient"] == b["gradient"]
    return rows, ref


def check(arm: str, seed: int, epochs: int) -> dict[str, Any]:
    folder = Path("fit_" + arm) / f"b_{seed}"
    u = Path("fit_U") / f"b_{seed}"
    rows, ref = match(arm, u, folder, epochs)
    epochs_run = lines(folder, "epochs.jsonl")[:epochs]
    assert len(epochs_run) == epochs
    alarms = []
    for i, (r, b) in enumerate(
        zip(epochs_run, lines(u, "epochs.jsonl")[:epochs], strict=True)
    ):
        assert r["keys"] == b["keys"] and r["draws"] == b["draws"]
        if i and min(r["unmasked"]["cos"], epochs_run[i - 1]["unmasked"]["cos"]) > 0.98:
            alarms.append(["collapse", i + 1])
        if i and all(
            sum(x["clip"] < 1 for x in rows[j * 14 : j * 14 + 14])
            > 7
            >= sum(x["clip"] < 1 for x in ref[j * 14 : j * 14 + 14])
            for j in (i - 1, i)
        ):
            alarms.append(["clipping", i + 1])
    conflicts = {
        k: sum(bool(x["branches"][k]["conflicts"]) for x in rows[56:70])
        for k in rows[56]["branches"]
    }
    check_coefficients(arm, rows)
    assert all(
        len(r["branches"])
        == (
            {"U": 0, "B": 1, "C": 1, "D": 2, "E": 1, "F": 1, "G": 0, "H": 0}[arm]
            if r["step"] >= 45
            else 0
        )
        for r in rows
    )
    return dict(
        arm=arm,
        seed=seed,
        epochs=epochs,
        alarms=alarms,
        epoch5_conflicts=conflicts,
        step45_seconds=rows[44]["seconds"],
        peak=rows[44]["peak_gib"],
        tune=epochs_run[-1]["adjusted"],
    )


if __name__ == "__main__":
    result = check(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    print(json.dumps(result))
