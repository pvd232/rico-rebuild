import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

from experiments.process_readout.diagnostics import run

p = Path(os.environ["A"])
a = p.parent


def sha(f: Path) -> str:
    with open(f, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fit(k: str) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    if k in ["F4", "M4", "Full", "RNA"]:
        q = {"F4": "functional", "M4": "machinery", "Full": "full", "RNA": "rna"}[k]
        if q in ["functional", "full"]:
            if not (Path("inputs") / q).exists():
                with tarfile.open(a / (q + ".tgz")) as t:
                    t.extractall("inputs", filter="data")
            folder = Path("inputs") / q
        else:
            folder = a / "scores" / q
    else:
        root = (
            p / ("arms" if k in ["P1", "P2"] else "fields") if k.startswith("P") else p
        )
        folder = root / "scores" / k
    if (Path("..") / "recovered" / k / "complete").exists():
        folder = Path("..") / "recovered" / k
    transfer = Path("../small") / ("channels" if k.startswith("P") else "") / k
    if (transfer / "trial.json").exists():
        folder = transfer
    spec = json.loads((folder / "trial.json").read_text())
    b = folder / ("b_" + str(spec["seed"]))
    for row in (b / "receipt.sha").read_text().splitlines():
        h, n = row.split()
        if (b / n).is_file():
            assert sha(b / n) == h
    tr = json.loads((b / "training.json").read_text())
    assert tr["HOLD_outcome_access"] is False
    logs = [json.loads(x) for x in (b / "epochs.jsonl").read_text().splitlines()]
    assert len(logs) == 16 and len((b / "steps.jsonl").read_text().splitlines()) == 224
    assert np.array_equal(
        np.load(b / "predictions.npz")["tune_names"],
        np.load(p / "g/corrected/work/M/tune_truth.npz")["perts"],
    )
    return b, spec, logs


def checkpoint_hash(b: Path) -> str:
    expected = {
        row.split()[1]: row.split()[0]
        for row in (b / "receipt.sha").read_text().splitlines()
    }
    assert sha(b / "predictions.npz") == expected["predictions.npz"]
    return expected["model-16.pt"]


def collect(k: str) -> None:
    b, spec, logs = fit(k)
    seed = spec["seed"]
    if seed == 123464:
        base = a / "src/baseline16.npz"
        ref = [
            json.loads(x) for x in (a / "src/reference.jsonl").read_text().splitlines()
        ]
    else:
        bb, _, ref = fit("B" + str(seed)[-1])
        base = bb / "epoch16.npz"
    assert [r["draws"] for r in logs] == [r["draws"] for r in ref[:16]]
    meta = dict(
        arm=k,
        seed=seed,
        logged=logs[-1]["adjusted"],
        trial=spec,
        model=checkpoint_hash(b),
        baseline=sha(base),
        receipt=sha(b / "receipt.sha"),
    )
    np.savez(
        "inputs/process_readout/" + k + ".npz",
        metadata=json.dumps(meta),
        target=np.load(p / "g/corrected/work/M/tune_truth.npz")["historical"],
        baseline=np.load(base)["adjusted"],
        candidate=np.load(b / "predictions.npz")["tune"],
    )
    run(k)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        collect(k)
