"""Freeze the paired follow-up only after collecting all original VIPER receipts."""

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from viper import artifact

from experiments.gnn_neighborhood_verified import phase1_viper as controller
from experiments.gnn_neighborhood_verified.rtx import phase1 as p
from experiments.gnn_neighborhood_verified.rtx.refine import recipes


def collect(store: Path, key: str, revision: str) -> dict[str, Any]:
    """Reopen the VIPER artifact and compare it with the controller copy."""
    local = p.read(store / f"{key}.json")
    run_id = local.pop("run")
    stage = "import_fit" if "archive" in local["request"] else "dispatch_fit"
    data = json.loads(artifact(run_id, "receipt", stage=stage).read_bytes())
    p.ensure(data == local and data["request"]["trial"] == p.trial(key, revision), key)
    files = data["evidence"]
    p.ensure(data["scores"] == controller.verify(key, files, revision), key)
    if stage == "dispatch_fit":
        remote = json.loads(files["remote.json"])
        p.ensure(
            remote["uri"].endswith(f"/{revision}/{key}/{remote['sha256']}.tar"), key
        )
    return dict(run=run_id, files=files, scores=data["scores"])


def signature(files: dict[str, str]) -> str:
    """Compare order, donor hiding, noise and RNG across the 448 updates."""
    rows = files[p.DATA + "/steps.jsonl"].splitlines()
    return controller.digest(
        json.dumps(
            [
                [row[name] for name in ("rows", "hidden", "noise", "rng")]
                for row in map(json.loads, rows)
            ],
            sort_keys=True,
        )
    )


def report(store: Path, keys: list[str], revision: str) -> dict[str, Any]:
    """Check pairing against G and save the complete checkpoint surface."""
    ref = collect(controller.STORE, p.CONTROL, controller.REV)
    reference = signature(ref["files"])
    baseline = max(score["adjusted"] for score in ref["scores"])
    records = {}
    for key in keys:
        row = collect(store, key, revision)
        p.ensure(signature(row.pop("files")) == reference, key)
        best = max(row["scores"], key=lambda item: item["adjusted"])
        records[key] = dict(**row, **best, gain=best["adjusted"] - baseline)
    p.ensure(len({r["run"] for r in records.values()}) == len(keys), "duplicate run")
    result = dict(sorted(records.items(), key=lambda pair: -pair[1]["adjusted"]))
    (store / "ranking.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(
        len(records),
        "paired fits",
        next(iter(result)),
        next(iter(result.values()))["adjusted"],
    )
    return result


def freeze() -> None:
    """Pin the training bundle, first-stage evidence and all follow-up recipes."""
    first = report(controller.STORE, list(p.grid()), controller.REV)
    p.ensure(next(iter(first)) == "d1-r3000", "reassess search boundary")
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p.ensure(
        not subprocess.check_output(
            ["git", "status", "--porcelain", "--", str(p.CODE)]
        ),
        "dirty trainer",
    )
    root = p.HOME / "phase2" / rev
    root.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        p.payload(Path(folder), rev)
    (root / "stage.sha").write_text(p.sha(root / "stage.tgz"))
    (root / "manifest.json").write_text(
        json.dumps({k: p.trial(k, rev) for k in recipes()}, indent=2)
    )
    (root / "parents.json").write_text(
        json.dumps({k: r["run"] for k, r in first.items()})
    )
    print(root)


if __name__ == "__main__":
    freeze()
