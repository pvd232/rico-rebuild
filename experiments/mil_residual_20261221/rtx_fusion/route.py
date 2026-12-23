"""Explore output routing by raw STRING coverage using saved per-query scores."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean


def report(path: Path) -> None:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1062
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        k = row["split"]
        assert k in ("tune", "hold") and row["string_covered"] in ("0", "1")
        groups.setdefault(k, []).append(row)
        if row["string_covered"] == "0":
            groups.setdefault(k + "_missing", []).append(row)
            groups.setdefault(k + "_" + row["gene"], []).append(row)
        if row["selected_eight"] == "1":
            assert k == "hold" and row["string_covered"] == "1"
            groups.setdefault("selected_eight", []).append(row)
    assert (
        len(groups["tune_missing"]) == 6
        and len(groups["hold_missing"]) == 15
        and len(groups["selected_eight"]) == 24
    )
    out: dict[str, dict[str, float]] = {}
    for label, items in groups.items():
        scores = {
            k: mean(float(r[k]) for r in items)
            for k in ("string", "masked", "archived_dual", "dual", "gate")
        }
        for backup in ("archived_dual", "dual", "gate"):
            scores["route_" + backup] = mean(
                float(r["masked" if r["string_covered"] == "1" else backup])
                for r in items
            )
        out[label] = scores
    path.with_name("routing.json").write_text(
        json.dumps(
            {
                "paired_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "scope": "Exploratory output selection. Choose the archived masked-STRING model for covered queries and the designated backup otherwise. No score enters the rule. The two RTX backups mix archived L4 and RTX fits.",
                "means": out,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
