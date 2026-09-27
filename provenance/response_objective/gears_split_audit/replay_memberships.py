"""Reconstruct authored GEARS simulation splits and verify actual gene-set equality.

This audits source-defined splits; it does not relabel reconstructed memberships
as recovered original W&B figure-run cache files.
"""

from __future__ import annotations
import ast
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources"


def checksum(path):
    """Fingerprint the exact examined artifact bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_splitter(source):
    """Execute only the inspected official DataSplitter and three label helpers."""
    nodes = [
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.ClassDef) and n.name == "DataSplitter"
    ]
    utility = (SOURCES / "gears_0.1.1_utils.py").read_text()
    helpers = [
        n
        for n in ast.parse(utility).body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"parse_single_pert", "parse_combo_pert", "parse_any_pert"}
    ]
    assert len(nodes) == 1 and len(helpers) == 3
    namespace = {"np": np}
    exec(
        compile(
            ast.Module(body=helpers + nodes, type_ignores=[]),
            "pinned_gears_splitter",
            "exec",
        ),
        namespace,
    )
    return namespace["DataSplitter"](None, split_type="simulation")


def partition(splitter, genes, seed):
    """Use the exact authored two-stage call, excluding the shared control label."""
    conditions = [g + "+ctrl" for g in sorted(genes)]
    pool, test, _ = splitter.get_simulation_split(conditions, 0.75, 0.75, seed)
    train, val, _ = splitter.get_simulation_split(pool, 0.9, 0.9, seed)
    result = {
        k: sorted(x.replace("+ctrl", "").replace("ctrl+", "") for x in v)
        for k, v in [("train", train), ("val", val), ("test", test)]
    }
    assert sum(map(len, result.values())) == len(genes)
    assert set(sum(result.values(), [])) == set(genes)
    return result


def main():
    """Compare both observed universes across all five seeds used in the paper figures."""
    manifest = ROOT / "provenance/response_objective/validation82/native_splits.json"
    assert (
        checksum(manifest)
        == "6490a6658cbd407c28bf7a781904a21f5b3ebf5a41b7a44e0621ce4441e7224b"
    )
    native = json.loads(manifest.read_text())
    native = {
        s: set(x.replace("+ctrl", "").replace("ctrl+", "") for x in v if x != "ctrl")
        for s, v in native.items()
    }
    memberships = (
        ROOT
        / "provenance/response_objective/paper_splits/comparison/perturbation_memberships.csv"
    )
    rows = list(csv.DictReader(memberships.open()))
    original = {
        s: {r["perturbation"] for r in rows if r["original_split"] == s}
        for s in ("fit", "tune", "hold")
    }
    prior = json.loads(
        (
            ROOT
            / "provenance/response_objective/paper_splits/comparison/comparison.json"
        ).read_text()
    )
    absent = {
        x.replace("+ctrl", "").replace("ctrl+", "")
        for x in prior["split_audit"]["native"]["unassigned_conditions"]
    }
    assert absent == {"RPS10-NUDT3", "C14orf178", "C7orf26", "SEM1", "FAU"}
    filtered = set.union(*native.values())
    full = filtered | absent
    assert len(filtered) == 1087 and len(full) == 1092
    splitter = official_splitter((SOURCES / "gears_0.1.1_data_utils.py").read_text())
    legacy = official_splitter(
        (SOURCES / "yhr91__GEARS_misc__gears__data_utils.py").read_text()
    )
    output = []
    for label, genes in [
        ("released_filtered_1087", filtered),
        ("native_before_five_exclusions_1092", full),
    ]:
        for seed in range(1, 6):
            p = partition(splitter, genes, seed)
            assert p == partition(legacy, genes, seed)
            q = {s: set(v) for s, v in p.items()}
            output.append(
                {
                    "universe": label,
                    "seed": seed,
                    "counts": {s: len(v) for s, v in p.items()},
                    "test_overlap_released": len(q["test"] & native["test"]),
                    "test_overlap_original_HOLD": len(q["test"] & original["hold"]),
                    "all_roles_equal_released": all(q[s] == native[s] for s in q),
                    "test_equal_original_HOLD": q["test"] == original["hold"],
                    "test_only_relative_original_HOLD": sorted(
                        q["test"] - original["hold"]
                    ),
                    "original_HOLD_only": sorted(original["hold"] - q["test"]),
                    "splits": p,
                }
            )
    assert output[0]["all_roles_equal_released"]
    assert output[5]["test_equal_original_HOLD"]
    contract = {
        "paper_rule": "75% train+validation,25%test; then90%/10% within train+validation",
        "paper_figure_seeds": [1, 2, 3, 4, 5],
        "shared_controls": "train, not counted as treated perturbations",
        "kind": "authored-code reconstruction checked against actual TxPert and RICO memberships",
        "original_figure_cache_files_recovered": False,
        "sources": {p.name: checksum(p) for p in SOURCES.iterdir() if p.is_file()},
        "original_membership_sha256": checksum(memberships),
        "native_split_sha256": checksum(manifest),
        "five_excluded_conditions": sorted(absent),
        "results": output,
    }
    (HERE / "comparison.json").write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            [
                {
                    k: v
                    for k, v in r.items()
                    if k
                    not in (
                        "splits",
                        "test_only_relative_original_HOLD",
                        "original_HOLD_only",
                    )
                }
                for r in output
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
