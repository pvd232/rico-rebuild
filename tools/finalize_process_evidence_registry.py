"""Complete the component-to-source index of an existing audit; no model work."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result = json.loads((a.audit / "cleanup_audit.json").read_text())
    activity = defaultdict(set)
    counts = defaultdict(int)
    source = a.audit / "evidence_registry.jsonl.gz"
    assert sha(source) == result["archive/evidence"]["registry_sha256"]
    target = a.out / source.name
    gene_relations = set(result["active_model"]["gene_relations"][:8])
    with gzip.open(source, "rt") as inp, gzip.open(target, "wt") as out:
        for line in inp:
            row = json.loads(line)
            if row["component"] == "heterogeneous":
                row["asset"] = (
                    "interaction_graph.pt"
                    if row["relation"] == "interaction"
                    else (
                        "relations.pt"
                        if row["relation"] in gene_relations
                        else "regulatory_features.npz"
                    )
                )
            counts[row["asset"]] += 1
            if row["component"] == "activity":
                activity[row["relation"]].add((row["source"], row["target"]))
            out.write(json.dumps(row) + "\n")
    names = list(activity)
    overlap = []
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            common = activity[left] & activity[right]
            if common:
                overlap.append(
                    dict(
                        left=left,
                        right=right,
                        shared_pairs=len(common),
                        examples=sorted(common)[:3],
                    )
                )
    root = Path("/home/machina/rico-controlstate-stopping-experiment")
    paths = {
        "interaction_graph.pt": root
        / "direct_mil_interaction_graph/36632180265-1/interaction_graph.pt",
        "relations.pt": root
        / "direct_mil_ag_relations/36642732215-1/assets/relations.pt",
        "regulatory_features.npz": root
        / "direct_mil_regulatory_graph/36673106677-1/regulatory_assets/regulatory_features.npz",
        "mechanism_graph.npz": root
        / "direct_mil_mechanisms/36715056818-1/mechanism_graph.npz",
    }
    manifest = {
        name: dict(
            path=str(path),
            sha256=sha(path) if path.exists() else None,
            registry_rows=counts[name],
        )
        for name, path in paths.items()
    }
    assert manifest["regulatory_features.npz"]["sha256"] == result["AG_sha256"]
    assert manifest["mechanism_graph.npz"]["sha256"] == result["graph_sha256"]
    result["archive/evidence"].update(
        registry_sha256=sha(target),
        source_assets=manifest,
        activity_cross_relation_overlap=overlap,
        activity_sign_conflicts=len(
            activity.get("omnipath_signaling_positive", set())
            & activity.get("omnipath_signaling_negative", set())
        ),
        registry_scope="Current compiled graph rows and component-to-file lineage. Family64 feature construction and publication-level witnesses in inherited archives remain separate upstream provenance.",
        registry_export_correction="Split the heterogeneous component source label into interaction_graph.pt, relations.pt, or regulatory_features.npz. No graph values or audit scores changed.",
    )
    result["registry_finalization"] = dict(
        revision=os.environ["GITHUB_SHA"],
        run_id=os.environ["GITHUB_RUN_ID"],
        seconds=time.perf_counter() - started,
        original_registry_sha256=sha(source),
        model_evaluations=0,
        training_updates=0,
    )
    (a.out / "cleanup_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print("FINAL_REGISTRY_RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
