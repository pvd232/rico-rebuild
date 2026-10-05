"""Pin the official TxPert GO graph and map its edges to the current catalog."""

import csv
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path("/home/machina/rico-controlstate-stopping-experiment")
SOURCE = ROOT / "unified_public_sources/txpert_go_top_50.csv"
OUT = ROOT / "unified_identity_extra_relations"
CATALOG = Path("/home/machina/rico/inputs/regenerated/gene_catalog.json")
URL = "https://raw.githubusercontent.com/valence-labs/TxPert/main/data/graphs/go/go_top_50.csv"
BLOB = "db0cd5ebe75ffed685f32caf6bf5bf40d37a7e8b"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        urllib.request.urlretrieve(URL, SOURCE)
    raw = SOURCE.read_bytes()
    actual_blob = hashlib.sha1(
        b"blob " + str(len(raw)).encode() + b"\0" + raw
    ).hexdigest()
    if actual_blob != BLOB:
        raise ValueError("The upstream GO graph changed; require pinned bytes")
    genes = json.loads(CATALOG.read_text())["genes"]
    direct = {g["symbol"]: i for i, g in enumerate(genes)}
    aliases = {}
    for i, gene in enumerate(genes):
        for alias in gene.get("aliases", []):
            aliases.setdefault(alias, set()).add(i)

    def resolve(symbol):
        if symbol in direct:
            return direct[symbol], False
        candidates = aliases.get(symbol, set())
        return (next(iter(candidates)), True) if len(candidates) == 1 else (None, False)

    edges, counts, alias_used = {}, {}, set()
    with SOURCE.open() as f:
        for row in csv.DictReader(f):
            counts["source_rows"] = counts.get("source_rows", 0) + 1
            src, sa = resolve(row["source"])
            dst, da = resolve(row["target"])
            if src is None or dst is None:
                counts["outside_or_ambiguous_catalog"] = (
                    counts.get("outside_or_ambiguous_catalog", 0) + 1
                )
                continue
            if src == dst:
                counts["self_edges_removed"] = counts.get("self_edges_removed", 0) + 1
                continue
            weight = float(row["importance"])
            if not np.isfinite(weight) or weight <= 0:
                counts["nonpositive_or_nonfinite_removed"] = (
                    counts.get("nonpositive_or_nonfinite_removed", 0) + 1
                )
                continue
            if sa:
                alias_used.add((row["source"], genes[src]["symbol"]))
            if da:
                alias_used.add((row["target"], genes[dst]["symbol"]))
            edges[(src, dst)] = max(edges.get((src, dst), 0), weight)
    ordered = sorted(edges)
    edge_index = np.asarray(ordered, np.int64).T
    weights = np.asarray([edges[e] for e in ordered], np.float32)
    np.savez_compressed(
        OUT / "go_relation.npz",
        hgnc_ids=np.array([g["hgnc_id"] for g in genes]),
        relation_go=edge_index,
        go_prior_weight=weights,
    )
    degree = np.bincount(edge_index[1], minlength=len(genes))
    metadata = {
        "source_url": URL,
        "source_git_blob": BLOB,
        "source_sha256": sha(SOURCE),
        "source_bytes": len(raw),
        "catalog_sha256": sha(CATALOG),
        "source": "Official TxPert GO top-50 Jaccard graph",
        "construction": "Restrict official source/target rows to the canonical2057 target catalog; exact approved symbols first, then unambiguous aliases; remove self and nonpositive edges; collapse duplicate directed pairs by maximum prior weight",
        "operator": "Retain source->target direction of official top50 incoming-neighbor selection; graph attention learns edge weights without multiplying fixed Jaccard values",
        "weights_retained_for_provenance": True,
        "response_labels_used": False,
        "nodes": len(genes),
        "directed_edges": len(ordered),
        "isolated_incoming": int((degree == 0).sum()),
        "alias_mappings": sorted(alias_used),
        "counts": counts,
        "artifact_sha256": sha(OUT / "go_relation.npz"),
    }
    (OUT / "go_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
