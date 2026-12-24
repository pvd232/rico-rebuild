"""Project the active RICO gene relations onto the fixed public TxPert GAT axis.

The current learned-G model disables PPI messages. Its seven directed gene
relation channels are collapsed without weights, signs or region nodes because
the released GAT uses an unweighted homogeneous graph. No response values or
learned model weights are read by this projection.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Mapping

from rico.domain.mil.serialization import file_sha256
from rico.domain.mil.source_inputs import _regulatory_relations
from rico.identifiers import load_gene_catalog

SOURCE_SHA = {
    "catalog": "5b7aa2c922f5bb46eceb9dafc02621d0c4170b1f2dc16d0ad5c57a62dd4786c2",
    "signed_edges": "70ca5d6376a72b90dad14312ee03019bf44895c0977da68a4d636acba3da6e68",
    "unsigned_edges": "99812673b46d09a748ed5077dc488f1aadcc7a79f8966e60678dc6381f1a73e4",
    "depmap": "233492bdb9ea5652456c46c442c6189946e726d590be9e3ef44c428e9a79f348",
    "node_axis": "7e2be69a204b72349b793cc6723a5f88419f1ca6472ea5e28c5f7d623ee8e23d",
    "partition": "ae6046d75b2552d3395432f5391e07b22c61fcc9c504f8d4304512055bcffa94",
}
RELATIONS = (
    "activation_up",
    "activation_down",
    "repression_up",
    "repression_down",
    "unsigned_up",
    "unsigned_down",
    "depmap",
)


def compile_projection(sources: Mapping[str, Path]) -> dict[str, object]:
    """Use the original RICO relation compiler and unique HGNC identity join."""
    if set(sources) != set(SOURCE_SHA) or any(
        file_sha256(sources[k]) != v for k, v in SOURCE_SHA.items()
    ):
        raise ValueError("RICO graph source or published TxPert axis differs")
    catalog = load_gene_catalog(sources["catalog"])
    ids = [g.hgnc_id for g in catalog.genes]
    labels = {
        name.casefold(): g.hgnc_id
        for g in catalog.genes
        for name in (g.symbol, *g.aliases, g.hgnc_id, g.ensembl_gene_id)
        if name
    }
    with sources["node_axis"].open(newline="") as stream:
        rows = list(csv.reader(stream))
    axis = [r[1] for r in rows[1:]]
    if [int(r[0]) for r in rows[1:]] != list(range(9853)) or len(set(axis)) != 9853:
        raise ValueError("TxPert node ordering differs")
    node_to_hgnc = {
        i: labels[name.casefold()]
        for i, name in enumerate(axis)
        if name.casefold() in labels
    }
    groups: dict[str, list[int]] = {}
    for i, identity in node_to_hgnc.items():
        groups.setdefault(identity, []).append(i)
    # Never guess among aliases mapping into multiple distinct TxPert indices.
    unique = {
        identity: nodes[0] for identity, nodes in groups.items() if len(nodes) == 1
    }
    mapping = {
        i: unique[identity] for i, identity in enumerate(ids) if identity in unique
    }
    relation_sets = _regulatory_relations(sources, labels, ids)
    projected = [
        {
            (mapping[a], mapping[b])
            for a, b in edge_set
            if a in mapping and b in mapping and a != b
        }
        for edge_set in relation_sets
    ]
    partition = json.loads(sources["partition"].read_text())
    axis_idx = {s: i for i, s in enumerate(axis)}
    split_indices = {}
    for key, count in (("fit", 733), ("tune", 82), ("hold", 272)):
        names = partition[key]
        if (
            len(names) != count
            or len(set(names)) != count
            or any(s not in axis_idx for s in names)
        ):
            raise ValueError("Published partition differs from TxPert node axis")
        split_indices[key] = [axis_idx[s] for s in names]
    return {
        "source_sha256": SOURCE_SHA,
        "node_axis": axis,
        "mapped": sorted(mapping.values()),
        "ambiguous_hgnc": sorted(k for k, v in groups.items() if len(v) > 1),
        "rico_catalog_count": len(ids),
        "publisher_gene_nodes": len(axis),
        "control_index": -1,
        "relation_counts_raw": dict(
            zip(RELATIONS, map(len, relation_sets), strict=True)
        ),
        "relation_counts_projected": dict(
            zip(RELATIONS, map(len, projected), strict=True)
        ),
        "edges": [list(e) for e in sorted(set.union(*projected))],
        "split_indices": split_indices,
        "projection": "active directed RICO gene-only edge union; PPI messages and region nodes excluded; sign/type collapsed",
        "response_derived_selection": False,
    }


def main() -> None:
    root = Path.cwd()
    base = root / "inputs/recovered/txpert_graph_transfer"
    sources = {
        k: base
        / (
            "depmap.npz"
            if k == "depmap"
            else "gears_gene_set.csv"
            if k == "node_axis"
            else k + ".json"
        )
        for k in SOURCE_SHA
    }
    sources["partition"] = root / "configs/inputs/txpert_partition.json"
    result = compile_projection(sources)
    path = base / "projection.json"
    path.write_text(json.dumps(result, separators=(",", ":"), sort_keys=True) + "\n")
    print(
        path,
        file_sha256(path),
        {
            k: v
            for k, v in result.items()
            if k
            in (
                "rico_catalog_count",
                "publisher_gene_nodes",
                "relation_counts_raw",
                "relation_counts_projected",
            )
        },
    )
    print(
        "mapped",
        len(result["mapped"]),
        "projected edges",
        len(result["edges"]),
        "ambiguous",
        len(result["ambiguous_hgnc"]),
    )


if __name__ == "__main__":
    main()
