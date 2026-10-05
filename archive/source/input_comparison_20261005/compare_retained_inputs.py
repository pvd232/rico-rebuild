"""Compare source rebuilds against tensors consumed by the current MIL benchmark."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import ArrayLike

from rico.domain.joint_response_graph import RELATIONS
from rico.identifiers import load_gene_catalog

RUNS = {
    "genept": ("model_mil_genept_source_rebuild", "01M46F8NPC1QZTVYZE1WVP5SNC"),
    "ppi112": ("model_mil_interaction_source_rebuild", "01M46N1WB9R8JTNFXKKQ7N4APV"),
    "family": ("model_family_source_rebuild", "01M46DJBB2WKH7BY8VT9C75253"),
    "control": (
        "model_control_modern_annotation_source_rebuild",
        "01M46S92AHH9H11GW3DY24P4C5",
    ),
    "geometry": ("model_response_source_rebuild_1500", "01M46BEF65VCJXB5P0W8XJR39Q"),
    "regulatory": (
        "model_mil_regulatory_evidence_source_rebuild",
        "01M46P3SHXS6W23HQK2KYQQ2PT",
    ),
    "depmap": ("model_mil_depmap_source_rebuild", "01M46NXR43MMTYANDRNRFHA2ES"),
    "process": ("model_mil_process_source_rebuild", "01M46RZ2E7HA3R6TXT7CQHFFSM"),
    "curated": ("model_mil_regulation_source_rebuild", "01M46N21Y6B27MBTF44G6NR80E"),
}


def artifact(root: Path, label: str, filename: str) -> Path:
    """Require exactly one named artifact from an independently retained producing run."""
    experiment, run = RUNS[label]
    matches = list(
        (
            root / "experiments" / experiment / "runs/canonical" / run / "artifacts"
        ).rglob(filename)
    )
    if len(matches) != 1:
        raise ValueError(f"Expected one {label}/{filename}: {matches}")
    return matches[0]


def array(value: object) -> np.ndarray:
    """Read numeric tensor values on CPU without modifying the saved input."""
    return (
        value.detach().cpu().numpy()
        if isinstance(value, torch.Tensor)
        else np.asarray(cast(ArrayLike, value))
    )


def compare(left: object, right: object) -> dict[str, Any]:
    """Retain exactness and absolute error for the full named tensor, never a sample."""
    a, b = array(left), array(right)
    result: dict[str, Any] = {
        "shape": list(a.shape),
        "reference_shape": list(b.shape),
        "same_shape": a.shape == b.shape,
        "same_dtype": a.dtype == b.dtype,
        "exact": bool(np.array_equal(a, b)),
    }
    if a.shape != b.shape:
        return result
    result["changed_entries"] = int(np.count_nonzero(a != b))
    if a.dtype.kind in "fiu" and b.dtype.kind in "fiu":
        delta = a.astype(np.float64) - b.astype(np.float64)
        result.update(
            max_abs_difference=float(np.max(np.abs(delta), initial=0)),
            mean_abs_difference=float(np.abs(delta).mean()) if delta.size else 0.0,
            rms_difference=float(np.sqrt(np.square(delta).mean()))
            if delta.size
            else 0.0,
        )
    return result


def rows(source: list[str], target: list[str]) -> list[int]:
    """Require the same unique identities before changing row order."""
    if (
        len(set(source)) != len(source)
        or len(set(target)) != len(target)
        or set(source) != set(target)
    ):
        raise ValueError("Gene identity sets differ")
    lookup = {identity: index for index, identity in enumerate(source)}
    return [lookup[identity] for identity in target]


def gene_edges(episodes: dict[str, Any]) -> list[set[tuple[str, str]]]:
    """Decode the benchmark's incoming root edges into HGNC identities by relation."""
    ids = episodes["regulatory"]["hgnc_ids"]
    nodes, node_offsets = map(array, episodes["node_table"])
    first, first_offsets = map(array, episodes["first_table"])
    fields, edge_offsets = episodes["edge_tables"][1]
    src, _, _, _, relation = map(array, fields)
    offsets = array(edge_offsets)
    result = [set() for _ in RELATIONS]
    for root, identity in enumerate(ids):
        lo, hi = int(offsets[root]), int(offsets[root + 1])
        source_nodes = nodes[
            int(node_offsets[root]) + first[int(first_offsets[root]) + src[lo:hi]]
        ]
        for source, r in zip(source_nodes, relation[lo:hi], strict=True):
            if r < len(RELATIONS):
                result[int(r)].add((ids[int(source)], identity))
    return result


def edge_report(
    actual: set[tuple[str, str]], expected: set[tuple[str, str]]
) -> dict[str, Any]:
    """Count every changed edge and include bounded examples of missing and added pairs."""
    return {
        "exact": actual == expected,
        "actual_edges": len(actual),
        "reference_edges": len(expected),
        "missing_edges": len(expected - actual),
        "added_edges": len(actual - expected),
        "missing_examples": sorted(expected - actual)[:10],
        "added_examples": sorted(actual - expected)[:10],
    }


def process_seeds(graph: dict[str, Any]) -> dict[tuple[str, str, int], float]:
    """Keep only process-state exposures consumed by the model's zero-depth readout."""
    states = list(graph["state_ids"])
    selected = set(graph.get("process_ids", []))
    groups = array(graph["process_group"])
    ids = list(graph["hgnc_ids"])
    result: dict[tuple[str, str, int], float] = {}
    for query, node, role, value in zip(
        *(
            array(graph[name])
            for name in ("seed_query", "seed_node", "seed_role", "seed_value")
        ),
        strict=True,
    ):
        if states[int(node)] in selected or groups[int(node)] >= 0:
            key = (ids[int(query)], states[int(node)], int(role))
            result[key] = result.get(key, 0.0) + float(value)
    return result


def main() -> None:
    """Compare every completed component and retain differences before any training."""
    root = Path.cwd()
    torch.set_num_threads(4)
    old_path = Path("/tmp/rico-baseline-input-probe/response_data.pt")
    old_state_path = Path("/tmp/rico-baseline-input-probe/dependency.pt")
    old = torch.load(old_path, map_location="cpu", weights_only=True)["data"]
    old_state = torch.load(old_state_path, map_location="cpu", weights_only=True)
    episodes = old["episodes"]
    old_ids = list(episodes["regulatory"]["hgnc_ids"])
    flat_ids = [""] * len(old["identity"])
    for split, indices in old["split_rows"].items():
        for row, root_row in zip(
            array(indices).tolist(),
            array(episodes["roots"][split]).tolist(),
            strict=True,
        ):
            flat_ids[row] = old_ids[root_row]
    if len(set(flat_ids)) != len(flat_ids) or not all(flat_ids):
        raise ValueError("Incomplete benchmark identity-row mapping")
    report: dict[str, Any] = {
        "benchmark": {
            "model_pointer": "models/direct_mil.json",
            "response_data_sha256": hashlib.file_digest(
                old_path.open("rb"), "sha256"
            ).hexdigest(),
            "dependency_sha256": hashlib.file_digest(
                old_state_path.open("rb"), "sha256"
            ).hexdigest(),
        },
        "components": {},
    }
    components = report["components"]
    text = torch.load(
        artifact(root, "genept", "genept64.pt"), map_location="cpu", weights_only=True
    )
    components["genept"] = compare(
        text["features"][rows(text["hgnc_ids"], old_ids)], episodes["text"]
    )
    components["genept"]["rebuild_fit_count"] = len(text["fit_hgnc_ids"])
    interaction = torch.load(
        artifact(root, "ppi112", "ppi112.pt"), map_location="cpu", weights_only=True
    )
    ppi = interaction["features"][rows(interaction["hgnc_ids"], flat_ids)]
    factor = float(
        1
        / np.sqrt(
            np.mean(ppi[old["split_rows"]["fit"]].numpy().astype(np.float64) ** 2)
        )
    )
    components["ppi112"] = compare((ppi * factor).float(), old["identity"][:, 64:])
    components["ppi112"].update(
        rebuild_scalar=factor,
        reference_scalar=old["interaction_scalar"],
        rebuild_fit_count=len(interaction["fit_hgnc_ids"]),
    )
    family = torch.load(
        artifact(root, "family", "main_family64.pt"),
        map_location="cpu",
        weights_only=True,
    )
    components["family64"] = compare(
        family["family"][rows(family["hgnc_ids"], flat_ids)], old_state["family"]
    )
    geometry = torch.load(
        artifact(root, "geometry", "response_geometry.pt"),
        map_location="cpu",
        weights_only=True,
    )["state"]
    components["response_geometry"] = {
        name: compare(value, old_state[name])
        for name, value in geometry.items()
        if name in old_state and isinstance(value, torch.Tensor)
    }
    control = torch.load(
        artifact(root, "control", "components.pt"),
        map_location="cpu",
        weights_only=True,
    )
    components["control"] = {
        name: {
            split: compare(value, old_state[name][split])
            for split, value in control[name].items()
        }
        for name in ("control", "shift", "control_model")
    }
    components["control"]["control_family"] = compare(
        control["control_family"][rows(family["hgnc_ids"], flat_ids)],
        old_state["control_family"],
    )
    with np.load(
        artifact(root, "regulatory", "regulatory_features.npz"), allow_pickle=False
    ) as z:
        new = {name: z[name] for name in z.files}
    new_ids = new["hgnc_ids"].astype(str).tolist()
    old_assets = episodes["regulatory"]
    components["regulatory"] = {
        name: compare(value, old_assets[name])
        for name, value in new.items()
        if name in old_assets
        and name not in ("hgnc_ids", "names", "occupancy_gene", "edge_genes")
    }
    for name in ("occupancy_gene", "edge_genes"):
        components["regulatory"][name] = compare(
            np.asarray(new_ids)[new[name]], np.asarray(old_ids)[array(old_assets[name])]
        )
    components["regulatory"]["same_gene_axis"] = new_ids == old_ids
    reference_edges = gene_edges(episodes)
    with np.load(
        artifact(root, "depmap", "depmap_relation.npz"), allow_pickle=False
    ) as z:
        ids = z["hgnc_ids"].astype(str)
        pairs = {
            (str(ids[int(a)]), str(ids[int(b)])) for a, b in z["relation_depmap"].T
        }
    components["depmap"] = edge_report(pairs, reference_edges[7])
    with np.load(
        artifact(root, "process", "process_exposures.npz"), allow_pickle=False
    ) as z:
        processes = {name: z[name] for name in z.files}
    expected = process_seeds(old["mechanism_graph"])
    actual = process_seeds(processes)
    common = sorted(set(expected) & set(actual))
    components["process"] = {
        "same_seed_identities": set(expected) == set(actual),
        "actual_seed_keys": len(actual),
        "reference_seed_keys": len(expected),
        "missing": len(set(expected) - set(actual)),
        "added": len(set(actual) - set(expected)),
        "values": compare(
            [actual[key] for key in common], [expected[key] for key in common]
        ),
    }
    signed = json.loads(artifact(root, "curated", "signed_edges.json").read_bytes())[
        "edges"
    ]
    unsigned = json.loads(
        artifact(root, "curated", "unsigned_edges.json").read_bytes()
    )["edges"]
    catalog_path = next(
        (
            root
            / "experiments/model_control_source_rebuild/runs/canonical/01M46N1WAZZA5MTVKR9Y30117Q"
        ).rglob("catalog.json"),
        None,
    )
    if catalog_path is None:
        catalog_path = (
            root
            / ".viper/cache/verified-objects/5b/5b7aa2c922f5bb46eceb9dafc02621d0c4170b1f2dc16d0ad5c57a62dd4786c2"
        )
    catalog = load_gene_catalog(catalog_path)
    labels = {
        label: gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases, gene.hgnc_id)
        if label
    }
    labels.update(
        {
            gene.ensembl_gene_id: gene.hgnc_id
            for gene in catalog.genes
            if gene.ensembl_gene_id
        }
    )
    claims: dict[tuple[str, str], set[int]] = {}
    for edge in signed + unsigned:
        a, b = labels.get(edge["source_gene"]), labels.get(edge["target_gene"])
        if a is not None and b is not None and a != b:
            signs = claims.setdefault((a, b), set())
            if "sign" in edge:
                signs.add(int(edge["sign"]))
    actual_relations = [set() for _ in range(7)]
    for pair, signs in claims.items():
        relation = 1 if signs == {1} else 3 if signs == {-1} else 5
        actual_relations[relation].add(pair)
        actual_relations[relation + 1].add(pair[::-1])
    components["curated"] = {
        RELATIONS[r]: edge_report(actual_relations[r], reference_edges[r])
        for r in range(1, 7)
    }
    destination = root / "source_rebuild_comparison_current.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
