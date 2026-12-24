"""Append witnessed P74/GO-CAM expansions to the unchanged native-bank axis."""

from __future__ import annotations

import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from viper import api, execution, storage
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from rico.experiments.p7_gocam_graph import sha

INPUTS = {
    "canonical": (
        "inputs/recovered/p7_gocam_graph/original_native_process.npz",
        "d8b81391edccd5ab8554dd5c55b23d41f77b66f47755b39edc686cd25637ca77",
    ),
    "expanded": (
        "inputs/recovered/p7_gocam_graph/graph.npz",
        "770ccedf78662dceace02becd7f377b4724c0de0fad551ad4998bec2e9285fc6",
    ),
}
SEED_NAMES = ("seed_node", "seed_query", "seed_role", "seed_value")
EDGE_NAMES = (
    "edge_source",
    "edge_target",
    "edge_relation",
    "edge_sign",
    "edge_witness",
)


def seed_records(
    graph: dict[str, np.ndarray], states: set[str]
) -> Counter[tuple[str, int, int, float]]:
    """Compare incidence multisets by state identity, not numerical index."""
    return Counter(
        (str(graph["state_ids"][node]), int(query), int(role), float(value))
        for node, query, role, value in zip(
            *(graph[name] for name in SEED_NAMES), strict=True
        )
        if str(graph["state_ids"][node]) in states
    )


def group_mapping(
    old: dict[str, np.ndarray], expanded: dict[str, np.ndarray], shared: set[str]
) -> dict[int, int]:
    """Prove the overlapping partitions coincide up to numeric group renaming."""
    before = dict(
        zip(old["state_ids"].tolist(), old["process_group"].tolist(), strict=True)
    )
    after = dict(
        zip(
            expanded["state_ids"].tolist(),
            expanded["process_group"].tolist(),
            strict=True,
        )
    )
    pairs = {(int(after[state]), int(before[state])) for state in shared}
    mapping = dict(pairs)
    reverse = {right: left for left, right in pairs}
    if len(mapping) != len(pairs) or len(reverse) != len(pairs):
        raise ValueError("Overlapping canonical partition changed")
    if mapping.get(-1, -1) != -1 or reverse.get(-1, -1) != -1:
        raise ValueError("Canonical unsupported sentinel changed")
    return mapping


def verify_axes(
    old: dict[str, np.ndarray], expanded: dict[str, np.ndarray]
) -> tuple[list[str], list[str]]:
    """Require exact overlap and original incidence preservation."""
    if not np.array_equal(old["hgnc_ids"], expanded["hgnc_ids"]):
        raise ValueError("Native HGNC query axis differs")
    for graph in (old, expanded):
        if not np.array_equal(graph["state_ids"], graph["process_ids"]):
            raise ValueError("State/process axes differ")
    orig = old["state_ids"].astype(str).tolist()
    more = expanded["state_ids"].astype(str).tolist()
    oldset, expandedset = set(orig), set(more)
    if len(oldset) != len(orig) or len(expandedset) != len(more):
        raise ValueError("Duplicate state identity")
    original_only = oldset - expandedset
    if seed_records(old, oldset) != seed_records(expanded, oldset):
        raise ValueError("Original state incidence changed")
    if seed_records(old, original_only):
        raise ValueError("Original-only node has a seed event")
    return orig, more


def verify_merge(
    old: dict[str, np.ndarray],
    expanded: dict[str, np.ndarray],
    graph: dict[str, np.ndarray],
    oldset: set[str],
    expandedset: set[str],
) -> None:
    """Check every original array and both sets of remapped identities."""
    if any(
        not np.array_equal(value, graph[name][: len(value)])
        for name, value in old.items()
    ):
        raise ValueError("Original canonical array prefix changed")
    if seed_records(graph, oldset) != seed_records(old, oldset):
        raise ValueError("Original seed records changed after remapping")
    if seed_records(graph, expandedset - oldset) != seed_records(
        expanded, expandedset - oldset
    ):
        raise ValueError("Expansion seed records changed after remapping")
    edge_identities_match = all(
        graph["state_ids"][graph[name]].tolist()
        == expanded["state_ids"][expanded[name]].tolist()
        for name in ("edge_source", "edge_target")
    )
    if not edge_identities_match:
        raise ValueError("Expansion edge endpoints changed after remapping")


def reconcile(
    old: dict[str, np.ndarray], expanded: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Retain every original native entry and remap only expansion indices."""
    orig, more = verify_axes(old, expanded)
    oldset, expandedset = set(orig), set(more)
    shared = oldset & expandedset
    original_only = oldset - expandedset
    groups = group_mapping(old, expanded, shared)
    suffix = [i for i, state in enumerate(more) if state not in oldset]
    merged_states = orig + [more[i] for i in suffix]
    merged_index = {state: i for i, state in enumerate(merged_states)}
    remap = np.array([merged_index[state] for state in more], dtype=np.int64)
    group_labels = []
    next_group = int(old["process_group"].max()) + 1
    for i in suffix:
        label = int(expanded["process_group"][i])
        if label == -1:
            group_labels.append(-1)
        else:
            if label not in groups:
                groups[label] = next_group
                next_group += 1
            group_labels.append(groups[label])
    graph = dict(old)
    graph["state_ids"] = np.array(merged_states, dtype=str)
    graph["process_ids"] = graph["state_ids"].copy()
    graph["process_group"] = np.concatenate(
        (old["process_group"], np.array(group_labels, dtype=np.int64))
    )
    suffix_mask = np.isin(expanded["seed_node"], np.asarray(suffix, dtype=np.int64))
    for name in SEED_NAMES:
        extra = expanded[name][suffix_mask]
        if name == "seed_node":
            extra = remap[extra]
        graph[name] = np.concatenate((old[name], extra))
    for name in EDGE_NAMES:
        graph[name] = (
            remap[expanded[name]]
            if name in ("edge_source", "edge_target")
            else expanded[name].copy()
        )
    verify_merge(old, expanded, graph, oldset, expandedset)
    return graph, {
        "original_native_states": len(orig),
        "overlapping_states": len(shared),
        "original_only_unseeded_states": sorted(original_only),
        "new_states": len(suffix),
        "merged_states": len(merged_states),
        "original_seed_events": len(old["seed_node"]),
        "added_seed_events": int(suffix_mask.sum()),
        "total_seed_events": len(graph["seed_node"]),
        "original_arrays_prefix_identical": True,
        "original_seed_incidences_identical": True,
        "overlapping_partition_bijective": True,
        "expanded_seed_incidences_identical": True,
        "expanded_edge_endpoints_identical": True,
        "edges": len(graph["edge_source"]),
        "expanded_to_canonical_group_labels": groups,
    }


@build(config=BuildConfig)
def compile_native(context: StageContext[BuildConfig]) -> None:
    """Bind exact original native graph and verified expansion; reject substitution."""
    graphs = {}
    for name, (_, digest) in INPUTS.items():
        raw = context.input_file(name).read_bytes()
        if sha(raw) != digest:
            raise ValueError(f"Source digest differs: {name}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            graphs[name] = {key: archive[key] for key in archive.files}
    graph, report = reconcile(graphs["canonical"], graphs["expanded"])
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        hgnc_ids=graph["hgnc_ids"],
        process_ids=graph["process_ids"],
        state_ids=graph["state_ids"],
        process_group=graph["process_group"],
        seed_node=graph["seed_node"],
        seed_query=graph["seed_query"],
        seed_role=graph["seed_role"],
        seed_value=graph["seed_value"],
        edge_source=graph["edge_source"],
        edge_target=graph["edge_target"],
        edge_relation=graph["edge_relation"],
        edge_sign=graph["edge_sign"],
        edge_witness=graph["edge_witness"],
    )
    context.outputs["graph"].write_bytes(buffer.getvalue())
    report.update(
        canonical_producer="01MACZBK01G64ZC0NK4RFPHM3T",
        expanded_producer="01MAKWG84XGR36NWY127BEHGXV",
        source_sha256={name: digest for name, (_, digest) in INPUTS.items()},
        graph_sha256=sha(buffer.getvalue()),
    )
    context.outputs["audit"].write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )


def main() -> None:
    declaration = stage(
        compile_native,
        stage_id="p7_gocam_native_merge",
        inputs=tuple(
            input(name, path=path, data_role=DataRole.TRAIN)
            for name, (path, _) in INPUTS.items()
        ),
        outputs={
            "graph": output(relative_path="graph.npz", data_role=DataRole.TRAIN),
            "audit": output(relative_path="audit.json", data_role=DataRole.TRAIN),
        },
        file_access="declared",
    )
    with storage.workflow(Path.cwd(), destination="local"):
        result = execution.run(
            plan(stage=declaration, output="graph", framework="numpy", seed=123465)
        )
    api.verify_run(run=result.path)
    print(result.run_id, result.path, flush=True)


if __name__ == "__main__":
    main()
