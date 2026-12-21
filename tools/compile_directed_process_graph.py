"""Witnessed directed process graph, canonical intervention seeds and FIT sharing.

Requires the pinned process_v1 archive. Never opens response arrays. Reaction
production/consumption is a candidate activity dependency, not a flux estimate.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tools.compile_process_interventions import CHANNELS, PhysicalLoss, read_rows, sha

RELATIONS = (
    "product_to_input_unknown",
    "product_to_catalyst",
    "product_to_activator",
    "product_to_inhibitor",
)


def directed_sides(row: dict[str, Any]) -> tuple[list[str], list[str]]:
    refs = row["refs"]
    direction = row["values"].get("conversionDirection", ["LEFT-TO-RIGHT"])[0]
    if direction == "REVERSIBLE":
        return [], []
    left, right = refs.get("left", []), refs.get("right", []) + refs.get("product", [])
    if direction == "RIGHT-TO-LEFT":
        left, right = right, left
    return left, right


def refine_groups(
    seed_columns: Sequence[Sequence[tuple[int, int, float]]],
    source: np.ndarray,
    target: np.ndarray,
    relation: np.ndarray,
    kinds: Sequence[str],
    steps: int = 2,
) -> np.ndarray:
    """Tie states with identical FIT inputs and typed incoming computation trees.

    Shared role/edge parameters make these states equal on FIT through the
    declared unroll depth. Process identities stay distinct during propagation.
    """
    keys = [(kind, tuple(column)) for kind, column in zip(kinds, seed_columns)]

    def colors(values: Sequence[Hashable]) -> np.ndarray:
        seen = {}
        return np.array(
            [seen.setdefault(value, len(seen)) for value in values], np.int64
        )

    initial = colors(keys)
    previous = initial
    indegree = np.bincount(target, minlength=len(kinds))
    for _ in range(steps):
        incoming = [Counter() for _ in kinds]
        for s, t, r in zip(source, target, relation):
            incoming[t][int(r), int(previous[s])] += 1
        signatures = []
        for i, groups in enumerate(incoming):
            normalized = []
            for (r, parent), count in sorted(groups.items()):
                factor = math.gcd(count, int(indegree[i]))
                normalized.append(
                    (r, parent, count // factor, int(indegree[i]) // factor)
                )
            signatures.append((int(initial[i]), tuple(normalized)))
        previous = colors(signatures)
    return previous


def rewire(
    source: np.ndarray,
    target: np.ndarray,
    relation: np.ndarray,
    strata: Sequence[Hashable],
    supported: np.ndarray,
    seed: int = 58013,
) -> tuple[np.ndarray, dict[str, int]]:
    """Typed degree-preserving swaps among supported readout states only."""
    rng = np.random.default_rng(seed)
    shuffled = target.copy()
    groups = defaultdict(list)
    for i, (s, t, r, stratum) in enumerate(zip(source, target, relation, strata)):
        if supported[s] and supported[t]:
            groups[(int(r), stratum)].append(i)
    pairs = {(int(s), int(t), int(r)) for s, t, r in zip(source, target, relation)}
    swaps = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        choices = rng.integers(0, len(indices), size=(8 * len(indices), 2))
        for a, b in choices:
            i, j = indices[a], indices[b]
            s, t, u, v, r = (
                int(source[i]),
                int(shuffled[i]),
                int(source[j]),
                int(shuffled[j]),
                int(relation[i]),
            )
            if (
                s == u
                or t == v
                or s == v
                or u == t
                or (s, v, r) in pairs
                or (u, t, r) in pairs
            ):
                continue
            pairs.remove((s, t, r))
            pairs.remove((u, v, r))
            pairs.add((s, v, r))
            pairs.add((u, t, r))
            shuffled[i], shuffled[j] = v, t
            swaps += 1
    for r in range(len(RELATIONS)):
        keep = relation == r
        np.testing.assert_array_equal(
            np.bincount(target[keep], minlength=len(supported)),
            np.bincount(shuffled[keep], minlength=len(supported)),
        )
    return shuffled, dict(
        swaps=swaps,
        eligible_edges=sum(map(len, groups.values())),
        changed_edges=int(sum(shuffled != target)),
        total_edges=len(target),
    )


def _compile_reaction_roles(
    active: dict[str, str],
    consumers: dict[str, list[tuple[str, int, str]]],
    controls: dict[str, list[dict[str, Any]]],
    counters: Counter[str],
    producers: dict[str, set[str]],
    records: dict[str, dict[str, Any]],
    seed_entity: Callable[[str, str, str], None],
) -> None:
    """Index producing, consuming, and controlling reaction participants."""
    for key, pid in active.items():
        row = records[key]
        inputs, outputs = directed_sides(row)
        if row["values"].get("conversionDirection", [""])[0] == "REVERSIBLE":
            counters["reversible_reactions_excluded_from_edges"] += 1
        for entity in inputs:
            seed_entity(entity, pid, "reaction_input_participation")
            consumers[entity].append((pid, 0, key))
        for control in controls[key]:
            sign = control["values"].get("controlType", [""])[0]
            channel = (
                "catalyst_loss"
                if control["type"] == "Catalysis"
                else {
                    "ACTIVATION": "activator_loss",
                    "INHIBITION": "inhibitor_loss",
                }.get(sign, "unknown_regulator_loss")
            )
            edge_role = (
                1
                if control["type"] == "Catalysis"
                else {"ACTIVATION": 2, "INHIBITION": 3}.get(sign)
            )
            for entity in control["refs"].get("controller", []):
                seed_entity(entity, pid, channel)
                if edge_role is not None:
                    consumers[entity].append((pid, edge_role, control["id"]))
        # Exclude unchanged carried-through entities and small-molecule hubs.
        for entity in set(outputs) - set(inputs):
            if records.get(entity, {}).get("type") in (
                "Protein",
                "Complex",
                "Rna",
                "RnaRegion",
                "Dna",
                "DnaRegion",
            ):
                producers[entity].add(pid)


def _compile_dependency_witnesses(
    axis: dict[str, int],
    consumers: dict[str, list[tuple[str, int, str]]],
    producers: dict[str, set[str]],
) -> tuple[
    list[tuple[int, int, int]], dict[tuple[int, int, int], list[dict[str, Any]]]
]:
    """Build directed reaction dependencies with their physical witnesses."""
    edge_witnesses = defaultdict(list)
    for entity, sources in producers.items():
        for src in sources:
            for dst, relation, control in consumers[entity]:
                if src != dst:
                    edge_witnesses[axis[src], axis[dst], relation].append(
                        dict(entity=entity, consumer=control)
                    )
    edge_keys = sorted(edge_witnesses)
    return edge_keys, edge_witnesses


def _share_supported_process_states(
    fit_mask: np.ndarray,
    ids: list[str],
    n: int,
    node: np.ndarray,
    process_ids: list[str],
    processes: dict[str, dict[str, Any]],
    query: np.ndarray,
    relation: np.ndarray,
    role: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    value: np.ndarray,
) -> tuple[np.ndarray, dict[int, int], np.ndarray, np.ndarray]:
    """Group equivalent process states supported by FIT interventions."""
    columns: list[list[tuple[int, int, float]]] = [[] for _ in process_ids]
    for q, v, r, x in zip(query, node, role, value):
        if fit_mask[q]:
            columns[v].append((int(q), int(r), round(float(x), 6)))
    kinds = [processes[pid]["kind"] for pid in process_ids]
    colors = refine_groups(columns, source, target, relation, kinds)
    reach = np.zeros((n, len(ids)), dtype=bool)
    reach[node, query] = True
    for _ in range(2):
        following = reach.copy()
        np.logical_or.at(following, target, reach[source])
        reach = following
    supported = reach[:, fit_mask].sum(1) >= 3
    group_axis = {int(c): i for i, c in enumerate(sorted(set(colors[supported])))}
    group = np.array(
        [group_axis[int(c)] if okay else -1 for c, okay in zip(colors, supported)],
        np.int64,
    )
    return group, group_axis, reach, supported


def _index_reaction_controllers(
    records: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Index controllers by the reactions they regulate."""
    controls = defaultdict(list)
    for row in records.values():
        if row["type"] in ("Catalysis", "Control", "Modulation"):
            for controlled in row["refs"].get("controlled", []):
                controls[controlled].append(row)
    return controls


def _compile_membership_seeds(
    args: argparse.Namespace,
    axis: dict[str, int],
    gene_axis: dict[str, int],
    seeds: dict[tuple[int, int, int], float],
) -> None:
    """Seed declared complex and mitochondrial intervention memberships."""
    for row in read_rows(args.assets / "gene_process_assignments.jsonl.gz"):
        if (
            row["role"] in ("complex_membership", "mitochondrial_process_membership")
            and row["gene"] in gene_axis
        ):
            seeds[
                gene_axis[row["gene"]],
                axis[row["process"]],
                CHANNELS.index(row["role"]),
            ] = 1.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((args.assets / "graph_receipt.json").read_text())
    for name in (
        "biopax_records.jsonl.gz",
        "reference_gene_mapping.jsonl.gz",
        "processes.jsonl.gz",
        "gene_process_assignments.jsonl.gz",
        "coverage_ledger.json",
    ):
        assert sha(args.assets / name) == receipt["artifact_sha256"][name], name
    ledger = json.loads((args.assets / "coverage_ledger.json").read_text())
    ids = [r["hgnc_id"] for r in ledger]
    gene_axis = {g: i for i, g in enumerate(ids)}
    fit_mask = np.array([r["split"] == "fit" for r in ledger])
    records = {r["id"]: r for r in read_rows(args.assets / "biopax_records.jsonl.gz")}
    processes = {r["id"]: r for r in read_rows(args.assets / "processes.jsonl.gz")}
    process_ids = sorted(processes)
    axis = {pid: i for i, pid in enumerate(process_ids)}
    active = {r["biopax_id"]: pid for pid, r in processes.items() if "biopax_id" in r}
    reference_genes = defaultdict(list)
    for row in read_rows(args.assets / "reference_gene_mapping.jsonl.gz"):
        reference_genes[row["reference"]].append(row["hgnc_id"])
    loss = PhysicalLoss(records, reference_genes, ids)
    controls = _index_reaction_controllers(records)
    seeds: dict[tuple[int, int, int], float] = {}
    producers, consumers = defaultdict(set), defaultdict(list)
    counters = Counter()

    def seed_entity(entity: str, pid: str, channel: str) -> None:
        for gene, value in loss(entity).items():
            key = gene_axis[gene], axis[pid], CHANNELS.index(channel)
            seeds[key] = max(seeds.get(key, 0.0), value)

    _compile_reaction_roles(
        active, consumers, controls, counters, producers, records, seed_entity
    )
    _compile_membership_seeds(args, axis, gene_axis, seeds)
    edge_keys, edge_witnesses = _compile_dependency_witnesses(
        axis, consumers, producers
    )
    source, target, relation = [
        np.array([key[k] for key in edge_keys], np.int64) for k in range(3)
    ]
    seed_keys = sorted(seeds)
    query, node, role = [
        np.array([key[k] for key in seed_keys], np.int64) for k in range(3)
    ]
    value = np.array([seeds[key] for key in seed_keys], np.float32)
    n = len(process_ids)
    group, group_axis, reach, supported = _share_supported_process_states(
        fit_mask,
        ids,
        n,
        node,
        process_ids,
        processes,
        query,
        relation,
        role,
        source,
        target,
        value,
    )
    strata = []
    for key in edge_keys:
        entity = records[edge_witnesses[key][0]["entity"]]
        strata.append(
            (entity["type"], tuple(sorted(entity["refs"].get("cellularLocation", []))))
        )
    null_target, null_receipt = rewire(source, target, relation, strata, supported)

    def coverage(dest: np.ndarray) -> np.ndarray:
        r = np.zeros((n, len(ids)), bool)
        r[node, query] = True
        for _ in range(2):
            next_r = r.copy()
            np.logical_or.at(next_r, dest, r[source])
            r = next_r
        return r[supported].any(0)

    real_coverage, null_coverage = coverage(target), coverage(null_target)
    assert np.array_equal(real_coverage, null_coverage), (
        "Null changed supported prediction coverage"
    )
    direct_coverage = np.zeros(len(ids), bool)
    direct_coverage[query[supported[node]]] = True
    indegree = np.bincount(target, minlength=n)
    edge_weight = (1.0 / np.maximum(indegree[target], 1)).astype(np.float32)
    null_weight = (1.0 / np.maximum(indegree[null_target], 1)).astype(np.float32)
    np.savez_compressed(
        args.out / "directed_process_graph.npz",
        seed_query=query,
        seed_node=node,
        seed_role=role,
        seed_value=value,
        edge_source=source,
        edge_target=target,
        edge_role=relation,
        edge_weight=edge_weight,
        null_target=null_target,
        null_weight=null_weight,
        output_group=group,
        process_ids=np.array(process_ids),
        hgnc_ids=np.array(ids),
        perturbations=np.array([r["perturbation"] for r in ledger]),
        splits=np.array([r["split"] for r in ledger]),
        coverage=real_coverage,
        direct_coverage=direct_coverage,
        relations=np.array(RELATIONS),
        channels=np.array(CHANNELS),
    )
    with gzip.open(args.out / "edge_witnesses.jsonl.gz", "wt") as f:
        for i, key in enumerate(edge_keys):
            s, t, r = key
            f.write(
                json.dumps(
                    dict(
                        edge=i,
                        source=process_ids[s],
                        target=process_ids[t],
                        source_label=processes[process_ids[s]]["label"],
                        target_label=processes[process_ids[t]]["label"],
                        relation=RELATIONS[r],
                        witnesses=edge_witnesses[key],
                    )
                )
                + "\n"
            )
    with gzip.open(args.out / "state_groups.jsonl.gz", "wt") as f:
        for i, pid in enumerate(process_ids):
            f.write(
                json.dumps(
                    dict(
                        node=i,
                        id=pid,
                        label=processes[pid]["label"],
                        group=int(group[i]),
                        fit_ancestor_count=int(reach[i, fit_mask].sum()),
                    )
                )
                + "\n"
            )
    result = dict(
        schema="rico.directed_activity.v1",
        steps=2,
        source_receipt_sha256=sha(args.assets / "graph_receipt.json"),
        compiler_sha256=sha(__file__),
        graph_sha256=sha(args.out / "directed_process_graph.npz"),
        states=n,
        supported_states=int(supported.sum()),
        readout_groups=len(group_axis),
        seed_entries=len(query),
        edges=len(source),
        relations=Counter(RELATIONS[r] for r in relation),
        exclusions=counters,
        physical_cycles=sorted(loss.cycles),
        null=null_receipt,
        coverage={
            s: dict(
                total=sum(r["split"] == s for r in ledger),
                directed=int(real_coverage[[r["split"] == s for r in ledger]].sum()),
                direct=int(direct_coverage[[r["split"] == s for r in ledger]].sum()),
            )
            for s in ("fit", "tune", "hold")
        },
        semantics="Exact net-produced physical entity -> consuming input/catalyst/activator/inhibitor. Typed candidate dependency; no inferred expression sign or kinetic identification.",
        sharing="Two-round typed incoming-graph refinement from exact FIT intervention-role signatures; >=3 FIT ancestors; named states retained.",
        null_semantics="Preserve relation-specific in/out degree, entity class/location strata, incoming mass and intervention coverage; rewire only between supported readout states.",
        source_artifacts={
            "edge_witnesses.jsonl.gz": sha(args.out / "edge_witnesses.jsonl.gz"),
            "state_groups.jsonl.gz": sha(args.out / "state_groups.jsonl.gz"),
        },
    )
    (args.out / "graph_receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
