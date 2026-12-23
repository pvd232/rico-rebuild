"""Compile single-gene interventions into typed, FIT-identifiable process states.

No expression arrays are read. Physical composition is evaluated before any
parameter sharing. These are intervention exposures, not measured fluxes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

CHANNELS = (
    "catalyst_loss",
    "activator_loss",
    "inhibitor_loss",
    "unknown_regulator_loss",
    "reaction_input_participation",
    "complex_membership",
    "mitochondrial_process_membership",
)


def sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rt") as handle:
        yield from map(json.loads, handle)


class PhysicalLoss:
    """Single-KO exposure: required components=max loss; alternatives=mean loss.

    Equal alternative availability is an explicit unmeasured modeling prior.
    Unmapped alternatives remain in the denominator. Cycles fail closed.
    Stoichiometry is archived but does not alter binary subunit deletion.
    """

    def __init__(
        self,
        records: Mapping[str, dict[str, Any]],
        reference_genes: Mapping[str, list[str]],
        query_ids: Sequence[str],
    ) -> None:
        self.records, self.reference_genes = records, reference_genes
        self.query_ids = set(query_ids)
        self.cache: dict[str, dict[str, float]] = {}
        self.cycles: set[str] = set()

    def __call__(
        self, key: str, visiting: frozenset[str] = frozenset()
    ) -> dict[str, float]:
        if key in self.cache:
            return self.cache[key]
        if key in visiting:
            self.cycles.add(key)
            return {}
        row = self.records.get(key, {})
        refs = row.get("refs", {})
        result = {
            g: 1.0 for g in self.reference_genes.get(key, []) if g in self.query_ids
        }
        for relation in ("entityReference", "component"):
            for child in refs.get(relation, []):
                for gene, value in self(child, visiting | {key}).items():
                    result[gene] = max(result.get(gene, 0.0), value)
        for relation in ("memberPhysicalEntity", "memberEntityReference"):
            children = refs.get(relation, [])
            alternative = defaultdict(float)
            for child in children:
                for gene, value in self(child, visiting | {key}).items():
                    alternative[gene] += value / len(children)
            for gene, value in alternative.items():
                result[gene] = max(result.get(gene, 0.0), value)
        self.cache[key] = result
        return result


def matched_permutation(
    values: np.ndarray, channels: np.ndarray, splits: np.ndarray, seed: int = 48013
) -> np.ndarray:
    """Reassign complete profiles within split and exact channel-coverage strata.

    This is not a global relabeling of process columns (which a learned decoder
    could undo). It preserves every row's coverage; final unit-norm projection
    preserves every covered row's contribution scale in the model.
    """
    presence = np.stack(
        [(values[:, channels == c] != 0).any(1) for c in range(len(CHANNELS))], 1
    )
    strata = defaultdict(list)
    for i, (split, mask) in enumerate(zip(splits, presence)):
        strata[(split, tuple(mask))].append(i)
    rng = np.random.default_rng(seed)
    permutation = np.arange(len(values))
    for rows in strata.values():
        if len(rows) > 1:
            order = rng.permutation(rows)
            permutation[order] = np.roll(order, 1)
    assert np.array_equal(presence, presence[permutation])
    return permutation


def _share_exposure_groups(
    exposures: dict[tuple[str, int], dict[int, float]],
    fit: np.ndarray,
    ids: Sequence[str],
) -> tuple[list[np.ndarray], np.ndarray, list[list[str]], int, np.ndarray]:
    """Group identical intervention exposures using FIT support."""
    groups: dict[tuple[int, bytes], int] = {}
    columns: list[np.ndarray] = []
    group_channels: list[int] = []
    group_members: list[list[str]] = []
    unsupported = 0
    for (pid, channel), entries in sorted(exposures.items()):
        column = np.zeros(len(ids), dtype=np.float32)
        for i, value in entries.items():
            column[i] = value
        if np.count_nonzero(column[fit]) < 3:
            unsupported += 1
            continue
        signature = (channel, np.round(column[fit], 6).tobytes())
        if signature not in groups:
            groups[signature] = len(columns)
            columns.append(column)
            group_channels.append(channel)
            group_members.append([])
        group = groups[signature]
        columns[group] = np.maximum(columns[group], column)
        group_members[group].append(pid)
    values = np.stack(columns, 1)
    return (
        columns,
        np.array(group_channels, dtype=np.int64),
        group_members,
        unsupported,
        values,
    )


def _compile_reaction_exposures(
    add_entity: Callable[[str, str, str], None],
    controls: dict[str, list[dict[str, Any]]],
    processes: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
) -> None:
    """Assign reaction interventions from physical roles and controllers."""
    for pid, process in processes.items():
        if "biopax_id" not in process:
            continue
        key = process["biopax_id"]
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
            for entity in control["refs"].get("controller", []):
                add_entity(pid, channel, entity)
        reaction = records[key]
        direction = reaction["values"].get("conversionDirection", ["LEFT-TO-RIGHT"])[0]
        left, right = (
            reaction["refs"].get("left", []),
            reaction["refs"].get("right", []),
        )
        inputs = right if direction == "RIGHT-TO-LEFT" else left
        if direction == "REVERSIBLE":
            inputs = left + right
        for entity in inputs:
            add_entity(pid, "reaction_input_participation", entity)


def _compile_membership_exposures(
    args: argparse.Namespace,
    axis: dict[str, int],
    exposures: dict[tuple[str, int], dict[int, float]],
) -> None:
    """Add declared complex and mitochondrial membership exposures."""
    for row in read_rows(args.assets / "gene_process_assignments.jsonl.gz"):
        gene, pid, role = row["gene"], row["process"], row["role"]
        if gene not in axis or role not in (
            "complex_membership",
            "mitochondrial_process_membership",
        ):
            continue
        channel, value = role, 1.0
        if value:
            key = (pid, CHANNELS.index(channel))
            exposures[key][axis[gene]] = max(exposures[key].get(axis[gene], 0.0), value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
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
    axis = {g: i for i, g in enumerate(ids)}
    splits = np.array([r["split"] for r in ledger])
    fit = np.flatnonzero(splits == "fit")
    assert len(ids) == len(set(ids)) == 2057 and len(fit) == 1703
    records = {r["id"]: r for r in read_rows(args.assets / "biopax_records.jsonl.gz")}
    refgenes = defaultdict(list)
    for row in read_rows(args.assets / "reference_gene_mapping.jsonl.gz"):
        refgenes[row["reference"]].append(row["hgnc_id"])
    loss = PhysicalLoss(records, refgenes, ids)
    processes = {r["id"]: r for r in read_rows(args.assets / "processes.jsonl.gz")}
    exposures = defaultdict(dict)
    controls = defaultdict(list)
    for row in records.values():
        if row["type"] in ("Catalysis", "Control", "Modulation"):
            for target in row["refs"].get("controlled", []):
                controls[target].append(row)

    def add_entity(pid: str, channel: str, entity: str) -> None:
        entries = exposures[pid, CHANNELS.index(channel)]
        for gene, value in loss(entity).items():
            entries[axis[gene]] = max(entries.get(axis[gene], 0.0), value)

    # Evaluate every physical witness, not just the archived first witness for
    # a deduplicated gene/process pair. Two routes can have different logic.
    _compile_reaction_exposures(add_entity, controls, processes, records)
    _compile_membership_exposures(args, axis, exposures)
    # Share only identical FIT intervention signatures within the same role.
    # Held-out outcomes, identities' responses, and held-out signatures do not
    # determine sharing or support. At least 3 FIT sources avoids singleton IDs.
    columns, group_channels, group_members, unsupported, values = (
        _share_exposure_groups(exposures, fit, ids)
    )
    # Each semantic channel has bounded total mass; duplicate annotations do
    # not multiply a process signal. Keep raw exposures in the same artifact.
    raw = values.copy()
    for channel in range(len(CHANNELS)):
        selected = group_channels == channel
        values[:, selected] /= np.maximum(
            values[:, selected].sum(1, keepdims=True), 1.0
        )
    permutation = matched_permutation(values, group_channels, splits)
    changed = np.any(values != values[permutation], axis=1)
    covered = np.any(values != 0, axis=1)
    np.savez_compressed(
        args.out / "process_interventions.npz",
        values=values,
        raw_exposures=raw,
        group_channels=group_channels,
        channels=np.array(CHANNELS),
        permutation=permutation,
        hgnc_ids=np.array(ids),
        splits=splits,
        perturbations=np.array([r["perturbation"] for r in ledger]),
    )
    with gzip.open(args.out / "process_parameter_groups.jsonl.gz", "wt") as handle:
        for i, (channel, members) in enumerate(zip(group_channels, group_members)):
            handle.write(
                json.dumps(
                    dict(
                        group=i,
                        channel=CHANNELS[channel],
                        processes=members,
                        fit_support=int(np.count_nonzero(raw[fit, i])),
                        labels=[processes[p]["label"] for p in members],
                    )
                )
                + "\n"
            )
    result = dict(
        schema="rico.process_interventions.v1",
        source_receipt_sha256=sha(args.assets / "graph_receipt.json"),
        compiler_sha256=sha(__file__),
        graph_sha256=sha(args.out / "process_interventions.npz"),
        groups=len(columns),
        active_processes=len({p for m in group_members for p in m}),
        typed_columns_unsupported=unsupported,
        physical_cycles=sorted(loss.cycles),
        channels=Counter(CHANNELS[c] for c in group_channels),
        semantics=dict(
            required_components="max single-gene loss",
            alternatives="fraction of annotated alternatives affected; equal availability prior",
            corum="membership only; necessity/stoichiometry not inferred",
            reaction_inputs="participation only; no inferred catalytic/expression sign",
            controls="catalyst, activator, inhibitor and unknown control retained separately",
            unknown_effect="shared trainable rank64 process program into joint student",
            downstream="learned from FIT; no reaction-flux simulation or new signaling hops",
        ),
        sharing="Identical FIT exposure vectors within role; >=3 FIT interventions; max across tied columns.",
        null="Whole-profile row permutation within split and exact role-coverage mask; not process-label permutation.",
        coverage={
            s: dict(
                total=int(sum(splits == s)),
                covered=int(sum(covered & (splits == s))),
                changed_null_profiles=int(sum(changed & (splits == s))),
            )
            for s in ("fit", "tune", "hold")
        },
    )
    (args.out / "intervention_receipt.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
