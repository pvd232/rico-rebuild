"""Repair curated identities and add directed, unambiguously signed signaling.

Complex membership is retained explicitly, never projected into pairwise gene
causation. The member-to-complex linearization is a candidate dependency model.
No response values or holdout scores enter construction.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
from scipy import sparse

from tools.build_regulatory_activity_graph import HGNC_SHA, ROOT, sha


def _resolve_curated_identities(
    base: Mapping[str, np.ndarray], hgnc: Path
) -> tuple[
    dict[str, str], list[dict[str, Any]], dict[str, str], Callable[[str], str | None]
]:
    """Resolve curated gene labels and record unambiguous case-fold repairs."""
    docs = json.loads(hgnc.read_text())["response"]["docs"]
    exact = {d["symbol"]: d["hgnc_id"] for d in docs}
    canonical = {d["hgnc_id"]: d["symbol"] for d in docs}
    pinned = dict(zip(base["symbols"], base["hgnc_ids"]))
    aliases, folded = defaultdict(set), defaultdict(set)
    for d in docs:
        for name in (
            [d["symbol"]] + d.get("alias_symbol", []) + d.get("prev_symbol", [])
        ):
            folded[name.casefold()].add(d["hgnc_id"])
        for name in d.get("alias_symbol", []) + d.get("prev_symbol", []):
            aliases[name].add(d["hgnc_id"])
    repairs = {}

    def resolve(name: str) -> str | None:
        if name in exact:
            return exact[name]
        if name in pinned:
            return str(pinned[name])
        if len(aliases[name]) == 1:
            return next(iter(aliases[name]))
        if len(folded[name.casefold()]) == 1:
            value = next(iter(folded[name.casefold()]))
            repairs[name] = canonical[value]
            return value
        return None

    return canonical, docs, repairs, resolve


def _read_regulatory_evidence(
    base_receipt: dict[str, Any], hgnc: Path, resolve: Callable[[str], str | None]
) -> tuple[
    dict[str, list[str]],
    set[tuple[str, str]],
    dict[tuple[str, str], set[int]],
    dict[str, str],
    Counter[str],
]:
    """Restore curated regulatory edges and explicit transcription complexes."""
    evidence, signs = set(), defaultdict(set)
    complexes: dict[str, list[str]] = {}
    unresolved = Counter()
    sources = {str(hgnc): HGNC_SHA}
    for label in ("signed", "unsigned"):
        path = ROOT / f"direct_mil_identity/sources_v1/raw/grn/{label}_edges.json"
        sources[str(path)] = sha(path)
        assert sources[str(path)] == base_receipt["source_sha256"][str(path)]
        for row in json.loads(path.read_text())["edges"]:
            name = row["source_gene"]
            a, b = resolve(name), resolve(row["target_gene"])
            if a is None and "_" in name and row.get("providers") == ["collectri"]:
                members = [resolve(part) for part in name.split("_")]
                if all(members) and len(set(members)) > 1:
                    a = "COMPLEX:" + name
                    complexes[a] = sorted(
                        {member for member in members if member is not None}
                    )
            if a is None or b is None:
                unresolved[name if a is None else row["target_gene"]] += 1
                continue
            if a == b:
                continue
            evidence.add((a, b))
            if label == "signed":
                signs[a, b].add(int(row["sign"]))
    return complexes, evidence, signs, sources, unresolved


def _signaling_identity_resolver(
    canonical: dict[str, str],
    complexes: dict[str, list[str]],
    resolve: Callable[[str], str | None],
) -> Callable[[str, str], str | None]:
    """Resolve signaling participants while retaining named complex membership."""

    def signaling_identity(accession: str, name: str) -> str | None:
        value = resolve(name)
        if value is None and accession.startswith("COMPLEX:"):
            members = [resolve(part) for part in name.split("_")]
            if len(members) > 1 and all(members):
                value = "COMPLEX:" + "_".join(
                    sorted({canonical[m] for m in members if m is not None})
                )
                complexes[value] = sorted(
                    {member for member in members if member is not None}
                )
        return value

    return signaling_identity


def _compile_signed_signaling(
    args: argparse.Namespace,
    canonical: dict[str, str],
    complexes: dict[str, list[str]],
    resolve: Callable[[str], str | None],
    sources: dict[str, str],
) -> tuple[
    dict[str, Any],
    Counter[str],
    list[dict[str, str]],
    list[tuple[str, str, int]],
    set[str],
]:
    """Retain witnessed, directed signaling with unambiguous mapped signs."""
    signal_path = args.out / "omnipath_core.tsv"
    fetch = json.loads((args.out / "source_receipt.json").read_text())
    assert sha(signal_path) == fetch["sha256"]
    sources[str(signal_path)] = fetch["sha256"]
    transcription_complexes = set(complexes)
    signal_signs, signal_providers = defaultdict(set), defaultdict(set)
    rejected = Counter()

    def boolean(value: str) -> bool:
        return value.lower() in ("true", "1")

    with signal_path.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))

    signaling_identity = _signaling_identity_resolver(canonical, complexes, resolve)

    for row in rows:
        if not boolean(row["is_directed"]) or not boolean(row["consensus_direction"]):
            rejected["undirected_or_direction_conflict"] += 1
            continue
        if not row["references"]:
            rejected["no_reference"] += 1
            continue
        positive, negative = (
            boolean(row["is_stimulation"]),
            boolean(row["is_inhibition"]),
        )
        if positive == negative:
            rejected["unknown_or_conflicting_sign"] += 1
            continue
        a = signaling_identity(row["source"], row["source_genesymbol"])
        b = signaling_identity(row["target"], row["target_genesymbol"])
        if a is None or b is None:
            rejected["unmapped_identity"] += 1
            continue
        if a == b:
            rejected["self_edge"] += 1
            continue
        signal_signs[a, b].add(1 if positive else -1)
        signal_providers[a, b].update(row["sources"].split(";"))
    signal = [
        (a, b, next(iter(s)))
        for (a, b), s in sorted(signal_signs.items())
        if len(s) == 1
    ]
    rejected["sign_conflict_after_gene_mapping"] = sum(
        len(s) > 1 for s in signal_signs.values()
    )
    return fetch, rejected, rows, signal, transcription_complexes


def _assemble_relation_arrays(
    axis: dict[str, int],
    base: Mapping[str, np.ndarray],
    canonical: dict[str, str],
    complexes: dict[str, list[str]],
    evidence: set[tuple[str, str]],
    ids: list[str],
    signal: list[tuple[str, str, int]],
    signs: dict[tuple[str, str], set[int]],
) -> dict[str, np.ndarray]:
    """Remap graph axes and serialize regulatory, signaling, and membership edges."""
    remap = np.asarray([axis[h] for h in base["hgnc_ids"]])
    arrays = {k: base[k].copy() for k in base if not k.endswith(("_edges", "_weights"))}
    arrays.update(
        hgnc_ids=np.asarray(ids),
        symbols=np.asarray([canonical.get(h, h) for h in ids]),
        ag_context_covered=np.isin(ids, base["hgnc_ids"][base["ag_context_covered"]]),
    )
    for key in ["output_nodes", "nodes_fit", "nodes_tune", "nodes_hold"]:
        arrays[key] = remap[base[key]]
    for name in ("ag_proximal", "ag_distal"):
        arrays[name + "_edges"] = remap[base[name + "_edges"]]
        arrays[name + "_weights"] = base[name + "_weights"]
    for name, signed in [("curated_signed", True), ("curated_unsigned", False)]:
        records = [
            (a, b, next(iter(signs[a, b])) if signed else 1.0)
            for a, b in sorted(evidence)
            if (len(signs[a, b]) == 1) == signed
        ]
        arrays[name + "_edges"] = np.asarray(
            [(axis[a], axis[b]) for a, b, _ in records], dtype=np.int64
        ).T
        arrays[name + "_weights"] = np.asarray(
            [w for _, _, w in records], dtype=np.float32
        )
    records = {
        "signaling_signed": signal,
        "complex_dependency": [
            (m, c, 1.0 / len(members))
            for c, members in sorted(complexes.items())
            for m in members
        ],
    }
    for name, rows_ in records.items():
        arrays[name + "_edges"] = np.asarray(
            [(axis[a], axis[b]) for a, b, _ in rows_], dtype=np.int64
        ).T
        arrays[name + "_weights"] = np.asarray(
            [w for _, _, w in rows_], dtype=np.float32
        )
    arrays["relation_names"] = np.asarray(
        [
            "curated_signed",
            "curated_unsigned",
            "ag_proximal",
            "ag_distal",
            "signaling_signed",
            "complex_dependency",
        ]
    )
    return arrays


def _audit_reachable_outputs(
    arrays: dict[str, np.ndarray], n: int
) -> tuple[np.ndarray, dict[str, dict[str, int]]]:
    """Count bounded signaling routes into terminal expression relations."""
    adjs = {}
    for name in arrays["relation_names"]:
        a, b = arrays[name + "_edges"]
        assert (a != b).all() and len(set(zip(a, b))) == len(a)
        adjs[name] = sparse.csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    regulation = (
        adjs["curated_signed"]
        + adjs["curated_unsigned"]
        + adjs["ag_proximal"]
        + adjs["ag_distal"]
    )
    output_edges = cast(sparse.csr_matrix, regulation[:, arrays["output_nodes"]])
    terminal = np.asarray(output_edges.sum(1)).ravel() > 0
    dep = adjs["complex_dependency"]
    reachable = terminal | (np.asarray(dep @ terminal).ravel() > 0)
    stages = {}

    def count(mask: np.ndarray) -> dict[str, int]:
        return {
            s: int(mask[arrays["nodes_" + s]].sum()) for s in ("fit", "tune", "hold")
        }

    stages["repaired_regulation_only"] = count(terminal)
    stages["plus_named_complex_dependencies"] = count(reachable)
    for hop in range(1, 4):
        upstream = np.asarray(adjs["signaling_signed"] @ reachable).ravel() > 0
        reachable |= upstream | (np.asarray(dep @ upstream).ravel() > 0)
        stages[f"plus_signaling_up_to_{hop}_steps"] = count(reachable)
    arrays["has_usable_path"] = reachable
    return reachable, stages


def _audit_unreachable_queries(
    arrays: dict[str, np.ndarray],
    ids: list[str],
    reachable: np.ndarray,
    sources: dict[str, str],
) -> dict[str, Any]:
    """Record perturbations without a usable expression-output path."""
    missing = {}
    corum_path = ROOT / "direct_mil_identity/sources_v1/corum_memberships.json"
    sources[str(corum_path)] = sha(corum_path)
    corum = json.loads(corum_path.read_text())
    corum_members = {h for row in corum for h in row["global_members"]}
    for s in ("fit", "tune", "hold"):
        nodes = arrays["nodes_" + s]
        no = nodes[~reachable[nodes]]
        missing[s] = dict(
            count=len(no),
            ag_context=int(arrays["ag_context_covered"][no].sum()),
            corum_member=sum(ids[i] in corum_members for i in no),
            symbols=arrays["symbols"][no].tolist(),
        )
    return missing


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    base = dict(np.load(args.base / "activity_graph.npz", allow_pickle=False))
    base_receipt = json.loads((args.base / "graph_receipt.json").read_text())
    assert sha(args.base / "activity_graph.npz") == base_receipt["graph_sha256"]
    hgnc = (
        ROOT
        / f"graph_context_prior_recovery/36095850817/payloads/{HGNC_SHA}/hgnc_complete_set.json"
    )
    assert sha(hgnc) == HGNC_SHA
    canonical, docs, repairs, resolve = _resolve_curated_identities(base, hgnc)

    complexes, evidence, signs, sources, unresolved = _read_regulatory_evidence(
        base_receipt, hgnc, resolve
    )

    fetch, rejected, rows, signal, transcription_complexes = _compile_signed_signaling(
        args, canonical, complexes, resolve, sources
    )
    used = {h for pair in evidence for h in pair} | {
        h for a, b, _ in signal for h in (a, b)
    }
    complexes = {c: members for c, members in complexes.items() if c in used}
    ids = sorted(
        set(base["hgnc_ids"])
        | set(complexes)
        | {h for pair in evidence for h in pair}
        | {h for a, b, _ in signal for h in (a, b)}
        | {h for m in complexes.values() for h in m}
    )
    axis = {h: i for i, h in enumerate(ids)}
    n = len(ids)
    arrays = _assemble_relation_arrays(
        axis, base, canonical, complexes, evidence, ids, signal, signs
    )
    reachable, stages = _audit_reachable_outputs(arrays, n)
    missing = _audit_unreachable_queries(arrays, ids, reachable, sources)
    args.out.mkdir(exist_ok=True, parents=True)
    groups = {d["hgnc_id"]: d.get("gene_group", []) for d in docs}
    fit_nodes = arrays["nodes_fit"]
    no = fit_nodes[~reachable[fit_nodes]]
    counts = Counter(group for i in no for group in groups.get(ids[i], []))
    totals = Counter(group for i in fit_nodes for group in groups.get(ids[i], []))
    outgoing = np.unique(
        np.concatenate([arrays[k + "_edges"][0] for k in arrays["relation_names"]])
    )
    gaps = dict(
        missing_fit_no_outgoing=int((~np.isin(no, outgoing)).sum()),
        missing_fit_outgoing_but_no_terminal_path=int(np.isin(no, outgoing).sum()),
        hgnc_groups=[
            dict(group=k, missing=v, total_fit=totals[k])
            for k, v in counts.most_common(16)
        ],
    )
    (args.out / "remaining_gaps.json").write_text(json.dumps(gaps, indent=2) + "\n")
    np.savez_compressed(args.out / "activity_graph.npz", allow_pickle=False, **arrays)
    receipt = dict(
        schema="rico.regulatory_activity_connectivity.v2",
        graph_sha256=sha(args.out / "activity_graph.npz"),
        script_sha256=sha(Path(__file__)),
        base_graph_sha256=base_receipt["graph_sha256"],
        source_sha256=sources,
        signaling_fetch=fetch,
        nodes=n,
        casefold_repairs=repairs,
        remaining_unresolved_records=dict(unresolved),
        complexes={
            c: [canonical[m] for m in members] for c, members in complexes.items()
        },
        transcription_complexes=len(transcription_complexes),
        signaling_complexes=len(set(complexes) - transcription_complexes),
        complex_target_edges=sum(a in complexes for a, b in evidence),
        complex_target_caveat="CollecTRI AP1/NFkB family expansions share target evidence; these are not independent dimer-specific experiments.",
        signaling_rows=len(rows),
        signaling_exclusions=dict(rejected),
        edges={k: int(arrays[k + "_edges"].shape[1]) for k in arrays["relation_names"]},
        coverage_stages=stages,
        missing=missing,
        response_values_read=False,
        path_semantics="Zero to three signed protein-activity signaling steps; explicit member-to-complex aggregation before each signaling or terminal step; then one terminal transcriptional/AG edge. No expression-to-protein feedback or generic PPI traversal.",
        complex_semantics="Local mean-member activity linearization, weight 1/member_count; a modeling assumption, not experimentally established subunit essentiality. No CORUM co-membership converted to directed dependencies.",
        uncertainty="Core signaling is pan-human, not K562-specific. AG binding lacks activation/repression signs. RNA abundance is not protein activity. Unit source decrease assumes effective intervention.",
    )
    (args.out / "graph_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in receipt.items()
                if k not in ("missing", "source_sha256", "complexes")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
