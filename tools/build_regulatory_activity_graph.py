"""Expand directed activity priors beyond perturbation-only nodes.

Uses the verified 18,455-gene AG context export, all mapped binding proteins,
the complete curated GRN, and existing element-resolved AG/ABC evidence.
No response values enter construction. Missing evidence remains missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from rico.priors.regulatory_profiles import PINNED_CACHE, load_aligned_cache

ROOT = Path("/home/machina/rico-controlstate-stopping-experiment")
HGNC_SHA = "54b5b60ab82d1640a66e98fb4eec2f30ba5807c2d5c684150f17f72554cd39aa"


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_graph_identities(
    hgnc: Path, old: Path, source: Path
) -> tuple[
    dict[str, Any],
    dict[str, set[str]],
    np.ndarray,
    list[str],
    dict[str, list[str | None]],
    dict[str, np.ndarray],
    Callable[[str], str | None],
    Mapping[str, np.ndarray],
]:
    """Align perturbation and output identities with regulatory source records."""
    docs = json.loads(hgnc.read_text())["response"]["docs"]
    symbols = {d["symbol"]: d["hgnc_id"] for d in docs}
    canonical = {d["hgnc_id"]: d["symbol"] for d in docs}
    ensembl, aliases = defaultdict(set), defaultdict(set)
    for doc in docs:
        if doc.get("ensembl_gene_id"):
            ensembl[doc["ensembl_gene_id"]].add(doc["hgnc_id"])
        for alias in doc.get("alias_symbol", []) + doc.get("prev_symbol", []):
            aliases[alias].add(doc["hgnc_id"])
    z = np.load(old / "regulatory_features.npz", allow_pickle=False)
    pinned = dict(zip(z["names"].astype(str), z["hgnc_ids"].astype(str)))

    def resolve(name: str) -> str | None:
        if name in symbols:
            return symbols[name]
        if name in pinned:
            return pinned[name]
        return next(iter(aliases[name])) if len(aliases[name]) == 1 else None

    inputs = np.load(source / "inputs.npz", allow_pickle=False)
    perts = {s: inputs["perts_" + s].astype(str) for s in ("fit", "tune", "hold")}
    pert_ids = {s: [resolve(name) for name in names] for s, names in perts.items()}
    assert all(None not in v for v in pert_ids.values())
    output_genes = inputs["genes"].astype(str)
    output_ids = []
    for gene in output_genes:
        matches = ensembl[gene.split(".")[0]]
        output_ids.append(
            next(iter(matches)) if len(matches) == 1 else "UNMAPPED:" + gene
        )
    assert len(set(output_ids)) == len(output_ids)
    return canonical, ensembl, output_genes, output_ids, pert_ids, perts, resolve, z


def _read_curated_relations(
    authenticate: Callable[..., None], prior: Path, resolve: Callable[[str], str | None]
) -> tuple[
    dict[tuple[str, str], set[str]],
    int,
    dict[tuple[str, str], set[int]],
    dict[str, int],
    dict[str, int],
]:
    """Resolve curated regulator targets, providers, and unambiguous signs."""
    signs, evidence = defaultdict(set), defaultdict(set)
    raw_unresolved = 0
    unresolved_sources, unresolved_targets = defaultdict(int), defaultdict(int)
    for label, expected in [
        ("signed", "6579217fc10675a6fc2c2c2b41d27e80b71feedb91d7da5ca4ead11f9c19c0ee"),
        (
            "unsigned",
            "3a495cf7a536a593111de9f2c5607eb5fc86f3176efa5c1cbf3891275f151338",
        ),
    ]:
        path = prior / "raw/grn" / (label + "_edges.json")
        authenticate(path, expected)
        for row in json.loads(path.read_text())["edges"]:
            a, b = resolve(row["source_gene"]), resolve(row["target_gene"])
            if a is None or b is None:
                raw_unresolved += 1
                if a is None:
                    unresolved_sources[row["source_gene"]] += 1
                if b is None:
                    unresolved_targets[row["target_gene"]] += 1
                continue
            if a == b:
                continue
            evidence[a, b].update(row.get("providers", []))
            if label == "signed":
                signs[a, b].add(int(row["sign"]))
    return evidence, raw_unresolved, signs, unresolved_sources, unresolved_targets


def _compile_proximal_links(
    axis: dict[str, int],
    context_ids: np.ndarray,
    covered: np.ndarray,
    full_data: Mapping[str, np.ndarray],
    legacy: list[dict[str, Any]],
    pert_ids: dict[str, list[str | None]],
    reg_axis: dict[str, int],
    regulators: list[str],
    relations: dict[str, np.ndarray],
) -> tuple[torch.Tensor, np.ndarray, torch.Tensor]:
    """Threshold promoter-proximal occupancy using FIT-covered genes."""
    fit_context = np.flatnonzero(
        covered & np.isin(context_ids, np.asarray(pert_ids["fit"], dtype=object))
    )
    aggregation = torch.zeros((306, len(regulators)), device="cuda")
    for i, track in enumerate(legacy):
        if track["hgnc_id"] is not None:
            aggregation[i, reg_axis[track["hgnc_id"]]] = 1
    aggregation /= aggregation.sum(0, keepdim=True)
    # The archive is position-major: 16 x 1024bp bins, in transcription order.
    # Central two bins span +/-1024bp. These are proximal candidate links, not
    # element-resolved distal assignments and not measurements of perturbed TFs.
    raw = torch.as_tensor(
        full_data["chip_tf"].reshape(len(context_ids), 16, 306), device="cuda"
    )
    proximal = torch.einsum("gbc,ct->gbt", raw[:, 7:9], aggregation).amax(1)
    threshold = torch.quantile(
        proximal[torch.as_tensor(fit_context, device="cuda")], 0.95, dim=0
    ).clamp_min(1e-8)
    active = (proximal >= threshold) & torch.as_tensor(covered, device="cuda")[:, None]
    target, regulator = active.nonzero(as_tuple=True)
    weight = torch.log1p(proximal[target, regulator] / threshold[regulator])
    r, t, w = regulator.cpu().numpy(), target.cpu().numpy(), weight.cpu().numpy()
    src = np.asarray([axis[h] for h in regulators])[r]
    dst = np.asarray([axis[h] for h in context_ids])[t]
    keep = src != dst
    relations["ag_proximal"] = np.column_stack((src[keep], dst[keep], w[keep]))
    del raw, proximal, active
    return aggregation, fit_context, threshold


def _compile_distal_links(
    aggregation: torch.Tensor,
    authenticate: Callable[..., None],
    axis: dict[str, int],
    cache: Path,
    ensembl: dict[str, set[str]],
    mapping: dict[str, Any],
    n: int,
    old: Path,
    reg_axis: dict[str, int],
    regulators: list[str],
    relations: dict[str, np.ndarray],
    resolve: Callable[[str], str | None],
    root: Path,
    z: Mapping[str, np.ndarray],
) -> tuple[int, set[tuple[int, int]]]:
    """Join measured element occupancy to exact-coordinate cis destinations."""
    regions = pd.read_csv(old / "regions.tsv.gz", sep="\t")
    _, element, _ = load_aligned_cache(
        {name: cache / name for name in PINNED_CACHE}, regions
    )
    current_aggregation = torch.zeros_like(aggregation)
    for track in mapping["tracks"]:
        if track["hgnc_id"] is not None:
            current_aggregation[track["channel"], reg_axis[track["hgnc_id"]]] = 1
    current_aggregation /= current_aggregation.sum(0, keepdim=True)
    peaks = torch.einsum(
        "rcb,ct->rtb",
        torch.as_tensor(element[:, 11:], device="cuda"),
        current_aggregation,
    ).amax(2)
    limits = torch.quantile(
        peaks[torch.as_tensor(z["region_fit"], device="cuda")], 0.95, dim=0
    ).clamp_min(1e-8)
    region, regulator = (peaks >= limits).nonzero(as_tuple=True)
    value = torch.log1p(peaks[region, regulator] / limits[regulator])
    occupancy = sparse.csr_matrix(
        (value.cpu().numpy(), (regulator.cpu().numpy(), region.cpu().numpy())),
        shape=(len(regulators), len(regions)),
    )
    cis = pd.read_csv(old / "region_gene_edges.tsv.gz", sep="\t")
    cis_pairs = {
        (int(r), axis[str(z["hgnc_ids"][int(g)])]) for r, g in zip(cis.region, cis.gene)
    }
    abc_path = root / "direct_mil_regulatory_graph/20260930/sources/ENCFF431MXT.bed.gz"
    authenticate(
        abc_path, "66344129e5a30b9c1e3630cc3e98ee8f4cd7165cf294cce5f20897d65c9223fa"
    )
    abc = pd.read_csv(abc_path, sep="\t", low_memory=False).rename(
        columns={"#chr": "chr"}
    )
    coords = {
        (row["chr"], int(row["start"]), int(row["end"])): int(row["region"])
        for row in regions.to_dict("records")
    }
    cis_before = len(cis_pairs)
    for row in abc.to_dict("records"):
        region_id = coords.get((row["chr"], int(row["start"]), int(row["end"])))
        matches = ensembl[str(row["TargetGeneEnsembl_ID"]).split(".")[0]]
        target_id = (
            next(iter(matches))
            if len(matches) == 1
            else resolve(str(row["TargetGene"]))
        )
        if region_id is not None and target_id in axis:
            cis_pairs.add((region_id, axis[target_id]))
    cr, cg = np.asarray(sorted(cis_pairs)).T
    cm = sparse.csr_matrix(
        (np.ones(len(cr), np.float32), (cr, cg)), shape=(len(regions), n)
    )
    cm = cm.multiply(1 / np.maximum(np.asarray(cm.sum(0)).ravel(), 1)).tocsr()
    distal = (occupancy @ cm).tocoo()
    src = np.asarray([axis[h] for h in regulators])[distal.row]
    keep = src != distal.col
    relations["ag_distal"] = np.column_stack(
        (src[keep], distal.col[keep], distal.data[keep])
    )
    return cis_before, cis_pairs


def _audit_relation_coverage(
    arrays: dict[str, np.ndarray],
    n: int,
    perts: dict[str, np.ndarray],
    relations: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Serialize relation arrays and measure directed output coverage."""
    coverage = {}
    combined = sparse.csr_matrix((n, n), dtype=np.float32)
    for name, rows in relations.items():
        a, b = rows[:, :2].astype(np.int64).T
        v = rows[:, 2].astype(np.float32)
        assert np.isfinite(v).all() and (a != b).all()
        assert len(set(zip(a, b))) == len(a)
        arrays[name + "_edges"] = np.stack((a, b))
        arrays[name + "_weights"] = v
        adj = sparse.csr_matrix((np.ones(len(a), np.float32), (a, b)), shape=(n, n))
        combined += adj
        coverage[name] = dict(
            edges=len(a),
            regulators=len(set(a)),
            targets=len(set(b)),
            measured_targets=len(set(b) & set(arrays["output_nodes"])),
            direct_perturbations={
                s: int(np.isin(arrays["nodes_" + s], a).sum()) for s in perts
            },
        )
    combined.data[:] = 1
    output_edges = cast(sparse.csr_matrix, combined[:, arrays["output_nodes"]])
    relevant = np.asarray(output_edges.sum(1)).ravel() > 0
    twohop = relevant | (np.asarray(combined @ relevant.astype(np.float32)).ravel() > 0)
    coverage["union"] = dict(
        nodes=n,
        edges=int(combined.nnz),
        measured_targets=int((np.asarray(output_edges.sum(0)).ravel() > 0).sum()),
        direct_perturbations={
            s: int(
                (
                    np.asarray(
                        cast(sparse.csr_matrix, combined[arrays["nodes_" + s]]).sum(1)
                    ).ravel()
                    > 0
                ).sum()
            )
            for s in perts
        },
        perturbations_reaching_output_in_1hop={
            s: int(relevant[arrays["nodes_" + s]].sum()) for s in perts
        },
        perturbations_reaching_output_in_2hops={
            s: int(twohop[arrays["nodes_" + s]].sum()) for s in perts
        },
    )
    return coverage


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = args.root
    full = root / "ag_context_parallel_20260925/full/export"
    old = root / "direct_mil_regulatory_graph/36673106677-1/regulatory_assets"
    cache = root / "direct_mil_ag_acquisition/20260930"
    prior = root / "direct_mil_identity/sources_v1"
    source = root / "direct_mil_external_splits/36560927982-1/expanded"
    hgnc = (
        root
        / f"graph_context_prior_recovery/36095850817/payloads/{HGNC_SHA}/hgnc_complete_set.json"
    )
    refs = {}

    def authenticate(path: Path, expected: str | None = None) -> None:
        value = sha(path)
        if expected is not None:
            assert value == expected, str(path)
        refs[str(path)] = value

    authenticate(hgnc, HGNC_SHA)
    verified = json.loads((full / "verified.json").read_text())
    authenticate(full / "full_context_tracks.npz", verified["raw_profile_sha256"])
    authenticate(full / "spec.json")
    mapping = json.loads((cache / "K562_binding_mapping.json").read_text())
    authenticate(
        cache / "K562_binding_mapping.json",
        "0bf5b55880dac7dbfde63c26c4b90b7ac82f552604ac416fc09bb2008e67d6fb",
    )
    canonical, ensembl, output_genes, output_ids, pert_ids, perts, resolve, z = (
        _resolve_graph_identities(hgnc, old, source)
    )
    full_data = np.load(full / "full_context_tracks.npz", allow_pickle=False)
    context_ids = full_data["hgnc_ids"].astype(str)
    covered = full_data["coverage"]
    # Recover the archived order and join by exact normalized track name. A
    # current metadata channel index must never be assumed to match an archive.
    axes_path = (
        root / "regulatory_upgrade_alphagenome/36133408575/features/source_axes.npz"
    )
    authenticate(axes_path)
    axes = np.load(axes_path, allow_pickle=False)
    legacy_tracks = list(
        dict.fromkeys(
            axes["track_names"][
                axes["feature_groups"] == "alphagenome.CHIP_TF"
            ].tolist()
        )
    )

    def normalize(name: str) -> str:
        return (
            name.replace(":", "_").replace(" ", "_").replace("(", "").replace(")", "")
        )

    track_lookup = {normalize(t["name"]): t for t in mapping["tracks"]}
    assert len(track_lookup) == len(mapping["tracks"]) == len(legacy_tracks) == 306
    legacy = [track_lookup[name] for name in legacy_tracks]
    regulators = sorted({t["hgnc_id"] for t in legacy if t["hgnc_id"] is not None})
    unresolved_tracks = [t["name"] for t in legacy if t["hgnc_id"] is None]
    reg_axis = {gene: i for i, gene in enumerate(regulators)}
    evidence, raw_unresolved, signs, unresolved_sources, unresolved_targets = (
        _read_curated_relations(authenticate, prior, resolve)
    )
    ids = sorted(
        set(context_ids)
        | set(output_ids)
        | set(regulators)
        | set(z["hgnc_ids"].astype(str))
        | {h for values in pert_ids.values() for h in values if h is not None}
        | {h for pair in evidence for h in pair}
    )
    axis = {gene: i for i, gene in enumerate(ids)}
    n = len(ids)
    arrays = dict(
        hgnc_ids=np.asarray(ids),
        symbols=np.asarray([canonical.get(h, h) for h in ids]),
        output_genes=output_genes,
        output_nodes=np.asarray([axis[h] for h in output_ids]),
    )
    for split in perts:
        arrays["perts_" + split] = perts[split]
        arrays["nodes_" + split] = np.asarray([axis[h] for h in pert_ids[split]])
    relations = {}
    for relation, signed in [("curated_signed", True), ("curated_unsigned", False)]:
        rows = [
            (axis[a], axis[b], next(iter(signs[a, b])) if signed else 1.0)
            for a, b in sorted(evidence)
            if (len(signs[a, b]) == 1) == signed
        ]
        relations[relation] = np.asarray(rows, dtype=np.float64)
    aggregation, fit_context, threshold = _compile_proximal_links(
        axis,
        context_ids,
        covered,
        full_data,
        legacy,
        pert_ids,
        reg_axis,
        regulators,
        relations,
    )

    # Preserve the coordinate-resolved branch and restore every tracked source.
    # Expand ABC destinations only where coordinates exactly match cached regions.

    cis_before, cis_pairs = _compile_distal_links(
        aggregation,
        authenticate,
        axis,
        cache,
        ensembl,
        mapping,
        n,
        old,
        reg_axis,
        regulators,
        relations,
        resolve,
        root,
        z,
    )
    coverage = _audit_relation_coverage(arrays, n, perts, relations)
    arrays["ag_context_covered"] = np.isin(np.asarray(ids), context_ids[covered])
    arrays["ag_proximal_thresholds"] = threshold.cpu().numpy()
    arrays["ag_regulator_ids"] = np.asarray(regulators)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "activity_graph.npz", allow_pickle=False, **arrays)
    authenticate(old / "asset_receipt.json")
    receipt = dict(
        schema="rico.regulatory_activity_graph.v1",
        coverage=coverage,
        ag_context=dict(
            total=len(context_ids),
            covered=int(covered.sum()),
            fit_threshold_genes=len(fit_context),
            proteins=len(regulators),
            tracks=len(legacy),
            covered_perts={
                s: int(
                    np.isin(
                        np.asarray(pert_ids[s], dtype=object), context_ids[covered]
                    ).sum()
                )
                for s in perts
            },
            output_genes_covered=int(np.isin(output_ids, context_ids[covered]).sum()),
        ),
        semantics=dict(
            ag_proximal="Unsigned candidate: central +/-1024bp of archived 16kb TSS profile; mean same-protein tracks, maximum over 2 bins; FIT-target 95th percentile. 1024bp pooled bins.",
            ag_distal="Unsigned candidate: existing element-local occupancy rule, all mapped binding proteins; exact-coordinate ABC destinations expanded. Equal incoming cis-link weights.",
            curated="Full DoRothEA/CollecTRI directed prior; unambiguous signs retained; conflicting or absent signs unsigned.",
            activity="Nodes represent activity under an intervention. No reverse edges, PPI/GO similarity edges, or response labels added.",
        ),
        legacy_track_axis_verified=True,
        unresolved_AG_tracks=unresolved_tracks,
        curated_unresolved_records=raw_unresolved,
        curated_unresolved_sources=dict(sorted(unresolved_sources.items())),
        curated_unresolved_targets=dict(sorted(unresolved_targets.items())),
        curated_sign_conflicts=sum(len(v) > 1 for v in signs.values()),
        cached_cis_links_before=cis_before,
        cached_cis_links_after=len(cis_pairs),
        response_values_read=False,
        source_sha256=refs,
        graph_sha256=sha(args.out / "activity_graph.npz"),
        script_sha256=sha(Path(__file__)),
        seconds=time.perf_counter() - start,
    )
    (args.out / "graph_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
