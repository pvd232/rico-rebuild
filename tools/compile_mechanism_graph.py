"""Compile canonical, witnessed activity routes with separate RNA outputs.

No response values are loaded. Unknown stress engagement and state-to-activity
translations remain explicitly uncertain, learnable relations.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import tarfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import rdflib
from scipy import sparse

from rico.domain.identifiers import _index_hgnc_records, _resolve_hgnc_record
from rico.identifiers import GeneCatalog, GeneIdentity, load_gene_catalog
from tools.build_process_activity_graph import HGNC_SHA, ROOT, sha, write_jsonl
from tools.compile_directed_process_graph import directed_sides
from tools.compile_process_interventions import read_rows

GeneInterval = tuple[str, str, int, int, str]


def _index_gene_intervals(
    bins: dict[tuple[str, str, int], list[GeneInterval]],
    ensembl: dict[str, str],
    folder: Path,
    genes: dict[GeneInterval, str],
) -> None:
    """Index gene coordinates for strand-aware eCLIP overlap queries."""
    with gzip.open(folder / "gencode.v29.annotation.gtf.gz", "rt") as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            fields = line.rstrip().split("\t")
            if fields[2] != "gene":
                continue
            match = re.search(r'gene_id "([^"]+)"', fields[8])
            if match is None:
                raise ValueError("GTF gene row has no gene_id")
            ens = match[1].split(".")[0]
            if ens not in ensembl:
                continue
            chrom, start, end, strand = (
                fields[0],
                int(fields[3]) - 1,
                int(fields[4]),
                fields[6],
            )
            key = (ensembl[ens], chrom, start, end, strand)
            genes[key] = ens
            for b in range(start // 100000, end // 100000 + 1):
                bins[chrom, strand, b].append(key)


def eclip_targets(
    folder: Path, catalog: GeneCatalog, resolver: Callable[[str], str | None]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stranded peak/gene-body intersection; preserve ambiguous overlap witnesses."""
    ensembl = {r.ensembl_gene_id: r.hgnc_id for r in catalog.genes if r.ensembl_gene_id}
    bins = defaultdict(list)
    genes = {}
    _index_gene_intervals(bins, ensembl, folder, genes)
    selected = json.loads((folder / "selected_eclip_files.json").read_text())
    source_receipt = json.loads((folder / "source_receipt.json").read_text())
    assert source_receipt["files_complete"]
    assert (
        sha(folder / "gencode.v29.annotation.gtf.gz")
        == source_receipt["sources"]["gencode.v29.annotation.gtf.gz"]["sha256"]
    )
    edges = defaultdict(list)
    counts = Counter()
    for file in selected:
        accession = file["accession"]
        path = folder / "eclip" / (accession + ".bed.gz")
        source = resolver(file["target"]["label"])
        if source is None:
            counts["unmapped_RBP_files"] += 1
            continue
        assert path.exists(), accession
        assert sha(path) == source_receipt["sources"]["eclip/" + path.name]["sha256"]
        with gzip.open(path, "rt") as stream:
            for line_number, line in enumerate(stream, 1):
                f = line.rstrip().split("\t")
                if len(f) < 6 or f[5] not in ("+", "-"):
                    counts["invalid_peak"] += 1
                    continue
                chrom, start, end, strand = f[0], int(f[1]), int(f[2]), f[5]
                candidates = set()
                for b in range(start // 100000, end // 100000 + 1):
                    candidates.update(bins[chrom, strand, b])
                overlap = [g for g in candidates if g[2] < end and g[3] > start]
                counts["peaks"] += 1
                counts["peaks_mapped"] += bool(overlap)
                counts["ambiguous_peaks"] += len(overlap) > 1
                for gene in overlap:
                    # Keep a representative coordinate witness and total count
                    # below; the exact full peak files remain checksum pinned.
                    edges[source, gene[0]].append(
                        dict(
                            file=accession,
                            line=line_number,
                            chrom=chrom,
                            start=start,
                            end=end,
                            strand=strand,
                            gene_ensembl=genes[gene],
                            overlap_genes=len(overlap),
                        )
                    )
    rows = [
        dict(
            source=s,
            target=t,
            peak_count=len(w),
            witness=w[0],
            unknown_expression_sign=True,
        )
        for (s, t), w in sorted(edges.items())
    ]
    return rows, dict(
        counts, files=len(selected), RBPs=len({s for s, t in edges}), edges=len(edges)
    )


def _map_enabled_activities(
    RDF: type[rdflib.namespace.RDF],
    enabled: rdflib.URIRef,
    g: rdflib.Graph,
    member: tarfile.TarInfo,
    nodes: dict[str, dict[str, Any]],
    uniprot: dict[str, set[str]],
) -> dict[rdflib.term.Node, str]:
    """Resolve GO-CAM enabling proteins to canonical gene identities."""
    mapped = {}
    for activity, _, entity in g.triples((None, enabled, None)):
        ids = set()
        for t in g.objects(entity, RDF.type):
            text = str(t)
            if "uniprot" in text.lower():
                ids.update(uniprot.get(text.rsplit("/", 1)[-1], set()))
        if len(ids) == 1:
            key = "GOCAM:" + str(activity)
            nodes[key] = dict(
                id=key,
                enabled_by=next(iter(ids)),
                model=member.name,
                activity_types=sorted(map(str, g.objects(activity, RDF.type))),
            )
            mapped[activity] = key
    return mapped


def gocam_records(
    path: Path, uniprot: dict[str, set[str]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Keep activity instances and only explicit causal predicates, human enabled entities."""
    if not path.exists():
        return [], [], dict(status="source_unavailable")

    RDF = rdflib.RDF
    URI = rdflib.URIRef
    obo = "http://purl.obolibrary.org/obo/"
    enabled = URI(obo + "RO_0002333")
    # Preserve direct/indirect and sign as relation types; do not use GO co-annotation.
    relations = {
        "RO_0002411": ("gocam_upstream_unknown", 0),
        "RO_0002304": ("gocam_upstream_positive", 1),
        "RO_0002305": ("gocam_upstream_negative", -1),
        "RO_0002629": ("gocam_direct_positive", 1),
        "RO_0002630": ("gocam_direct_negative", -1),
    }
    nodes = {}
    edges = []
    counts = Counter()
    with tarfile.open(path, "r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.endswith(".ttl"):
                continue
            g = rdflib.Graph()
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("GO-CAM archive entry has no content")
            g.parse(data=stream.read(), format="turtle")
            # Taxon belongs to the model, not inferred from a mammalian symbol.
            taxa = {
                m for _, _, o in g for m in re.findall(r"NCBITaxon[_:/](\d+)", str(o))
            }
            if taxa != {"9606"}:
                continue
            counts["human_models"] += 1
            mapped = _map_enabled_activities(RDF, enabled, g, member, nodes, uniprot)
            for predicate, (relation, sign) in relations.items():
                for s, _, t in g.triples((None, URI(obo + predicate), None)):
                    if s in mapped and t in mapped:
                        edges.append(
                            dict(
                                source=mapped[s],
                                target=mapped[t],
                                relation=relation,
                                sign=sign,
                                model=member.name,
                                predicate=predicate,
                            )
                        )
    return (
        list(nodes.values()),
        edges,
        dict(counts, nodes=len(nodes), edges=len(edges), status="parsed"),
    )


def _physical_memberships(
    records: dict[str, dict[str, Any]], refgenes: dict[str, set[str]]
) -> Callable[[str], set[str]]:
    """Resolve nested physical entities to their gene members."""
    cache = {}

    def physical_genes(key: str, trail: frozenset[str] = frozenset()) -> set[str]:
        if key in cache:
            return cache[key]
        if key in trail:
            return set()
        r = records.get(key, {})
        out = set(refgenes[key])
        for rel in (
            "entityReference",
            "component",
            "memberPhysicalEntity",
            "memberEntityReference",
        ):
            for child in r.get("refs", {}).get(rel, []):
                out.update(physical_genes(child, trail | {key}))
        cache[key] = out
        return out

    return physical_genes


def _copy_prior_edges(
    add: Callable[..., None],
    ids: list[str],
    outaxis: dict[str, int],
    proc: Mapping[str, np.ndarray],
    z: dict[str, np.ndarray],
) -> None:
    """Transfer recorded directed prior relations into the mechanism graph."""
    for k, (s, t) in enumerate(z["signaling_signed_edges"].T):
        w = float(z["signaling_signed_weights"][k])
        add(
            ids[s],
            ids[t],
            "omnipath_signaling_positive" if w > 0 else "omnipath_signaling_negative",
            abs(w),
        )
    for k, (s, t) in enumerate(z["complex_dependency_edges"].T):
        add(ids[s], ids[t], "complex_required_component", 1.0)
    for s, t, r in zip(proc["edge_source"], proc["edge_target"], proc["edge_role"]):
        add(
            str(proc["process_ids"][s]),
            str(proc["process_ids"][t]),
            str(proc["relations"][r]),
        )
    for name in ("curated_signed", "curated_unsigned", "ag_proximal", "ag_distal"):
        for k, (s, t) in enumerate(z[name + "_edges"].T):
            h = str(z["hgnc_ids"][t])
            if h not in outaxis:
                continue
            w = float(z[name + "_weights"][k])
            rel = (
                (name + ("_positive" if w > 0 else "_negative"))
                if name == "curated_signed"
                else name
            )
            add(str(z["hgnc_ids"][s]), h, rel, abs(w), output=True)


def _compile_reaction_capacity_edges(
    add: Callable[..., None],
    axis: dict[str, int],
    outaxis: dict[str, int],
    physical_genes: Callable[[str], set[str]],
    processes: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
) -> None:
    """Connect physical reaction products to candidate downstream capacities."""
    for pid, row in processes.items():
        if "biopax_id" not in row:
            continue
        left, right = directed_sides(records[row["biopax_id"]])
        for entity in set(right) - set(left):
            physical = records[entity]
            members = physical_genes(entity)
            if physical["type"] == "Protein" and len(members) == 1:
                h = next(iter(members))
                if h in axis:
                    add(
                        pid,
                        h,
                        "product_state_to_activity_unknown",
                        witness=dict(entity=entity, reaction=row["biopax_id"]),
                    )
            if physical["type"] in ("Rna", "RnaRegion"):
                for h in members & outaxis.keys():
                    add(
                        pid,
                        h,
                        "reactome_RNA_product_unknown",
                        witness=dict(entity=entity, reaction=row["biopax_id"]),
                        output=True,
                    )


def _compile_expression_routes(
    add: Callable[..., None],
    assignments: list[dict[str, Any]],
    axis: dict[str, int],
    eclip: list[dict[str, Any]],
    outaxis: dict[str, int],
    processes: dict[str, dict[str, Any]],
    rbp_targets: dict[str, list[dict[str, Any]]],
) -> None:
    """Build witnessed RNA-binding and RNA-processing output routes."""
    for row in eclip:
        if row["source"] in axis and row["target"] in outaxis:
            rbp_targets[row["source"]].append(row)
            add(
                row["source"],
                row["target"],
                "eclip_RNA_binding_unknown",
                witness=row["witness"],
                output=True,
            )
    # Binding by a catalytic RNA-processing component supplies candidate process
    # targets, not established response signs or a universal co-membership edge.
    linked = set()
    for row in assignments:
        pid = row["process"]
        label = processes[pid]["label"].lower()
        if row["role"] != "catalyst_component" or not any(
            w in label
            for w in ("splic", "mrna", "rna degrad", "rna exosome", "polyadenyl")
        ):
            continue
        for binding in rbp_targets[row["gene"]]:
            pair = pid, binding["target"]
            if pair in linked:
                continue
            linked.add(pair)
            add(
                pid,
                binding["target"],
                "RNA_process_target_unknown",
                witness=dict(
                    component=row["gene"],
                    process_witness=row["witness"],
                    binding=binding["witness"],
                ),
                output=True,
            )


def _compile_activity_modules(
    add: Callable[..., None],
    axis: dict[str, int],
    camedges: list[dict[str, Any]],
    camnodes: list[dict[str, Any]],
) -> str:
    """Add GO-CAM activities and candidate mitochondrial stress engagement."""
    for row in camnodes:
        add(
            row["enabled_by"],
            row["id"],
            "gocam_enabled_by",
            witness=dict(model=row["model"]),
        )
    for row in camedges:
        add(row["source"], row["target"], row["relation"], witness=row)
    # Project a GO-CAM activity to its enabling protein's activity only as an
    # explicit unknown state translation; preserve the activity instance itself.
    for row in camnodes:
        add(
            row["id"],
            row["enabled_by"],
            "gocam_activity_translation_unknown",
            witness=dict(model=row["model"]),
        )
    mito = "STRESS:mitochondrial_dysfunction"
    collision = "STRESS:ribosome_collision"
    for pid in (
        "MITOPATH:Mitochondrial_ribosome",
        "MITOPATH:Mitochondrial_ribosome_assembly",
        "MITOPATH:Translation_factors",
    ):
        if pid in axis:
            add(
                pid,
                mito,
                "mitochondrial_stress_engagement_unknown",
                witness=dict(
                    process_assignment=pid,
                    claim="Candidate engagement learned from FIT; not every loss activates ISR",
                ),
            )
    return collision


def _compile_stress_seeds(
    add: Callable[..., None], collision: str, processes: dict[str, dict[str, Any]]
) -> None:
    """Connect declared process losses to candidate ribosome-collision stress."""
    for pid, row in processes.items():
        label = row["label"].lower()
        if "mitoch" not in label and any(
            w in label
            for w in (
                "80s ribosome",
                "peptide chain elongation",
                "translation termination",
            )
        ):
            add(
                pid,
                collision,
                "collision_engagement_unknown",
                witness=dict(
                    process=pid,
                    claim="Candidate engagement with unconstrained sign; impaired translation does not imply collision",
                ),
            )


def _compile_stress_routes(
    add: Callable[..., None],
    axis: dict[str, int],
    chains: list[tuple[str, str, str, str]],
    output_hgnc: np.ndarray,
    resolve: Callable[[str], str | None],
    terminal: dict[str, dict[tuple[int, int], float]],
) -> None:
    """Add curated stress event chains and separate expression-output routes."""
    for s, t, rel, pmc in chains:
        add(
            "STRESS:" + s,
            "STRESS:" + t,
            rel,
            witness=dict(pmc=pmc, claim="Curated event chain; K562 engagement learned"),
        )
    add(
        "STRESS:ATF4_translation",
        resolve("ATF4"),
        "stress_translation_to_TF_capacity",
        witness=dict(pmc="PMC7147832"),
    )
    atf4 = axis[_require_identity(resolve, "ATF4")]
    # Retain the state-specific ATF4 route as its own calibrated output channel;
    # do not bury its contribution among all generic inputs to the protein node.
    for relation, rows in list(terminal.items()):
        if not relation.startswith(("curated_", "ag_")):
            continue
        for (source, target), weight in list(rows.items()):
            if source == atf4:
                add(
                    "STRESS:ATF4_translation",
                    str(output_hgnc[target]),
                    "stress_" + relation,
                    weight,
                    witness=dict(
                        pmc="PMC7147832",
                        terminal_source=resolve("ATF4"),
                        terminal_prior=relation,
                    ),
                    output=True,
                )
    for symbol in ("MAPK14", "MAPK8"):
        add(
            "STRESS:ZAKalpha_active",
            resolve(symbol),
            "stress_SAPK_activation",
            witness=dict(
                pmc="PMC7384957",
                claim="Pathway-level activation; intermediate kinases not claimed direct",
            ),
        )


def _serialize_edge_tables(
    arrays: dict[str, np.ndarray],
    edges: dict[str, dict[tuple[int, int], float]],
    terminal: dict[str, dict[tuple[int, int], float]],
) -> None:
    """Store sorted relation indices and weights on the declared graph axes."""
    for prefix, collection in [("edge", edges), ("output", terminal)]:
        for i, name in enumerate(sorted(collection)):
            pairs = sorted(collection[name])
            arrays[f"{prefix}_{i}_index"] = np.asarray(pairs, np.int64).T
            arrays[f"{prefix}_{i}_weight"] = np.array(
                [collection[name][p] for p in pairs], np.float32
            )


def _resolve_mechanism_identities(
    a: argparse.Namespace, catalog: GeneCatalog
) -> tuple[dict[str, GeneIdentity], Callable[[str], str | None], dict[str, set[str]]]:
    """Resolve mechanism participants within the canonical gene catalog."""
    canonical = {r.hgnc_id: r for r in catalog.genes}
    hgnc = (
        a.root
        / f"graph_context_prior_recovery/36095850817/payloads/{HGNC_SHA}/hgnc_complete_set.json"
    )
    assert sha(hgnc) == HGNC_SHA
    docs = json.loads(hgnc.read_text())["response"]["docs"]
    approved, previous, aliases, _ = _index_hgnc_records(docs)

    def resolve(label: str) -> str | None:
        try:
            r, _ = _resolve_hgnc_record(
                label, "", approved=approved, previous=previous, aliases=aliases
            )
        except ValueError:
            return None
        return r["hgnc_id"] if r["hgnc_id"] in canonical else None

    uniprot = defaultdict(set)
    for r in docs:
        if r["hgnc_id"] in canonical:
            for u in r.get("uniprot_ids", []):
                uniprot[u].add(r["hgnc_id"])
    return canonical, resolve, uniprot


def _require_identity(resolve: Callable[[str], str | None], symbol: str) -> str:
    """Require an unambiguous gene identity for a declared stress participant."""
    identity = resolve(symbol)
    if identity is None:
        raise ValueError(f"Unresolved stress participant: {symbol}")
    return identity


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    assets = repo / "archive/reports/direct_mil_gap/regulatory_priors"

    catalog = load_gene_catalog(assets / "process_v1/gene_catalog_extended.json")
    canonical, resolve, uniprot = _resolve_mechanism_identities(a, catalog)
    activity_path = (
        repo
        / "archive/reports/direct_mil_gap/regulatory_gpu_resident/connectivity/activity_graph.npz"
    )
    assert (
        sha(activity_path)
        == "e5706e3a06621f8b94fb6768da4db47031ce32f43f4b2b7203eba81f7607d782"
    )
    z = dict(np.load(activity_path, allow_pickle=False))
    process_path = assets / "directed_activity_v1/directed_process_graph.npz"
    pr = json.loads((assets / "directed_activity_v1/graph_receipt.json").read_text())
    assert sha(process_path) == pr["graph_sha256"]
    proc = dict(np.load(process_path, allow_pickle=False))
    original_receipt = json.loads(
        (assets / "process_v1/graph_receipt.json").read_text()
    )
    for name in (
        "biopax_records.jsonl.gz",
        "reference_gene_mapping.jsonl.gz",
        "processes.jsonl.gz",
        "gene_process_assignments.jsonl.gz",
    ):
        assert (
            sha(assets / "process_v1" / name)
            == original_receipt["artifact_sha256"][name]
        )
    records = {
        r["id"]: r for r in read_rows(assets / "process_v1/biopax_records.jsonl.gz")
    }
    processes = {
        r["id"]: r for r in read_rows(assets / "process_v1/processes.jsonl.gz")
    }
    assignments = list(
        read_rows(assets / "process_v1/gene_process_assignments.jsonl.gz")
    )
    refgenes = defaultdict(set)
    for r in read_rows(assets / "process_v1/reference_gene_mapping.jsonl.gz"):
        refgenes[r["reference"]].add(r["hgnc_id"])
    physical_genes = _physical_memberships(records, refgenes)

    eclip, eclip_receipt = eclip_targets(a.sources, catalog, resolve)
    write_jsonl(a.out / "eclip_target_witnesses.jsonl.gz", eclip)
    print("ECLIP_COMPILED", json.dumps(eclip_receipt), flush=True)
    camnodes, camedges, camreceipt = gocam_records(
        a.sources / "pathway_like_go_cams.ttl.tar.gz", uniprot
    )
    write_jsonl(a.out / "gocam_witnesses.jsonl.gz", camedges)
    print("GOCAM_COMPILED", json.dumps(camreceipt), flush=True)
    stress = [
        ("mitochondrial_dysfunction", None),
        ("OMA1_active", "OMA1"),
        ("DELE1_cytosolic_cleaved", "DELE1"),
        ("HRI_active", "EIF2AK1"),
        ("eIF2alpha_phosphorylated", "EIF2S1"),
        ("ATF4_translation", "ATF4"),
        ("ribosome_collision", None),
        ("ZAKalpha_active", "MAP3K20"),
        ("GCN2_active", "EIF2AK4"),
    ]
    extra_genes = sorted({r["enabled_by"] for r in camnodes} - set(z["hgnc_ids"]))
    ids = (
        list(z["hgnc_ids"])
        + extra_genes
        + list(proc["process_ids"])
        + [r["id"] for r in camnodes]
        + ["STRESS:" + s for s, _ in stress]
    )
    assert len(ids) == len(set(ids))
    axis = {s: i for i, s in enumerate(ids)}
    n = len(ids)
    for h in z["hgnc_ids"]:
        assert (
            str(h).startswith(("COMPLEX:", "UNMAPPED:ENSG")) or str(h) in canonical
        ), h
    pindex = np.array([axis[s] for s in proc["process_ids"]])
    output_hgnc = z["hgnc_ids"][z["output_nodes"]]
    outaxis = {h: i for i, h in enumerate(output_hgnc)}
    edges = defaultdict(dict)
    terminal = defaultdict(dict)
    witnesses = []

    def add(
        s: str,
        t: str | None,
        rel: str,
        weight: float = 1.0,
        witness: dict[str, Any] | None = None,
        output: bool = False,
    ) -> None:
        if t is None:
            raise ValueError(f"Unresolved target for {rel}: {s}")
        table = terminal if output else edges
        si = axis[s]
        ti = outaxis[t] if output else axis[t]
        table[rel][si, ti] = weight
        if witness:
            witnesses.append(
                dict(source=s, target=t, relation=rel, output=output, witness=witness)
            )

    # Existing signed protein signaling and explicit complex membership retained.
    _copy_prior_edges(add, ids, outaxis, proc, z)
    # Exact physical state products provide candidate bridges; signs remain unknown.
    _compile_reaction_capacity_edges(
        add, axis, outaxis, physical_genes, processes, records
    )
    rbp_targets = defaultdict(list)
    _compile_expression_routes(
        add, assignments, axis, eclip, outaxis, processes, rbp_targets
    )
    collision = _compile_activity_modules(add, axis, camedges, camnodes)
    _compile_stress_seeds(add, collision, processes)
    chains = [
        (
            "mitochondrial_dysfunction",
            "OMA1_active",
            "stress_protease_activation",
            "PMC7147832",
        ),
        (
            "OMA1_active",
            "DELE1_cytosolic_cleaved",
            "stress_proteolysis_release",
            "PMC7147832",
        ),
        (
            "DELE1_cytosolic_cleaved",
            "HRI_active",
            "stress_kinase_activation",
            "PMC7147832",
        ),
        (
            "HRI_active",
            "eIF2alpha_phosphorylated",
            "stress_phosphorylation",
            "PMC7147832",
        ),
        (
            "eIF2alpha_phosphorylated",
            "ATF4_translation",
            "stress_selective_translation",
            "PMC7147832",
        ),
        (
            "ribosome_collision",
            "ZAKalpha_active",
            "stress_collision_sensing",
            "PMC7384957",
        ),
        ("ribosome_collision", "GCN2_active", "stress_collision_ISR", "PMC7384957"),
        (
            "GCN2_active",
            "eIF2alpha_phosphorylated",
            "stress_phosphorylation",
            "PMC7384957",
        ),
    ]
    _compile_stress_routes(add, axis, chains, output_hgnc, resolve, terminal)
    arrays = dict(
        state_ids=np.asarray(ids),
        gene_ids=np.asarray(z["hgnc_ids"]),
        process_ids=proc["process_ids"],
        output_genes=z["output_genes"],
        output_hgnc=output_hgnc,
        perturbations=proc["perturbations"],
        hgnc_ids=proc["hgnc_ids"],
        splits=proc["splits"],
        seed_query=proc["seed_query"],
        seed_node=pindex[proc["seed_node"]],
        seed_role=proc["seed_role"],
        seed_value=proc["seed_value"],
        query_gene_nodes=np.array([axis[h] for h in proc["hgnc_ids"]]),
        stress_nodes=np.array([axis["STRESS:" + s] for s, _ in stress]),
        stress_required_gene=np.array(
            [axis[_require_identity(resolve, g)] if g else -1 for _, g in stress]
        ),
        relation_names=np.array(sorted(edges)),
        output_relations=np.array(sorted(terminal)),
    )
    arrays["process_group"] = np.full(n, -1, np.int64)
    arrays["process_group"][pindex] = proc["output_group"]
    _serialize_edge_tables(arrays, edges, terminal)
    # Reachability is audited on actual bounded-depth runtime topology. Unknown
    # bridges stay visible in the ledger; these are candidate, not proven routes.
    depth = 12
    pairs = [p for rows in edges.values() for p in rows]
    s, t = np.array(pairs).T
    # Reverse reachability needs one state vector per terminal relation, rather
    # than a potentially dense state-by-perturbation matrix.
    reverse = sparse.csr_matrix((np.ones(len(s), bool), (s, t)), shape=(n, n))
    seed = sparse.csr_matrix(
        (
            np.ones(len(proc["seed_query"]), bool),
            (proc["seed_query"], arrays["seed_node"]),
        ),
        shape=(len(proc["hgnc_ids"]), n),
    )
    ledger = []
    coverage = {}
    masks = []
    for name, rows in terminal.items():
        terminal_sources = np.unique(np.array(list(rows))[:, 0])
        reachable = np.zeros(n, bool)
        reachable[terminal_sources] = True
        for _ in range(depth):
            reachable |= reverse @ reachable
        covered = (seed @ reachable) | reachable[arrays["query_gene_nodes"]]
        masks.append(covered)
        coverage[name] = {
            split: int(covered[proc["splits"] == split].sum())
            for split in ("fit", "tune", "hold")
        }
    has = np.any(masks, axis=0)
    arrays["coverage"] = has
    for q, h in enumerate(proc["hgnc_ids"]):
        ledger.append(
            dict(
                hgnc_id=h,
                perturbation=str(proc["perturbations"][q]),
                split=str(proc["splits"][q]),
                candidate_output_path=bool(has[q]),
            )
        )
    write_jsonl(a.out / "route_witnesses.jsonl.gz", witnesses)
    write_jsonl(a.out / "coverage_ledger.jsonl.gz", ledger)
    np.savez_compressed(a.out / "mechanism_graph.npz", **arrays)
    receipt = dict(
        schema="rico.mechanism_graph.v1",
        graph_sha256=sha(a.out / "mechanism_graph.npz"),
        depth=depth,
        canonical_catalog_sha256=sha(assets / "process_v1/gene_catalog_extended.json"),
        process_graph_sha256=sha(process_path),
        signaling_AG_graph_sha256=sha(activity_path),
        sources_receipt_sha256=sha(a.sources / "source_receipt.json"),
        inherited_unresolved_axis_ids=[
            str(h) for h in z["hgnc_ids"] if str(h).startswith("UNMAPPED:")
        ],
        unresolved_policy="Preserve pinned expression-axis placeholders; no alias mapping or new external joins.",
        states=n,
        edges={k: len(v) for k, v in edges.items()},
        outputs={k: len(v) for k, v in terminal.items()},
        eclip=eclip_receipt,
        gocam=camreceipt,
        coverage_by_output=coverage,
        coverage={
            split: int(has[proc["splits"] == split].sum())
            for split in ("fit", "tune", "hold")
        },
        response_values_read=False,
        external_response_data=False,
        limitations=[
            "Stress engagement and protein-state-to-activity translation are uncertain learned couplings.",
            "eCLIP peak overlap provides candidate transcript targets, no response direction or magnitude.",
            "Generic human signaling is not verified K562 activity; no RNA-output feedback to protein activity.",
            "Complex component minimum is a required-component capacity model, not measured subunit essentiality.",
        ],
    )
    (a.out / "graph_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
