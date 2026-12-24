"""Compile exact human GO-CAM activity identities and directed RO relations."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import numpy as np
from rdflib import OWL, RDF, Graph, URIRef
from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

OBO = "http://purl.obolibrary.org/obo/"
TAXON = URIRef("https://w3id.org/biolink/vocab/in_taxon")
HUMAN = URIRef(OBO + "NCBITaxon_9606")
ENABLED_BY = URIRef(OBO + "RO_0002333")
EVIDENCE = URIRef("http://geneontology.org/lego/evidence")
PREFIX = "v2:functional:gocam:"
RELATIONS = {
    "RO_0002629": 1,
    "RO_0002630": -1,
    "RO_0002413": 0,
    "RO_0002411": 0,
    "RO_0002304": 0,
    "RO_0002305": 0,
}
INPUTS = {
    "p74": (
        "inputs/recovered/p7_gocam_graph/P74.npz",
        "14028f23578705c9058b37381c24b96993e2df25902d628ce467946dec7de3d3",
    ),
    "hgnc": (
        "inputs/recovered/p7_gocam_graph/hgnc.json",
        "54b5b60ab82d1640a66e98fb4eec2f30ba5807c2d5c684150f17f72554cd39aa",
    ),
    "models": (
        "archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/pathway_like_go_cams.ttl.tar.gz",
        "5675e36ddee332d5e8b6d22fdd826427741eb570cddc0d3f32f8d64d036df661",
    ),
}


@dataclass(frozen=True)
class Activity:
    """One activity in its original model context; no coalescing by gene."""

    state: str
    model: str
    activity: str
    member: str
    member_sha256: str
    types: tuple[str, ...]
    enablers: tuple[str, ...]
    entity_types: tuple[str, ...]
    hgnc: str | None


@dataclass(frozen=True)
class Edge:
    """Verbatim source relation, with source model and member digest."""

    source: str
    target: str
    relation: str
    sign: int
    witness: str


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def hgnc_mapping(document: dict[str, object]) -> dict[str, str]:
    """Map accessions only when one approved HGNC gene declares them."""
    response = document["response"]
    if not isinstance(response, dict):
        raise ValueError("HGNC response")
    mapping: dict[str, set[str]] = defaultdict(set)
    for item in response["docs"]:
        if item["status"] != "Approved":
            continue
        for accession in item.get("uniprot_ids", []):
            mapping[accession].add(item["hgnc_id"])
    return {
        accession: next(iter(genes))
        for accession, genes in mapping.items()
        if len(genes) == 1
    }


def accession(iri: str) -> str | None:
    """Recognize exact UniProt URI forms; do not infer from gene names."""
    for prefix in (
        "http://identifiers.org/uniprot/",
        "https://identifiers.org/uniprot/",
        "http://purl.uniprot.org/uniprot/",
        "https://purl.uniprot.org/uniprot/",
    ):
        if iri.startswith(prefix):
            return iri.removeprefix(prefix)
    return None


def evidence(
    graph: Graph, source: URIRef, predicate: URIRef, target: URIRef
) -> list[str]:
    """Evidence predicates attached to the exact source axiom (not nearby nodes)."""
    result: set[str] = set()
    for axiom in graph.subjects(OWL.annotatedSource, source):
        if (axiom, OWL.annotatedProperty, predicate) not in graph or (
            axiom,
            OWL.annotatedTarget,
            target,
        ) not in graph:
            continue
        for node in graph.objects(axiom, EVIDENCE):
            for prop, value in graph.predicate_objects(node):
                if isinstance(value, URIRef) or value.__class__.__name__ == "Literal":
                    result.add(f"{prop}={value}")
    return sorted(result)


def parse_model(
    raw: bytes, member: str, mapping: dict[str, str], counts: Counter[str]
) -> tuple[list[Activity], list[Edge]]:
    """Retain explicit human activity identities and only witnessed RDF relations."""
    graph = Graph().parse(data=raw, format="turtle")
    ontologies = set(graph.subjects(RDF.type, OWL.Ontology))
    taxa = {value for model in ontologies for value in graph.objects(model, TAXON)}
    if len(ontologies) != 1 or taxa != {HUMAN}:
        counts["non_exact_human_or_ambiguous_model"] += 1
        return [], []
    model = str(next(iter(ontologies)))
    counts["human_models"] += 1
    digest = sha(raw)
    nodes = set(graph.subjects(ENABLED_BY, None))
    activities = {}
    for node in nodes:
        if not isinstance(node, URIRef):
            counts["non_iri_activity"] += 1
            continue
        enablers = set(graph.objects(node, ENABLED_BY))
        types = {
            str(kind) for entity in enablers for kind in graph.objects(entity, RDF.type)
        }
        accessions = {x for kind in types if (x := accession(kind)) is not None}
        gene = None
        if len(enablers) == 1 and len(accessions) == 1:
            gene = mapping.get(next(iter(accessions)))
        state = f"{PREFIX}{model}|{node}"
        activities[node] = Activity(
            state,
            model,
            str(node),
            member,
            digest,
            tuple(sorted(str(x) for x in graph.objects(node, RDF.type))),
            tuple(sorted(map(str, enablers))),
            tuple(sorted(types)),
            gene,
        )
    counts["explicit_activity_nodes"] += len(activities)
    edges = []
    for relation, sign in RELATIONS.items():
        predicate = URIRef(OBO + relation)
        for source, target in graph.subject_objects(predicate):
            counts[f"raw_{relation}"] += 1
            if source not in activities or target not in activities:
                counts[f"nonexplicit_endpoint_{relation}"] += 1
                continue
            witness = json.dumps(
                {
                    "member": member,
                    "member_sha256": digest,
                    "model": model,
                    "source": str(source),
                    "predicate": str(predicate),
                    "target": str(target),
                    "evidence": evidence(graph, source, predicate, target),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            edges.append(
                Edge(
                    activities[source].state,
                    activities[target].state,
                    relation,
                    sign,
                    witness,
                )
            )
            counts[f"activity_{relation}"] += 1
    return list(activities.values()), edges


def collect(
    models: bytes, mapping: dict[str, str]
) -> tuple[list[Activity], list[Edge], Counter[str]]:
    """Read every declared RDF member, reject duplicated activity identities."""
    counts: Counter[str] = Counter()
    activities = []
    edges = []
    with tarfile.open(fileobj=io.BytesIO(models), mode="r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".ttl"):
                continue
            payload = archive.extractfile(member)
            if payload is None:
                raise ValueError(member.name)
            counts["rdf_members"] += 1
            nodes, links = parse_model(payload.read(), member.name, mapping, counts)
            activities.extend(nodes)
            edges.extend(links)
    activities.sort(key=lambda node: node.state)
    if len({node.state for node in activities}) != len(activities):
        raise ValueError("Duplicate model-context activity identity")
    return (
        activities,
        sorted(edges, key=lambda e: (e.source, e.target, e.relation)),
        counts,
    )


def merge(
    base: dict[str, np.ndarray], activities: list[Activity], edges: list[Edge]
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Preserve the original axis; append distinct activities and signed evidence."""
    states = base["state_ids"]
    if not np.array_equal(states, base["process_ids"]):
        raise ValueError("P74 process axes do not agree")
    if any(str(x).startswith(PREFIX) for x in states):
        raise ValueError("base already contains new GO-CAM activity states")
    if not len(activities):
        raise ValueError("No explicit activity nodes")
    n = len(states)
    index = {node.state: n + i for i, node in enumerate(activities)}
    genes = {str(gene): i for i, gene in enumerate(base["hgnc_ids"])}
    seeded = [
        (index[node.state], genes[node.hgnc])
        for node in activities
        if node.hgnc is not None and node.hgnc in genes
    ]
    added = np.asarray([node.state for node in activities], dtype=str)
    graph = dict(base)
    graph["state_ids"] = np.concatenate((states, added))
    graph["process_ids"] = graph["state_ids"].copy()
    # A unique group for every new model-context activity: no unsupported folding.
    start = int(base["process_group"].max()) + 1
    graph["process_group"] = np.concatenate(
        (base["process_group"], np.arange(start, start + len(added), dtype=np.int64))
    )
    seeds = np.asarray(seeded, dtype=np.int64).reshape(-1, 2)
    for key, values in (
        ("seed_node", seeds[:, 0]),
        ("seed_query", seeds[:, 1]),
        ("seed_role", np.zeros(len(seeds), dtype=np.int64)),
        ("seed_value", np.ones(len(seeds), dtype=np.float32)),
    ):
        graph[key] = np.concatenate((base[key], values))
    signed: dict[tuple[str, str], set[int]] = defaultdict(set)
    for link in edges:
        if link.sign:
            signed[(link.source, link.target)].add(link.sign)
    conflicting = {pair for pair, signs in signed.items() if len(signs) != 1}
    # Contradictory signed pairs stay in audit, never enter a signed operator.
    kept = [e for e in edges if not e.sign or (e.source, e.target) not in conflicting]
    graph["edge_source"] = np.asarray([index[e.source] for e in kept], dtype=np.int64)
    graph["edge_target"] = np.asarray([index[e.target] for e in kept], dtype=np.int64)
    graph["edge_relation"] = np.asarray([e.relation for e in kept], dtype=str)
    graph["edge_sign"] = np.asarray([e.sign for e in kept], dtype=np.int64)
    graph["edge_witness"] = np.asarray([e.witness for e in kept], dtype=str)
    reach = {i for i, _ in seeded}
    waves = []
    for _ in range(2):
        reached = {
            int(v)
            for u, v, s in zip(
                graph["edge_source"],
                graph["edge_target"],
                graph["edge_sign"],
                strict=True,
            )
            if s and int(u) in reach
        }
        waves.append(len(reached - reach))
        reach |= reached
    return graph, dict(
        original_states=n,
        new_activities=len(activities),
        seeded_activities=len(seeds),
        seeded_genes=len({i for _, i in seeded}),
        mapped_activities=sum(x.hgnc is not None for x in activities),
        signed_pairs=len(signed) - len(conflicting),
        conflicting_pairs=sorted(conflicting),
        kept_relations=len(kept),
        typed_counts=dict(Counter(e.relation for e in kept)),
        new_reachable_activities_by_hop=waves,
        quarantined=[
            asdict(e) for e in edges if e.sign and (e.source, e.target) in conflicting
        ],
    )


def causal_coverage(graph: dict[str, np.ndarray], old_states: int) -> dict[str, object]:
    """Count metadata-only query reach on the actual signed normalized operator."""
    signs: dict[tuple[int, int], int] = {
        (int(u), int(v)): int(sign)
        for u, v, sign in zip(
            graph["edge_source"], graph["edge_target"], graph["edge_sign"], strict=True
        )
        if sign
    }
    incoming = Counter(v for _, v in signs)
    outgoing: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (u, v), sign in signs.items():
        outgoing[u].append((v, sign / incoming[v]))
    seeds: dict[int, set[int]] = defaultdict(set)
    for node, query in zip(graph["seed_node"], graph["seed_query"], strict=True):
        if int(node) >= old_states:
            seeds[int(query)].add(int(node))
    splits = {}
    for split, first, last in (("FIT", 0, 1703), ("TUNE", 1703, 1785)):
        n_seed = n_one = n_two = n_new = 0
        one_nodes: set[int] = set()
        two_nodes: set[int] = set()
        for query in range(first, last):
            initial = {i: -1.0 for i in seeds.get(query, set())}
            if not initial:
                continue
            n_seed += 1
            term = initial
            hops = []
            for _ in range(2):
                next_term: dict[int, float] = defaultdict(float)
                for u, value in term.items():
                    for v, weight in outgoing[u]:
                        next_term[v] += value * weight
                term = {k: v for k, v in next_term.items() if abs(v) > 1e-12}
                hops.append(term)
            one, two = hops
            n_one += bool(one)
            n_two += bool(two)
            one_nodes.update(one)
            two_nodes.update(two)
            n_new += bool((set(one) | set(two)) - set(initial))
        splits[split] = dict(
            total_queries=last - first,
            seeded_queries=n_seed,
            nonzero_one_hop_queries=n_one,
            nonzero_two_hop_queries=n_two,
            queries_reaching_new_states=n_new,
            unique_one_hop_states=len(one_nodes),
            unique_two_hop_states=len(two_nodes),
        )
    connected = set(outgoing) | set(incoming)
    seeded_nodes = set().union(*seeds.values()) if seeds else set()
    return dict(
        positive_edges=sum(sign > 0 for sign in signs.values()),
        negative_edges=sum(sign < 0 for sign in signs.values()),
        directly_signed_connected_activity_nodes=len(connected),
        directly_signed_isolated_activity_nodes=len(graph["state_ids"])
        - old_states
        - len(connected),
        directly_signed_connected_seeded_activity_nodes=len(connected & seeded_nodes),
        directly_signed_isolated_seeded_activity_nodes=len(seeded_nodes - connected),
        directly_signed_source_nodes=len(outgoing),
        directly_signed_target_nodes=len(incoming),
        max_out_degree=max(map(len, outgoing.values()), default=0),
        max_in_degree=max(incoming.values(), default=0),
        splits=splits,
        axis_provenance="01MACZBK01G64ZC0NK4RFPHM3T; FIT first 1,703; TUNE next 82",
        note="Metadata-only signed transport support, no prediction or response values.",
    )


@build(config=BuildConfig)
def compile_graph(context: StageContext[BuildConfig]) -> None:
    """Verify source bytes and publish graph and explicit source witnesses."""
    for name, (_, digest) in INPUTS.items():
        if sha(context.input_file(name).read_bytes()) != digest:
            raise ValueError(f"Source digest differs: {name}")
    with np.load(
        io.BytesIO(context.input_file("p74").read_bytes()), allow_pickle=False
    ) as original:
        base = {key: original[key] for key in original.files}
    mapping = hgnc_mapping(json.loads(context.input_file("hgnc").read_bytes()))
    activities, edges, counts = collect(
        context.input_file("models").read_bytes(), mapping
    )
    graph, summary = merge(base, activities, edges)
    if len(graph["hgnc_ids"]) != 2057:
        raise ValueError("Pinned split axis length differs")
    summary["causal_query_coverage"] = causal_coverage(graph, len(base["state_ids"]))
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
    context.outputs["audit"].write_text(
        json.dumps(
            {
                "sources": {
                    name: {"path": path, "sha256": digest}
                    for name, (path, digest) in INPUTS.items()
                },
                "source_audit": "01MAE50DX80V3DNBHEQ0XT5QKN",
                "predicate_semantics": {
                    "official_model_documentation": "https://geneontology.org/docs/gocam-overview/",
                    "official_relation_ontology": "https://github.com/oborel/obo-relations",
                    "direct_positive": "RO_0002629",
                    "direct_negative": "RO_0002630",
                    "rule": "Only direct signed RO relations enter the operator; no membership or input-provision signs.",
                },
                "counts": dict(counts),
                "graph": summary,
                "activity_records": [asdict(node) for node in activities],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        json.dumps({"counts": dict(counts), "graph": summary}, sort_keys=True),
        flush=True,
    )


def main() -> None:
    declaration = stage(
        compile_graph,
        stage_id="p7_gocam_graph",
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
    result = execution.run(
        plan(stage=declaration, output="graph", framework="numpy", seed=123465)
    )
    api.verify_run(run=result.path)
    print(result.run_id, result.path, flush=True)


if __name__ == "__main__":
    main()
