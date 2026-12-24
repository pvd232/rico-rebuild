"""Compile explicit GO biological-process memberships for the pinned P7 graph."""

from __future__ import annotations

import gzip
import json
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import BinaryIO

import numpy as np
from rdflib import OWL, RDF, Graph, URIRef
from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build
from viper.storage import workflow

from rico.domain.mil.programs import process_sources
from rico.domain.mil.serialization import file_sha256
from rico.experiments.p7_gocam_graph import ENABLED_BY, HUMAN, OBO, TAXON

GRAPH_SHA = "2045048d62f430369434b9204a680b5ed5c011fee42f21910e90f45dd99d5f61"
GOA_SHA = "938917f502ae4448babbcaf85019e4def54aaf6aa823b0a7ea894f4ad3da6ccb"
BIOPAX_SHA = "9efcec911b0c9bb6b31c86fd44006a7b0a1dc6ca099ff0d8157cfe2b64db1ec2"
GOCAM_SHA = "5675e36ddee332d5e8b6d22fdd826427741eb570cddc0d3f32f8d64d036df661"
PART_OF = URIRef(OBO + "BFO_0000050")
GOA_PREFIX = "v2:functional:goa_human:process:"
MODEL_PREFIX = "v2:functional:go_cam:activity:"
ACTIVITY_PREFIX = "v2:functional:gocam:"
REACTOME_PREFIX = "REACTOME:"


def nearest_bp(
    state: str, direct: dict[str, dict[str, set[str]]], parents: dict[str, set[str]]
) -> dict[str, set[str]]:
    """Retain exact direct memberships, else nearest explicitly annotated ancestors."""
    seen: set[str] = set()
    layer = {state}
    distance = 0
    while layer:
        matches: dict[str, set[str]] = defaultdict(set)
        for node in layer:
            for term, witnesses in direct.get(node, {}).items():
                matches[term].update(
                    f"{state}|{distance}|{node}|{w}" for w in witnesses
                )
        if matches:
            return dict(matches)
        seen.update(layer)
        layer = {parent for node in layer for parent in parents.get(node, ())} - seen
        distance += 1
    return {}


def grouped_membership(
    state_group: np.ndarray, rows: np.ndarray, cols: np.ndarray, n_groups: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal share per mapped state, then unit mass per existing source-qualified group."""
    per_state = np.bincount(rows, minlength=len(state_group))
    values: dict[tuple[int, int], float] = defaultdict(float)
    for row, col in zip(rows, cols, strict=True):
        values[int(state_group[row]), int(col)] += 1.0 / per_state[row]
    keys = sorted(values)
    group = np.asarray([r for r, _ in keys], dtype=np.int64)
    term = np.asarray([c for _, c in keys], dtype=np.int64)
    weight = np.asarray([values[k] for k in keys], dtype=np.float64)
    mass = np.bincount(group, weights=weight, minlength=n_groups)
    return group, term, weight / mass[group]


def goa_bp(stream: BinaryIO) -> set[str]:
    """Use the authenticated GOA aspect column, never infer BP from a gene overlap."""
    aspects: dict[str, set[str]] = defaultdict(set)
    with gzip.open(stream, "rt") as f:
        for line in f:
            if line.startswith("!"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) > 8:
                aspects[fields[4]].add(fields[8])
    return {term for term, types in aspects.items() if types == {"P"}}


def reactome_memberships(
    stream: BinaryIO, ids: set[str], bp: set[str]
) -> dict[str, dict[str, set[str]]]:
    """Match native BioPAX identifiers and explicit typed GO cross-references."""
    xrefs: dict[str, str] = {}
    refs: dict[str, list[str]] = {}
    parents: dict[str, set[str]] = defaultdict(set)
    with gzip.open(stream, "rt") as f:
        for line in f:
            row = json.loads(line)
            identifier = row["id"]
            kind = row["type"]
            links = row["refs"]
            vals = row["values"]
            if kind in ("RelationshipXref", "UnificationXref") and vals.get("db") == [
                "GENE ONTOLOGY"
            ]:
                terms = vals.get("id", [])
                types = links.get("relationshipType", [])
                if len(terms) == 1 and (
                    "RelationshipTypeVocabulary4" in types
                    or (terms[0] in bp and "RelationshipTypeVocabulary2" not in types)
                ):
                    xrefs[identifier] = terms[0]
            if identifier in ids or kind == "Pathway":
                refs[identifier] = links.get("xref", [])
            if kind == "Pathway":
                for child in links.get("pathwayComponent", []):
                    parents[child].add(identifier)
    direct: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for identifier, links in refs.items():
        for link in links:
            if link in xrefs:
                direct[identifier][xrefs[link]].add(link)
    return {
        REACTOME_PREFIX + identifier: nearest_bp(identifier, direct, parents)
        for identifier in ids
    }


def explicit_bp(
    graph: Graph, activity: URIRef, member: str, bp: set[str]
) -> list[tuple[str, str]]:
    """Return witnessed direct part_of GO-BP assertions only."""
    result = []
    for target in graph.objects(activity, PART_OF):
        for kind in graph.objects(target, RDF.type):
            iri = str(kind)
            if iri.startswith(OBO + "GO_"):
                term = "GO:" + iri.removeprefix(OBO + "GO_")
                if term in bp:
                    result.append((term, f"{member}|{activity}|{target}|{iri}"))
    return result


def gocam_memberships(
    stream: BinaryIO, ids: set[str], bp: set[str]
) -> dict[str, dict[str, set[str]]]:
    """Read only direct activity part_of assertions with explicit BP target types."""
    result: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    with tarfile.open(fileobj=stream, mode="r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".ttl"):
                continue
            raw = archive.extractfile(member)
            if raw is None:
                continue
            graph = Graph().parse(data=raw.read(), format="turtle")
            models = set(graph.subjects(RDF.type, OWL.Ontology))
            if len(models) != 1 or {
                value for m in models for value in graph.objects(m, TAXON)
            } != {HUMAN}:
                continue
            model = str(next(iter(models)))
            old = MODEL_PREFIX + member.name
            for activity in set(graph.subjects(ENABLED_BY, None)):
                key = ACTIVITY_PREFIX + model + "|" + str(activity)
                selected = [k for k in (key, old) if k in ids]
                if not selected or not isinstance(activity, URIRef):
                    continue
                for term, witness in explicit_bp(graph, activity, member.name, bp):
                    for k in selected:
                        result[k][term].add(witness)
    return result


@build(config=BuildConfig)
def compile_membership(context: StageContext[BuildConfig]) -> None:
    """Publish exact state and grouped memberships, source witnesses, and coverage."""
    expected = {
        "graph": GRAPH_SHA,
        "goa": GOA_SHA,
        "biopax": BIOPAX_SHA,
        "gocam": GOCAM_SHA,
    }
    for key, digest in expected.items():
        if file_sha256(context.input_file(key)) != digest:
            raise ValueError("Changed prototype source: " + key)
    with (
        context.input_file("graph").open() as f,
        np.load(f, allow_pickle=False) as archive,
    ):
        graph = dict(archive)
    ids = graph["state_ids"].astype(str)
    sources = process_sources(graph)
    with context.input_file("goa").open() as f:
        bp = goa_bp(f)
    with context.input_file("biopax").open() as f:
        memberships = reactome_memberships(
            f,
            {
                x.removeprefix(REACTOME_PREFIX)
                for x in ids
                if x.startswith(REACTOME_PREFIX)
            },
            bp,
        )
    with context.input_file("gocam").open() as f:
        memberships.update(gocam_memberships(f, set(ids), bp))
    for state in ids:
        if state.startswith(GOA_PREFIX):
            term = state.removeprefix(GOA_PREFIX)
            if term in bp:
                memberships[state] = {term: {f"GOA|aspect=P|{term}"}}
    terms = sorted({term for m in memberships.values() for term in m})
    term_index = {term: i for i, term in enumerate(terms)}
    assignments = [
        (i, term_index[t], "\n".join(sorted(w)))
        for i, state in enumerate(ids)
        for t, w in sorted(memberships.get(state, {}).items())
    ]
    rows = np.asarray([r for r, _, _ in assignments], dtype=np.int64)
    cols = np.asarray([c for _, c, _ in assignments], dtype=np.int64)
    witnesses = np.asarray([w for _, _, w in assignments])
    if len(set(zip(rows.tolist(), cols.tolist()))) != len(rows):
        raise ValueError("Duplicate membership")
    labels = graph["process_group"].copy()
    labels[labels < 0] = labels.max() + 1
    groups, state_group = np.unique(
        np.stack((sources, labels), axis=1), axis=0, return_inverse=True
    )
    state_group = state_group.reshape(-1)
    gr, gc, gw = grouped_membership(state_group, rows, cols, len(groups))
    state_degree = np.bincount(rows, minlength=len(ids))
    group_degree = np.bincount(gr, minlength=len(groups))
    fit_states = np.unique(graph["seed_node"][graph["seed_query"] < 1703])
    fit_terms = np.unique(cols[np.isin(rows, fit_states)])
    mapped = np.flatnonzero(state_degree)
    shared_unseen = np.unique(
        rows[(~np.isin(rows, fit_states)) & np.isin(cols, fit_terms)]
    )
    np.savez_compressed(
        context.outputs["membership"],
        state_ids=ids,
        terms=np.asarray(terms),
        state=rows,
        term=cols,
        state_weight=1.0 / state_degree[rows],
        witness=witnesses,
        group_axis=groups,
        state_group=state_group,
        group=gr,
        group_term=gc,
        group_weight=gw,
    )
    summary = dict(
        source_sha256=expected,
        states=len(ids),
        terms=len(terms),
        state_pairs=len(rows),
        mapped_states=int(len(mapped)),
        groups=len(groups),
        mapped_groups=int(np.count_nonzero(group_degree)),
        group_pairs=len(gr),
        max_state_degree=int(state_degree.max()),
        max_group_degree=int(group_degree.max()),
        fit_supported_terms=int(len(fit_terms)),
        unseen_states_with_fit_supported_prototype=int(len(shared_unseen)),
        state_counts_by_source=np.bincount(sources, minlength=6).tolist(),
        mapped_states_by_source=np.bincount(sources[mapped], minlength=6).tolist(),
        groups_by_source=np.bincount(groups[:, 0], minlength=6).tolist(),
        mapped_groups_by_source=np.bincount(
            groups[np.flatnonzero(group_degree), 0], minlength=6
        ).tolist(),
        fit_unseen_mapped_by_source=np.bincount(
            sources[shared_unseen], minlength=6
        ).tolist(),
        semantics="explicit membership only; no new causal edges or outcomes",
    )
    context.outputs["audit"].write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    root = Path.cwd()
    paths = {
        "graph": "inputs/recovered/p7_go_membership/process_graph.npz",
        "goa": "inputs/recovered/p7_go_membership/goa_human.gaf.gz",
        "biopax": "archive/reports/direct_mil_gap/regulatory_priors/process_v1/biopax_records.jsonl.gz",
        "gocam": "archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/pathway_like_go_cams.ttl.tar.gz",
    }
    declaration = stage(
        compile_membership,
        stage_id="compile_p7_go_membership",
        inputs={
            k: input(k, path=v, data_role=DataRole.TRAIN) for k, v in paths.items()
        },
        outputs={
            "membership": output(
                relative_path="membership.npz", data_role=DataRole.TRAIN
            ),
            "audit": output(relative_path="audit.json", data_role=DataRole.TRAIN),
        },
        file_access="declared",
        reuse="never",
    )
    with workflow(root, destination="local"):
        result = execution.run(
            plan(stage=declaration, output="membership", framework="torch"), root=root
        )
        verified = api.verify_run(run=result.path)
        if result.status != "succeeded" or verified.status != "ok":
            raise RuntimeError("GO membership compilation did not verify")
        print(verified)
        print(result.outputs["audit"].read_bytes().decode())
        print(result.path, flush=True)


if __name__ == "__main__":
    main()
