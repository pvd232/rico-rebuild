from collections import Counter
from dataclasses import replace

import numpy as np

from rico.experiments.p7_gocam_graph import (
    hgnc_mapping,
    merge,
    parse_model,
)

RAW = b"""
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix obo: <http://purl.obolibrary.org/obo/> .
@prefix biolink: <https://w3id.org/biolink/vocab/> .
@prefix ex: <http://model.geneontology.org/test/> .
ex:model a owl:Ontology; biolink:in_taxon obo:NCBITaxon_9606 .
ex:a a obo:GO_0000001; obo:RO_0002333 ex:proteinA;
  obo:RO_0002629 ex:b;
  obo:RO_0002413 ex:b;
  obo:RO_0002629 ex:other .
ex:b a obo:GO_0000002; obo:RO_0002333 ex:proteinB .
ex:proteinA a <http://identifiers.org/uniprot/A1> .
ex:proteinB a <http://identifiers.org/uniprot/B1> .
ex:other a obo:GO_0000003 .
ex:axiom a owl:Axiom ; owl:annotatedSource ex:a ;
  owl:annotatedProperty obo:RO_0002629 ; owl:annotatedTarget ex:b ;
  <http://geneontology.org/lego/evidence> ex:evidence .
ex:evidence a obo:ECO_0000001 .
"""

BASE = {
    "state_ids": np.array(["old_a", "old_b"]),
    "process_ids": np.array(["old_a", "old_b"]),
    "hgnc_ids": np.array(["HGNC:1", "HGNC:2"]),
    "process_group": np.array([3, -1]),
    "seed_node": np.array([0]),
    "seed_query": np.array([1]),
    "seed_role": np.array([4]),
    "seed_value": np.array([1.0], dtype=np.float32),
}


def test_exact_human_typed_activity_edges():
    counts = Counter()
    nodes, edges = parse_model(RAW, "test.ttl", {"A1": "HGNC:1"}, counts)
    assert len(nodes) == 2
    assert {e.relation: e.sign for e in edges} == {"RO_0002629": 1, "RO_0002413": 0}
    assert counts["nonexplicit_endpoint_RO_0002629"] == 1
    signed = next(e for e in edges if e.sign)
    assert "ECO_0000001" in signed.witness
    assert "test.ttl" in signed.witness
    assert "model.geneontology.org/test/" in signed.source
    assert "model.geneontology.org/test/" in signed.target
    assert nodes[0].state != nodes[1].state
    assert parse_model(RAW.replace(b"9606", b"10090"), "mouse.ttl", {}, Counter()) == (
        [],
        [],
    )


def test_hgnc_mapping_does_not_choose_ambiguous_gene():
    rows = [
        {"status": "Approved", "hgnc_id": "H1", "uniprot_ids": ["A1", "A2"]},
        {"status": "Approved", "hgnc_id": "H2", "uniprot_ids": ["A2"]},
        {"status": "Withdrawn", "hgnc_id": "H3", "uniprot_ids": ["A1"]},
    ]
    assert hgnc_mapping({"response": {"docs": rows}}) == {"A1": "H1"}


def test_append_old_state_seeds_groups_and_quarantine_conflict():
    nodes, edges = parse_model(RAW, "test.ttl", {"A1": "HGNC:1"}, Counter())
    nodes.sort(key=lambda x: x.state)
    direct = next(e for e in edges if e.sign)
    graph, report = merge(BASE, nodes, edges)
    assert graph["state_ids"][:2].tolist() == ["old_a", "old_b"]
    assert graph["process_group"].tolist() == [3, -1, 4, 5]
    assert graph["seed_node"].tolist() == [0, 2]
    assert graph["seed_query"].tolist() == [1, 0]
    assert graph["seed_role"].tolist() == [4, 0]
    assert report["new_reachable_activities_by_hop"] == [1, 0]
    graph, report = merge(
        BASE, nodes, [*edges, replace(direct, relation="RO_0002630", sign=-1)]
    )
    assert graph["edge_sign"].tolist() == [0]
    assert report["signed_pairs"] == 0
    conflicts = report["conflicting_pairs"]
    assert isinstance(conflicts, list) and len(conflicts) == 1
