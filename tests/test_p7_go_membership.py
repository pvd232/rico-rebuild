"""Explicit biological-process membership and group normalization tests."""

import numpy as np
from rdflib import RDF, Graph, URIRef

from rico.experiments.p7_go_membership import (
    OBO,
    PART_OF,
    explicit_bp,
    grouped_membership,
    nearest_bp,
)


def test_nearest_explicit_ancestor_and_direct_precedence():
    direct = {
        "near": {"GO:1": {"xref1"}},
        "far": {"GO:2": {"xref2"}},
        "a": {"GO:3": {"xref3"}},
    }
    parents = {"a": {"near"}, "b": {"near"}, "near": {"far"}, "far": {"near"}}
    assert nearest_bp("a", direct, parents) == {"GO:3": {"a|0|a|xref3"}}
    assert nearest_bp("b", direct, parents) == {"GO:1": {"b|1|near|xref1"}}
    assert nearest_bp("near", {}, parents) == {}


def test_grouped_membership_preserves_unit_group_mass():
    group, term, weight = grouped_membership(
        np.array([0, 0, 1, 2]), np.array([0, 0, 1, 2]), np.array([0, 1, 1, 0]), 3
    )
    np.testing.assert_array_equal(group, [0, 0, 1])
    np.testing.assert_array_equal(term, [0, 1, 0])
    np.testing.assert_allclose(weight, [0.25, 0.75, 1.0])


def test_gocam_uses_only_direct_typed_part_of():
    graph = Graph()
    a, b, c = map(URIRef, ("urn:a", "urn:b", "urn:c"))
    term = URIRef(OBO + "GO_0000001")
    graph.add((a, PART_OF, b))
    graph.add((b, RDF.type, term))
    graph.add((a, URIRef("urn:other"), c))
    graph.add((c, RDF.type, term))
    assert explicit_bp(graph, a, "model.ttl", {"GO:0000001"}) == [
        ("GO:0000001", f"model.ttl|{a}|{b}|{term}")
    ]
    assert explicit_bp(graph, a, "model.ttl", set()) == []
