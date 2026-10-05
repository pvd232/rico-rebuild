from types import SimpleNamespace

import torch

from rico.domain.mil.context import configure_context
from rico.domain.mil.graph_encoder import (
    RegulatoryGraphEncoder,
    apply_relation_attention,
)
from rico.domain.mil.graph_neighborhoods import pack_relation_edges
from rico.domain.typed_regulatory_response_graph import TypedRegulatoryLayer
from tests.test_mil_graph_encoder import fixture, make_base


def test_neutral_context_preserves_established_gene_state_and_opens_gradients():
    reference, _ = fixture()
    pack = reference.prepare(torch.tensor([0, 2, 25]))
    layer = TypedRegulatoryLayer(22, 0, 0.05)
    source = torch.randn(len(pack["nodes"]), 64, requires_grad=True)
    target = source[pack["first"]]
    gates = torch.rand(12) * 2
    eta = torch.tensor(1.0)
    gene = pack["nodes"][pack["first"]] < reference.gene_count
    edge = pack_relation_edges(pack["edges"][0], len(source), len(target))
    configure_context(SimpleNamespace(layers=[layer]), "affine")
    disabled = apply_relation_attention(
        layer, source, target, edge, gates, eta, gene, [True] * 8 + [False] * 4
    )
    configure_context(SimpleNamespace(layers=[layer]), "affine")
    actual = apply_relation_attention(layer, source, target, edge, gates, eta, gene)
    torch.testing.assert_close(actual[gene], disabled[gene], atol=2e-6, rtol=2e-5)
    actual.square().sum().backward()
    assert layer.context_weight.grad is not None and source.grad is not None
    assert layer.context_weight.grad.norm() > 0 and source.grad.norm() > 0


def test_affine_context_reference_resident_gradients_and_nonzero_evidence_effect():
    reference, _ = fixture()
    pack = reference.prepare(torch.tensor([0, 2, 25]))
    layer = TypedRegulatoryLayer(22, 0, 0.05)
    configure_context(SimpleNamespace(layers=[layer]), "affine")
    with torch.no_grad():
        layer.context_weight.normal_(0, 3.0)
    source = torch.randn(len(pack["nodes"]), 64, requires_grad=True)
    target = source[pack["first"]]
    gates = torch.rand(12, requires_grad=True) * 2
    eta = torch.tensor(1.0)
    gene = pack["nodes"][pack["first"]] < reference.gene_count
    edge = pack_relation_edges(pack["edges"][0], len(source), len(target))
    actual = apply_relation_attention(layer, source, target, edge, gates, eta, gene)
    expected, _ = layer(source, target, pack["edges"][0], [True] * 12, gates, eta, gene)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    base = apply_relation_attention(
        layer, source, target, edge, gates, eta, gene, [True] * 8 + [False] * 4
    )
    delta = (actual - base)[gene]
    assert delta.abs().max() > 0
    params = [source, gates, *[p for p in layer.parameters() if p.requires_grad]]
    g1 = torch.autograd.grad(
        actual.square().mean(), params, retain_graph=True, allow_unused=True
    )
    g2 = torch.autograd.grad(expected.square().mean(), params, allow_unused=True)
    for p, x, y in zip(params, g1, g2):
        x = torch.zeros_like(p) if x is None else x
        y = torch.zeros_like(p) if y is None else y
        torch.testing.assert_close(x, y, atol=4e-6, rtol=5e-4)


def test_neutral_two_layer_model_matches_regulatory_disabled_query():
    _, ep = fixture()
    model = RegulatoryGraphEncoder(make_base(), ep, 22, "regulatory", 4)
    roots = torch.tensor([0, 2, 25, 1])
    identity = torch.randn(4, 128)
    configure_context(model, "affine")
    model.active[8:] = [False] * 4
    expected = model(identity, ep.descriptor(roots))
    model.active[8:] = [True] * 4
    configure_context(model, "affine")
    actual = model(identity, ep.descriptor(roots))
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
