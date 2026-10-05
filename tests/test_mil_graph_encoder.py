"""Execution parity and leakage tests against the reviewed independent path."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from rico.domain.mil.context import configure_context
from rico.domain.mil.graph_encoder import (
    RegulatoryGraphEncoder,
    apply_relation_attention,
)
from rico.domain.mil.graph_neighborhoods import (
    RegulatoryNeighborhoods,
    pack_relation_edges,
)
from rico.domain.regulatory_response_graph import RegulatoryEpisodes
from rico.domain.typed_regulatory_response_graph import (
    TypedRegulatoryLayer,
    TypedRegulatoryResponseCore,
)


def fixture():
    torch.manual_seed(18)
    n, genes, regions = 24, 27, 5
    adjacency = []
    for i in range(genes):
        adjacency.append(
            [
                (
                    np.array([(i + r + 1) % genes]),
                    np.array([1.0], np.float32),
                    np.array([-1]),
                )
                if (i + r) % 4
                else (
                    np.array([], np.int64),
                    np.array([], np.float32),
                    np.array([], np.int64),
                )
                for r in range(8)
            ]
        )
    row = torch.cat((torch.arange(n), torch.full((genes - n,), -1)))
    similarity = torch.randn(genes, n)
    original = SimpleNamespace(
        base=None,
        assets={},
        n=n,
        row=row,
        values=torch.randn(n, 64),
        similarity=similarity,
        roots={"fit": torch.arange(n), "hold": torch.arange(n, genes)},
        text=torch.randn(genes, 64),
        ordinary_top=similarity.topk(17, dim=-1),
        adjacency=adjacency,
    )
    assets = dict(
        profiles=torch.randn(regions, 317, 16),
        element_profiles=torch.randn(regions, 317, 16),
        measured=torch.randn(regions, 4),
        availability=torch.tensor([1, 0, 1, 1, 0], dtype=torch.bool),
        occupancy_gene=np.array([0, 1, 2, 25, 4, 3]),
        occupancy_region=np.array([0, 1, 2, 3, 4, 0]),
        edge_genes=np.array([1, 2, 3, 26, 0, 4]),
        edge_regions=np.array([0, 1, 2, 3, 4, 0]),
        occupancy_profiles=torch.randn(6, 51),
        context_occupancy_profiles=torch.randn(6, 48),
        edge_features=torch.randn(6, 6),
        region_log_length=torch.randn(regions),
    )
    reference = RegulatoryEpisodes(original, assets)
    resident = RegulatoryNeighborhoods(reference, 4)
    return reference, resident


def test_resident_compiler_and_donor_exclusion():
    reference, resident = fixture()
    roots = torch.tensor([25, 2, 0, 2])
    hidden = torch.zeros(reference.n, dtype=torch.bool)
    hidden[[0, 2, 3, 5]] = True
    for mask in (None, hidden):
        a = reference.prepare(roots, mask)
        b = resident.reference_fields(resident.prepare(roots, mask))
        for key in (
            "seed",
            "text",
            "nodes",
            "owner",
            "first",
            "root_first",
            "unique_regions",
            "inverse_regions",
        ):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        for left, right in zip(a["edges"], b["edges"]):
            for e1, e2 in zip(left, right):
                for v1, v2 in zip(e1, e2):
                    torch.testing.assert_close(v1, v2, rtol=0, atol=0)
    roots = torch.tensor([0])
    for mask in (None, hidden):
        changed = resident.values.clone()
        changed[0] += 10000
        if mask is not None:
            changed[mask] -= 20000
        a = resident.prepare(roots, mask)
        b = resident.prepare(roots, mask, changed)
        torch.testing.assert_close(a["seed"], b["seed"], rtol=0, atol=0)


def test_vectorized_relation_outputs_and_gradients():
    reference, _ = fixture()
    pack = reference.prepare(torch.tensor([0, 2, 25]))
    layer = TypedRegulatoryLayer(22, 0, 0.05)
    configure_context(SimpleNamespace(layers=[layer]), "affine")
    source = torch.randn(len(pack["nodes"]), 64, requires_grad=True)
    target = source[pack["first"]]
    gates = torch.rand(12, requires_grad=True) * 2
    eta = torch.tensor(1.0)
    gene_target = pack["nodes"][pack["first"]] < reference.gene_count
    expected, _ = layer(
        source, target, pack["edges"][0], [True] * 12, gates, eta, gene_target
    )
    actual = apply_relation_attention(
        layer,
        source,
        target,
        pack_relation_edges(pack["edges"][0], len(source), len(target)),
        gates,
        eta,
        gene_target,
    )
    torch.testing.assert_close(expected, actual, rtol=1e-5, atol=2e-6)
    parameters = [source, gates, *(p for p in layer.parameters() if p.requires_grad)]
    upstream = torch.randn_like(expected)
    eg = torch.autograd.grad((expected * upstream).sum(), parameters, retain_graph=True)
    ag = torch.autograd.grad((actual * upstream).sum(), parameters)
    for e, a in zip(eg, ag):
        torch.testing.assert_close(e, a, rtol=3e-4, atol=4e-6)


def make_base():
    student = nn.Module()
    student.body = nn.Sequential(
        nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU()
    )
    student.proto = nn.Linear(256, 128)
    student.weight = nn.Linear(256, 1)
    return SimpleNamespace(
        student=student,
        graph_input=nn.Linear(64, 256, bias=False),
        text_projection=nn.Linear(64, 64, bias=False),
    )


@pytest.mark.parametrize("arm", ["regulatory", "regulatory_flat"])
@pytest.mark.parametrize("cis_gate", ["learned", "unit"])
def test_shared_evidence_full_model_gradients(arm, cis_gate):
    reference, resident = fixture()
    a = TypedRegulatoryResponseCore(
        make_base(), reference, 22, arm, 4, cis_gate=cis_gate
    )
    b = RegulatoryGraphEncoder(make_base(), resident, 22, arm, 4, cis_gate=cis_gate)
    configure_context(a, "affine")
    configure_context(b, "affine")
    # Nonzero heads expose gate/encoder gradients that neutral initialization hides.
    with torch.no_grad():
        a.occupancy_encoder.head[-1].weight.normal_(0, 0.02)
        a.cis_encoder.head[-1].weight.normal_(0, 0.02)
    b.load_state_dict(a.state_dict(), strict=True)
    if cis_gate == "unit":
        _, gates = b.all_evidence()
        assert torch.equal(gates[6:], torch.ones_like(gates[6:]))
        assert not any(p.requires_grad for p in b.cis_encoder.parameters())
        assert all(p.requires_grad for p in b.occupancy_encoder.parameters())
    for mask in (None, torch.arange(reference.n) < 3):
        roots = torch.tensor([0, 2, 25, 1, 4])
        identity = torch.randn(5, 128)
        graph = reference.descriptor(roots, mask)
        qa, qb = a(identity, graph), b(identity, graph)
        torch.testing.assert_close(qa, qb, rtol=2e-5, atol=2e-6)
        upstream = torch.randn_like(qa)
        ga = torch.autograd.grad(
            (qa * upstream).sum(),
            [p for p in a.parameters() if p.requires_grad],
            allow_unused=True,
        )
        gb = torch.autograd.grad(
            (qb * upstream).sum(),
            [p for p in b.parameters() if p.requires_grad],
            allow_unused=True,
        )
        for x, y in zip(ga, gb):
            if x is None or y is None:
                assert x is None and y is None
                continue
            torch.testing.assert_close(x, y, rtol=5e-4, atol=3e-6)


@pytest.mark.parametrize("disabled", [(8,), (8, 9, 10, 11)])
def test_resident_relation_ablation_matches_reference(disabled):
    reference, resident = fixture()
    a = TypedRegulatoryResponseCore(make_base(), reference, 22, "regulatory", 4)
    b = RegulatoryGraphEncoder(make_base(), resident, 22, "regulatory", 4)
    configure_context(a, "affine")
    configure_context(b, "affine")
    b.load_state_dict(a.state_dict(), strict=True)
    for r in disabled:
        a.active[r] = b.active[r] = False
    roots = torch.tensor([0, 2, 25, 1, 4])
    identity = torch.randn(5, 128)
    torch.testing.assert_close(
        a(identity, reference.descriptor(roots)),
        b(identity, resident.descriptor(roots)),
        rtol=2e-5,
        atol=2e-6,
    )


def test_process_attachment_requires_AG_core():
    from rico.domain.archive.regulatory_process_activity import RegulatoryProcessCore

    with pytest.raises(TypeError, match="regulatory core"):
        RegulatoryProcessCore.attach(nn.Identity(), None, torch.arange(3))
