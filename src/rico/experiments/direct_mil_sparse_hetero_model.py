"""Shared heterogeneous encoder and dense/sparse semantic context model.

This is a TxPert/AdaPert-inspired adaptation with frozen retrieval downstream.
Relations are binary; missing relations cannot become self-only experts. Sparse
selection uses hard forward masks and a softmax straight-through derivative.
No benchmark-response labels, Family64 values, or DEG labels enter this module.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

RELATIONS = ("ppi", "grn", "grn_reverse", "go", "depmap")


@dataclass(frozen=True)
class PreparedEdges:
    """Explicit validated topology, owning filtered indices and active masks.

    No pointer-keyed cache is used. Loaders construct this once after loading
    pinned topology. Callers must treat the contained tensors as immutable.
    """
    n: int
    device: torch.device
    relations: Mapping[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


def incoming_softmax(scores, destinations, n):
    """Independent stable incoming-edge normalization for each head."""
    index = destinations[:, None].expand_as(scores)
    maxima = scores.new_full((n, scores.shape[1]), -torch.inf)
    maxima.scatter_reduce_(0, index, scores, reduce="amax", include_self=True)
    # Maxima are a numerical shift, not an additional gradient route.
    values = torch.exp(scores - maxima.detach()[destinations])
    totals = scores.new_zeros((n, scores.shape[1])).index_add(0, destinations, values)
    return values / totals[destinations].clamp_min(torch.finfo(values.dtype).tiny)


def canonical_edges(edges, n, device):
    if set(edges) != set(RELATIONS):
        raise ValueError("Exactly five named binary relations are required")
    result = {}
    for relation in RELATIONS:
        src, dst, weight = edges[relation]
        if src.dtype != torch.long or dst.dtype != torch.long or src.ndim != 1 or src.shape != dst.shape:
            raise ValueError("Expected one-dimensional long src/dst tensors: " + relation)
        if src.device != device or dst.device != device or weight.device != device or weight.shape != src.shape:
            raise ValueError("Edge device/weight shape mismatch: " + relation)
        if not torch.isfinite(weight).all() or not torch.eq(weight, 1).all():
            raise ValueError("Only finite binary unit edge weights are supported: " + relation)
        if src.numel() and (src.min() < 0 or dst.min() < 0 or src.max() >= n or dst.max() >= n):
            raise ValueError("Edge endpoint outside the graph: " + relation)
        keep = src != dst
        src, dst = src[keep], dst[keep]
        # Asset ingestion must collapse duplicates; detect them rather than
        # silently changing multiplicities in the attention normalization.
        if torch.unique(src * n + dst).numel() != src.numel():
            raise ValueError("Duplicate directed edges: " + relation)
        active = torch.zeros(n, dtype=torch.bool, device=device)
        active[dst] = True
        result[relation] = (src, dst, active)
    return result


def prepare_edges(edges, n, device):
    """Validate once; keep all relation arrays on their existing device."""
    if not isinstance(n, int) or n < 1:
        raise ValueError("Graph node count must be a positive integer")
    if set(edges) != set(RELATIONS):
        raise ValueError("Exactly five named binary relations are required")
    requested = torch.device(device)
    actual = edges[RELATIONS[0]][0].device
    if requested.type != actual.type or (requested.index is not None and requested.index != actual.index):
        raise ValueError("Requested graph device differs from edge tensor device")
    # Boolean indexing in canonical_edges materializes independent src/dst
    # tensors, so later mutation of the raw input dictionary cannot stale them.
    clean = canonical_edges(edges, n, actual)
    return PreparedEdges(n=n, device=actual, relations=MappingProxyType(clean))


class RelationGATv2(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        if hidden % heads:
            raise ValueError("Hidden width must be divisible by heads")
        self.heads, self.width = heads, hidden // heads
        self.source = nn.Linear(hidden, hidden, bias=False)
        self.target = nn.Linear(hidden, hidden, bias=False)
        self.attention = nn.Parameter(torch.empty(heads, self.width))
        nn.init.xavier_uniform_(self.attention)

    def forward(self, node, src, dst):
        if not src.numel():
            return torch.zeros_like(node)
        source = self.source(node).reshape(len(node), self.heads, self.width)
        target = self.target(node).reshape(len(node), self.heads, self.width)
        scores = (F.leaky_relu(source[src] + target[dst], .2) * self.attention).sum(-1)
        alpha = incoming_softmax(scores, dst, len(node))
        message = source.new_zeros(source.shape).index_add(0, dst, alpha[..., None] * source[src])
        return message.reshape_as(node)


class HeterogeneousLayer(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.messages = nn.ModuleDict({r: RelationGATv2(hidden, heads) for r in RELATIONS})
        self.gate_query = nn.Linear(hidden, hidden, bias=False)
        self.gate_message = nn.Linear(hidden, hidden, bias=False)
        self.gate_score = nn.Linear(hidden, 1, bias=False)
        self.message_update = nn.Linear(hidden, hidden, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden)

    def relation_weights(self, node, messages, active):
        mixed = self.gate_query(node)[:, None, :] + self.gate_message(messages)
        scores = self.gate_score(F.leaky_relu(mixed, .2)).squeeze(-1)
        scores = scores.masked_fill(~active, -torch.inf)
        # Avoid an all-minus-infinity softmax for isolated nodes; multiplication
        # by the active mask then gives exactly zero relation contribution.
        scores = torch.where(active.any(1, keepdim=True), scores, torch.zeros_like(scores))
        return F.softmax(scores, 1) * active.to(scores.dtype)

    def forward(self, node, edges):
        messages, active = [], []
        for relation in RELATIONS:
            src, dst, present = edges[relation]
            op = self.messages[relation]
            if self.training and torch.is_grad_enabled() and src.numel():
                message = checkpoint(op, node, src, dst, use_reentrant=False, preserve_rng_state=True)
            else:
                message = op(node, src, dst)
            messages.append(message)
            active.append(present)
        messages, active = torch.stack(messages, 1), torch.stack(active, 1)
        weights = self.relation_weights(node, messages, active)
        pooled = (weights[..., None] * messages).sum(1)
        update = self.dropout(F.leaky_relu(self.message_update(pooled), .2))
        return self.norm(node + update), weights, active


def hard_selection(probabilities):
    """Strict >1/N threshold; deterministic argmax fallback; exact hard values."""
    n = probabilities.shape[1]
    if n < 1:
        raise ValueError("Sparse context requires at least one candidate node")
    hard = probabilities > (1. / n)
    fallback = ~hard.any(1)
    winner = F.one_hot(probabilities.argmax(1), num_classes=n).to(torch.bool)
    hard = hard | (fallback[:, None] & winner)
    counts = hard.sum(1)
    # Match the mass K of the hard sum in its smooth backward proxy K*p.
    # Cardinality is piecewise constant and detached; selected-value gradients
    # remain unchanged. This ST choice is an explicit AdaPert adaptation.
    # Parentheses preserve exact binary forward values, avoiding (1+p)-p
    # roundoff; post-pooling LayerNorm otherwise attenuates this route as K grows.
    mass = counts[:, None].to(probabilities.dtype).detach()
    weights = mass * (probabilities - probabilities.detach()) + hard.to(probabilities.dtype)
    return weights, counts, fallback


class SemanticContext(nn.Module):
    def __init__(self, hidden, chunk_size=64):
        super().__init__()
        self.node_projection = nn.Linear(hidden, 32)
        self.node_norm = nn.LayerNorm(32)
        # Zero GenePT vectors mean unavailable descriptions; the indicator is
        # inferred before projection, never from any benchmark-response label.
        self.query_projection = nn.Linear(1537, 32)
        self.query_norm = nn.LayerNorm(32)
        self.score = nn.Linear(32, 1, bias=False)
        self.pool_norm = nn.LayerNorm(hidden)
        self.chunk_size = int(chunk_size)
        self.temperature = 1.

    def _chunk(self, node, structural, semantic, noise, sparse):
        logits = self.score(torch.tanh(structural[None, :, :] + semantic[:, None, :])).squeeze(-1)
        probabilities = F.softmax((logits + noise) / self.temperature, dim=1)
        if sparse:
            weights, counts, fallback = hard_selection(probabilities)
        else:
            weights = probabilities
            counts = torch.full((len(semantic),), len(node), dtype=torch.long, device=node.device)
            fallback = torch.zeros(len(semantic), dtype=torch.bool, device=node.device)
        return weights @ node, probabilities, counts, fallback

    def forward(self, node, genept, query_indices, sparse, sampler_generator=None):
        structural = self.node_norm(self.node_projection(node))
        text = genept[query_indices]
        present = text.abs().sum(1, keepdim=True) > 0
        semantic = self.query_norm(self.query_projection(torch.cat((text, present.to(text.dtype)), 1)))
        shape = (len(query_indices), len(node))
        if self.training and sparse:
            # Draw once outside all checkpoint closures. Backward recomputation
            # receives the exact same noise and does not advance this generator.
            uniform = torch.rand(shape, dtype=node.dtype, device=node.device, generator=sampler_generator)
            epsilon = torch.finfo(uniform.dtype).eps
            noise = -torch.log(-torch.log(uniform.clamp(min=epsilon, max=1. - epsilon)))
        else:
            noise = node.new_zeros(shape)
        chunks = []
        for start in range(0, len(query_indices), self.chunk_size):
            args = (node, structural, semantic[start:start + self.chunk_size], noise[start:start + self.chunk_size], sparse)
            if self.training and torch.is_grad_enabled():
                chunks.append(checkpoint(self._chunk, *args, use_reentrant=False, preserve_rng_state=True))
            else:
                chunks.append(self._chunk(*args))
        pooled, probability, counts, fallback = (torch.cat([part[i] for part in chunks], 0) for i in range(4))
        return self.pool_norm(pooled), probability, counts, fallback


class Model(nn.Module):
    def __init__(self, block_dims: dict[str, int], hidden=128, layers=4, heads=2, dropout=.2):
        super().__init__()
        if not block_dims or hidden < 2 or layers < 1:
            raise ValueError("Nonempty feature blocks and positive encoder dimensions required")
        self.modalities = tuple(sorted(block_dims))
        self.blocks = nn.ModuleDict({name: nn.Sequential(nn.Linear(block_dims[name], 32), nn.GELU(), nn.LayerNorm(32))
                                     for name in self.modalities})
        self.fusion = nn.Sequential(nn.Linear(33 * len(block_dims), hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.layers = nn.ModuleList([HeterogeneousLayer(hidden, heads, dropout) for _ in range(layers)])
        self.context_selector = SemanticContext(hidden)
        self.context_projection = nn.Linear(hidden, hidden, bias=False)
        self.identity_norm = nn.LayerNorm(hidden)
        self.student = nn.Sequential(nn.Linear(hidden + 64, 256), nn.SiLU(), nn.LayerNorm(256), nn.Linear(256, hidden))
        self.delta_projection = nn.Linear(5000, hidden, bias=False)

    def project_delta(self, signed_delta):
        """Project signed, masked gene effects; normalization belongs to loss."""
        return self.delta_projection(signed_delta)

    def encode(self, blocks, masks, edges):
        if set(blocks) != set(self.modalities) or set(masks) != set(self.modalities):
            raise ValueError("Feature/mask block names differ from model initialization")
        first = blocks[self.modalities[0]]
        n, device = len(first), first.device
        inputs = []
        for name in self.modalities:
            values, mask = blocks[name], masks[name]
            if values.ndim != 2 or len(values) != n or values.device != device:
                raise ValueError("Feature node/device mismatch: " + name)
            if mask.shape != (n,) or mask.dtype != torch.bool or mask.device != device:
                raise ValueError("Expected one Boolean presence flag per node: " + name)
            # where(), rather than NaN*0, makes missing values inert.
            masked = torch.where(mask[:, None], values, torch.zeros_like(values))
            hidden = self.blocks[name](masked) * mask[:, None].to(values.dtype)
            inputs.extend((hidden, mask[:, None].to(values.dtype)))
        node = self.fusion(torch.cat(inputs, 1))
        prepared = edges if isinstance(edges, PreparedEdges) else prepare_edges(edges, n, device)
        # Host metadata comparisons only: no repeated GPU bounds, sorting,
        # duplicate detection, or active-mask construction in the hot path.
        if prepared.n != n or prepared.device != device:
            raise ValueError("Prepared topology node count/device differs from features")
        cleaned = prepared.relations
        relation_weights, active = [], None
        for layer in self.layers:
            node, weights, active = layer(node, cleaned)
            relation_weights.append(weights)
        return node, torch.stack(relation_weights), active

    def forward(self, blocks, masks, edges, genept, controls, query_indices, sparse: bool, sampler_generator=None):
        n = len(blocks[self.modalities[0]])
        device = blocks[self.modalities[0]].device
        if genept.shape != (n, 1536) or controls.shape != (n, 64):
            raise ValueError("Expected GenePT[N,1536] and predicted Control64[N,64]")
        if genept.device != device or controls.device != device or query_indices.device != device:
            raise ValueError("Query/context tensors must share feature device")
        if query_indices.dtype != torch.long or query_indices.ndim != 1 or query_indices.numel() == 0:
            raise ValueError("At least one long query index is required")
        if query_indices.min() < 0 or query_indices.max() >= n:
            raise ValueError("Query index outside graph")
        node, relation_weights, active = self.encode(blocks, masks, edges)
        context, probabilities, counts, fallback = self.context_selector(node, genept, query_indices, sparse, sampler_generator)
        z = self.identity_norm(node[query_indices] + self.context_projection(context))
        query = F.normalize(self.student(torch.cat((z, controls[query_indices]), 1)), dim=1)
        return {"z": z, "query": query, "context": context, "counts": counts, "fallback": fallback,
                "probabilities": probabilities, "node_embeddings": node,
                "relation_weights": relation_weights, "active_relations": active}


def self_test():
    """CPU tests for semantic failures, not only tensor dimensions."""
    torch.manual_seed(919)
    n, hidden = 6, 8
    blocks = {"prior": torch.randn(n, 4)}
    masks = {"prior": torch.ones(n, dtype=torch.bool)}
    empty = torch.empty(0, dtype=torch.long)
    edges = {r: (empty.clone(), empty.clone(), torch.empty(0)) for r in RELATIONS}
    edges["ppi"] = (torch.tensor([0, 1, 2]), torch.tensor([1, 2, 0]), torch.ones(3))
    edges["grn"] = (torch.tensor([3, 3]), torch.tensor([0, 3]), torch.ones(2))  # self edge is removed
    text, control = torch.randn(n, 1536), torch.softmax(torch.randn(n, 64), 1)
    indices = torch.arange(n)
    model = Model({"prior": 4}, hidden=hidden, layers=2, heads=2, dropout=.2)
    model.eval()
    first = model(blocks, masks, edges, text, control, indices, sparse=True)
    second = model(blocks, masks, edges, text, control, indices, sparse=True)
    assert torch.equal(first["query"], second["query"]), "Evaluation is stochastic"
    assert torch.isfinite(first["query"]).all()
    prepared = prepare_edges(edges, n, blocks["prior"].device)
    via_prepared = model(blocks, masks, prepared, text, control, indices, sparse=True)
    assert torch.equal(first["query"], via_prepared["query"]), "Prepared topology changes predictions"
    raw_copy = {r: tuple(t.clone() for t in value) for r, value in edges.items()}
    isolated_copy = prepare_edges(raw_copy, n, blocks["prior"].device)
    raw_copy["ppi"][0][0] = 5
    assert isolated_copy.relations["ppi"][0][0] == 0, "Prepared topology aliases mutable input indices"
    try:
        model.encode(blocks, masks, PreparedEdges(n + 1, prepared.device, prepared.relations))
    except ValueError:
        pass
    else:
        raise AssertionError("Prepared node count mismatch was accepted")
    assert first["counts"].min() >= 1 and first["counts"].max() <= n
    torch.testing.assert_close(first["query"].norm(dim=1), torch.ones(n))
    weights, active = first["relation_weights"], first["active_relations"]
    assert torch.count_nonzero(weights[:, ~active]) == 0, "Inactive relation receives mass"
    torch.testing.assert_close(weights.sum(-1), active.any(-1).float()[None, :].expand(len(model.layers), -1))
    assert not active[3:].any(), "Self-loop-only/isolated node was marked active"
    isolated_layer = HeterogeneousLayer(hidden, 2, 0.).eval()
    isolated_input = torch.randn(n, hidden, requires_grad=True)
    all_empty = {r: (empty.clone(), empty.clone(), torch.empty(0)) for r in RELATIONS}
    isolated, isolated_weights, _ = isolated_layer(isolated_input, canonical_edges(all_empty, n, isolated_input.device))
    torch.testing.assert_close(isolated, isolated_layer.norm(isolated_input))
    assert torch.count_nonzero(isolated_weights) == 0
    (isolated * torch.arange(hidden)).sum().backward()
    assert isolated_input.grad.norm() > 0, "Isolated node lost its self path"
    # Missing values cannot affect representations, including NaNs.
    missing_masks = {"prior": masks["prior"].clone()}
    missing_masks["prior"][4] = False
    changed = {"prior": blocks["prior"].clone()}
    changed["prior"][4] = float("nan")
    a = model.encode(blocks, missing_masks, edges)[0]
    b = model.encode(changed, missing_masks, edges)[0]
    assert torch.equal(a, b), "Missing raw values leak through mask"
    # A node outside the supervised target still receives gradient through an
    # incoming edge. This forbids FIT-target-only feature-support assumptions.
    values = blocks["prior"].detach().clone().requires_grad_()
    encoded, _, _ = model.encode({"prior": values}, masks, edges)
    (encoded[0] * torch.arange(hidden)).sum().backward()
    indirect_gradient = float(values.grad[3].norm())
    assert indirect_gradient > 1e-7, "Incoming context node receives no gradient"
    # Direct query-message interaction: chosen vectors cross activation regions.
    gate = HeterogeneousLayer(2, 1, 0.)
    with torch.no_grad():
        gate.gate_query.weight.copy_(torch.eye(2))
        gate.gate_message.weight.copy_(torch.eye(2))
        gate.gate_score.weight.fill_(1.)
    q = torch.tensor([[-1.5, 1.5]], requires_grad=True)
    messages = torch.tensor([[[-1., 2.], [2., -1.]]])
    both = torch.ones(1, 2, dtype=torch.bool)
    p1, p2 = gate.relation_weights(q, messages, both), gate.relation_weights(-q, messages, both)
    gate_change = float((p1 - p2).abs().max().detach())
    p1[0, 0].backward()
    assert gate_change > .1 and q.grad.abs().max() > 1e-5, "Relation query cancels"
    # Exact hard-forward masks, strict-threshold uniform fallback, nonzero ST.
    logits = torch.tensor([[1., 0., -1.], [0., 0., 0.]], requires_grad=True)
    probabilities = F.softmax(logits, 1)
    selected, counts, fallback = hard_selection(probabilities)
    assert torch.equal(selected.detach(), torch.tensor([[1., 0., 0.], [1., 0., 0.]]))
    assert counts.tolist() == [1, 1] and fallback.tolist() == [False, True]
    (selected * torch.tensor([[2., -1., 3.], [2., -1., 3.]])).sum().backward()
    assert logits.grad.abs().sum() > 0, "Hard threshold disconnected selector"
    # For a K=2 selection, mass-matched ST gives exactly twice the plain-ST
    # selector derivative while preserving exactly the same hard forward sum.
    ratio_logits = torch.tensor([[1., 1., 0., -1.]], dtype=torch.float64, requires_grad=True)
    ratio_probability = F.softmax(ratio_logits, 1)
    scaled_weights, ratio_counts, _ = hard_selection(ratio_probability)
    plain_weights = (ratio_probability - ratio_probability.detach()) + scaled_weights.detach()
    reward = torch.tensor([[2., -1., 3., .5]], dtype=torch.float64)
    scaled_gradient = torch.autograd.grad((scaled_weights * reward).sum(), ratio_logits, retain_graph=True)[0]
    plain_gradient = torch.autograd.grad((plain_weights * reward).sum(), ratio_logits)[0]
    assert ratio_counts.item() == 2 and torch.equal(scaled_weights.detach(), plain_weights.detach())
    torch.testing.assert_close(scaled_gradient, 2 * plain_gradient, rtol=1e-12, atol=1e-12)
    # Text changes relative preferences with structural vectors held fixed.
    selector = model.context_selector
    node = first["node_embeddings"].detach()
    _, p1, _, _ = selector(node, text, indices, sparse=False)
    _, p2, _, _ = selector(node, -text, indices, sparse=False)
    semantic_change = float((p1 - p2).abs().max().detach())
    assert semantic_change > 1e-6, "Semantic query does not alter node selection"
    # Checkpoint recomputation cannot resample Gumbels or advance sampler RNG.
    model.train()
    generator = torch.Generator().manual_seed(7)
    result = model(blocks, masks, edges, text, control, indices, sparse=True, sampler_generator=generator)
    sampler_state = generator.get_state().clone()
    model.zero_grad(set_to_none=True)
    (result["query"] * torch.randn_like(result["query"])).sum().backward()
    assert torch.equal(sampler_state, generator.get_state()), "Backward resampled selection noise"
    selector_gradient = float(selector.score.weight.grad.norm())
    assert selector_gradient > 1e-7, "Sparse task loss cannot train selection"
    assert model.layers[0].messages["grn"].source.weight.grad.norm() > 0
    # Eval output survives a strict state-dict roundtrip with no hidden cached
    # graph/selector state required to reproduce predictions.
    reloaded = Model({"prior": 4}, hidden=hidden, layers=2, heads=2, dropout=.2).eval()
    reloaded.load_state_dict(model.state_dict(), strict=True)
    model.eval()
    before = model(blocks, masks, edges, text, control, indices, sparse=True)
    after = reloaded(blocks, masks, edges, text, control, indices, sparse=True)
    assert torch.equal(before["query"], after["query"]), "State-dict reload changes prediction"
    # Bias-free response projection keeps the exactly-zero signed effect zero.
    assert torch.count_nonzero(model.project_delta(torch.zeros(2, 5000))) == 0
    report = {"passed": True, "indirect_node_gradient": indirect_gradient, "relation_query_change": gate_change,
              "semantic_query_change": semantic_change, "sparse_selector_gradient": selector_gradient,
              "hard_forward_exact": True, "fallback_at_uniform": True, "inactive_relations_zero": True,
              "cardinality_scaled_ST_gradient_ratio": 2., "prepared_topology_exact": True,
              "prepared_topology_owns_indices": True,
              "isolated_residual_gradient": True, "state_dict_reload_exact": True,
              "deterministic_evaluation": True, "checkpoint_sampler_rng_preserved": True}
    print("SPARSE_HETERO_SELF_TEST", json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("Use --self-test; training is owned by the experiment harness")
    self_test()
