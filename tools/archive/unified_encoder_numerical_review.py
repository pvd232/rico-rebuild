import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import json, hashlib, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from rico.domain.archive.direct_mil import DirectMILStudent
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
def normalized_adjacency(edges, n, device):
    """Binary incoming means: edge[0] sends to edge[1]; no automatic reversal."""
    edges = np.asarray(edges, np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("Each relation must have source->destination edge_index[2,E]")
    if edges.size and (edges.min() < 0 or edges.max() >= n):
        raise ValueError("Out-of-range graph node")
    # A self feature already exists, so explicitly reject input self loops.
    if np.any(edges[0] == edges[1]):
        raise ValueError("Unexpected self loops: self and neighbor pathways are separate")
    if len(np.unique(edges.T, axis=0)) != edges.shape[1]:
        raise ValueError("Duplicate directed edges must be collapsed during ingestion")
    degree = np.bincount(edges[1], minlength=n)
    values = np.asarray(1. / np.maximum(degree[edges[1]], 1), np.float32)
    index = torch.as_tensor(edges[[1, 0]], dtype=torch.long, device=device)
    adjacency = torch.sparse_coo_tensor(index, torch.as_tensor(values, device=device), (n, n)).coalesce()
    return adjacency, degree

def incoming_softmax(scores, destinations, node_count):
    """Stable destination-segment softmax, differentiable in every edge score."""
    maxima = torch.full((node_count,), -torch.inf, device=scores.device, dtype=scores.dtype)
    maxima.scatter_reduce_(0, destinations, scores, reduce="amax", include_self=True)
    unnormalized = torch.exp(scores - maxima[destinations])
    sums = torch.zeros_like(maxima).index_add_(0, destinations, unnormalized)
    return unnormalized / sums[destinations].clamp_min(torch.finfo(scores.dtype).tiny)

class RelationGATv2(nn.Module):
    """One-head GATv2, source->destination, with one self edge per node."""
    def __init__(self, dimension=128):
        super().__init__()
        self.source = nn.Linear(dimension, dimension)
        self.destination = nn.Linear(dimension, dimension)
        self.attention = nn.Parameter(torch.empty(dimension))
        nn.init.normal_(self.attention, std=dimension ** -.5)

    def forward(self, node, edge_index):
        # Ingestion rejects self loops and duplicates; add exactly one per node.
        self_nodes = torch.arange(len(node), device=node.device)
        src = torch.cat((edge_index[0], self_nodes))
        dst = torch.cat((edge_index[1], self_nodes))
        left, right = self.source(node), self.destination(node)
        scores = F.leaky_relu(left[src] + right[dst], negative_slope=.2) @ self.attention
        alpha = incoming_softmax(scores, dst, len(node))
        message = torch.zeros_like(node).index_add_(0, dst, alpha[:, None] * left[src])
        return F.leaky_relu(message, negative_slope=.2)

class UnifiedEncoder(nn.Module):
    """Masked feature fusion followed by TxPert-style GAT-Hybrid if present.

    Shared external descriptors replace TxPert's transductive learned gene IDs.
    Each relation uses GATv2, then node-to-channel softmax fuses relations.
    """
    def __init__(self, dimensions, relations):
        super().__init__()
        self.modalities = tuple(dimensions)
        self.relations = tuple(relations)
        self.blocks = nn.ModuleDict({m: nn.Sequential(nn.Linear(d, 128), nn.GELU(),
                                  nn.LayerNorm(128), nn.Linear(128, 64))
                                  for m, d in dimensions.items()})
        self.fusion = nn.Sequential(nn.Linear(65 * len(dimensions), 128), nn.GELU(), nn.LayerNorm(128),
                                    nn.Linear(128, 128))
        if self.relations:
            self.messages = nn.ModuleDict({r: RelationGATv2(128) for r in self.relations})
            self.channel_projection = nn.Linear(128, 128, bias=False)
            self.channel_score = nn.Linear(256, 1, bias=False)
            self.graph_update = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 128))

    def forward(self, features, masks, adjacency):
        blocks = []
        for name in self.modalities:
            mask = masks[name][:, None].to(features[name].dtype)
            # Mask before AND after the block: missing values cannot affect a
            # representation, while explicit indicators distinguish real zeros.
            blocks.extend((self.blocks[name](features[name] * mask) * mask, mask))
        node = self.fusion(torch.cat(blocks, dim=1))
        if self.relations:
            projected_self = self.channel_projection(node)
            messages = torch.stack([self.channel_projection(self.messages[r](node, adjacency[r]))
                                    for r in self.relations], dim=1)
            paired = torch.cat((projected_self[:, None].expand_as(messages), messages), dim=2)
            scores = self.channel_score(F.leaky_relu(paired, negative_slope=.2)).squeeze(-1)
            channels = F.softmax(scores, dim=1)
            node = self.graph_update((channels[:, :, None] * messages).sum(1))
        return node

class UnifiedStudent(nn.Module):
    def __init__(self, dimensions, relations):
        super().__init__()
        # Student head is initialized first, identically across unified arms.
        self.student = DirectMILStudent(128)
        self.encoder = UnifiedEncoder(dimensions, relations)

    def forward(self, assets, rows):
        z = self.encoder(assets["features"], assets["masks"], assets["adjacency"])
        return self.student(z[rows]), z

def retrieval_logits(query, z, z_fit, keys, self_idx=None, auxiliary=True):
    logits = F.normalize(query, dim=1) @ keys.T / .20
    if auxiliary:
        logits = logits + 4. * (F.normalize(z, dim=1) @ F.normalize(z_fit, dim=1).T)
    if self_idx is not None:
        logits = logits.clone()
        logits[torch.arange(len(self_idx), device=logits.device), self_idx] = -torch.inf
    return logits
report = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "deterministic": torch.are_deterministic_algorithms_enabled(), "tests": {}}
for device_name in ("cpu", "cuda"):
    device = torch.device(device_name)
    torch.manual_seed(179)
    out = {}
    scores = torch.tensor([1001., 0., 1001., -1000., 1002., 3., 3.], dtype=torch.float64, device=device, requires_grad=True)
    dst = torch.tensor([1, 0, 1, 4, 1, 3, 3], device=device)
    actual = incoming_softmax(scores, dst, 6)
    reference = torch.zeros_like(scores)
    for node in range(6):
        mask = dst == node
        if mask.any():
            reference[mask] = F.softmax(scores[mask], 0)
    weights = torch.linspace(-1., 2., len(scores), dtype=scores.dtype, device=device)
    grad_a = torch.autograd.grad((actual * weights).sum(), scores, retain_graph=True)[0]
    grad_b = torch.autograd.grad((reference * weights).sum(), scores)[0]
    torch.testing.assert_close(actual, reference, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(grad_a, grad_b, atol=2e-12, rtol=2e-12)
    assert incoming_softmax(scores[:0], dst[:0], 6).numel() == 0
    out["segment_value_error"] = float((actual-reference).abs().max())
    out["segment_gradient_error"] = float((grad_a-grad_b).abs().max())

    edge_np = np.array([[0, 2, 2, 3], [1, 1, 4, 2]], np.int64)
    for bad in (np.array([[0, 0], [1, 1]]), np.array([[1], [1]])):
        try:
            normalized_adjacency(bad, 6, device)
        except ValueError:
            pass
        else:
            raise AssertionError("Duplicate edge/self loop ingestion accepted")
    edge = torch.tensor(edge_np, device=device)
    gat = RelationGATv2(4).to(device=device, dtype=torch.float64)
    node = torch.randn(6, 4, dtype=torch.float64, device=device, requires_grad=True)
    output = gat(node, edge)
    left, right = gat.source(node), gat.destination(node)
    rows = []
    for dest in range(6):
        senders = torch.cat((edge[0, edge[1] == dest], torch.tensor([dest], device=device)))
        score = F.leaky_relu(left[senders] + right[dest], .2) @ gat.attention
        rows.append(F.leaky_relu((F.softmax(score, 0)[:, None] * left[senders]).sum(0), .2))
    dense = torch.stack(rows)
    loss_weight = torch.randn_like(output)
    parameters = (node, *gat.parameters())
    grads_a = torch.autograd.grad((output * loss_weight).sum(), parameters, retain_graph=True)
    grads_b = torch.autograd.grad((dense * loss_weight).sum(), parameters)
    torch.testing.assert_close(output, dense, atol=2e-12, rtol=2e-12)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(a, b, atol=2e-11, rtol=2e-11)
    torch.testing.assert_close(output[5], F.leaky_relu(gat.source(node)[5], .2), atol=2e-12, rtol=2e-12)
    out["gat_value_error"] = float((output-dense).abs().max())
    out["gat_gradient_error"] = max(float((a-b).abs().max()) for a,b in zip(grads_a,grads_b))

    # Use the actual 128D student on a shared graph, then isolate the two
    # differentiable retrieval branches using autograd, not implementation mirrors.
    model = UnifiedStudent({"test": 3}, ("ppi", "grn")).to(device)
    assets = {"features": {"test": torch.randn(6, 3, device=device)},
              "masks": {"test": torch.tensor([1,1,1,1,0,1], dtype=torch.bool, device=device)},
              "adjacency": {"ppi": edge, "grn": edge.flip(0)}}
    rows = torch.tensor([0, 2], device=device)
    q, all_z = model(assets, rows)
    keys = F.normalize(torch.randn(4, 128, device=device), dim=1)
    own = torch.tensor([0, 2], device=device)
    logits = retrieval_logits(q, all_z[rows], all_z[:4], keys, own)
    assert torch.isneginf(logits[torch.arange(2, device=device), own]).all()
    assert (F.softmax(logits, 1)[torch.arange(2, device=device), own] == 0).all()
    loss_weight = torch.randn_like(logits)
    query_only = retrieval_logits(q, all_z[rows], all_z[:4], keys, auxiliary=False)
    query_gradient = torch.autograd.grad((query_only * loss_weight).sum(), all_z, retain_graph=True)[0]
    aux_only = 4 * F.normalize(all_z[rows], dim=1) @ F.normalize(all_z[:4], dim=1).T
    auxiliary_gradient = torch.autograd.grad((aux_only * loss_weight).sum(), all_z, retain_graph=True)[0]
    donor_gradient = torch.autograd.grad((4 * F.normalize(all_z[rows].detach(), dim=1) @ F.normalize(all_z[:4], dim=1).T * loss_weight).sum(), all_z, retain_graph=True)[0]
    assert query_gradient.norm() > 0 and auxiliary_gradient.norm() > 0 and donor_gradient.norm() > 0
    memory = torch.randn(4, 7, device=device)
    loss = F.mse_loss(F.softmax(logits, 1) @ memory, torch.randn(2,7,device=device)) + 1-F.cosine_similarity(q, keys[own]).mean()
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    for name in ("encoder.messages.ppi.source.weight", "encoder.messages.grn.source.weight", "encoder.channel_score.weight", "encoder.fusion.0.weight", "student.body.0.weight"):
        assert dict(model.named_parameters())[name].grad.norm() > 0, name
    out["shared_query_gradient_norm"] = float(query_gradient.norm())
    out["shared_auxiliary_gradient_norm"] = float(auxiliary_gradient.norm())
    out["shared_donor_gradient_norm"] = float(donor_gradient.norm())
    out["self_donation_excluded"] = True
    out["duplicate_and_self_edges_rejected"] = True
    report["tests"][device_name] = out
print("NUMERICAL_REVIEW", json.dumps(report, sort_keys=True), flush=True)
