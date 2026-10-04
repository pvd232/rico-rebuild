"""Pinned TxPert operators with explicit RICO input/runtime adapters.

The author Exphormer classes are executed from checksum-verified source AST.
Their forward bodies are not rewritten. The scatter adapter preserves the
author's additive semantics using native torch; PyG supplies its local GATv2.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, Tuple, Union

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

TXPERT_COMMIT = '08d82eea86746b044cf7531f4ec8c5f60e1cb73f'
TXPERT_SHA = 'bbf96278e6d727abe29fc4a4d2c213ff41bad595269387ad4ff9f819952e9560'
MODALITIES = ('sequence', 'family', 'domain', 'localization', 'reactome')
WIDTH = 176


def native_scatter(src, index, dim=0, out=None, reduce='add'):
    assert dim == 0 and reduce == 'add' and out is not None
    return out.index_add_(0, index, src)


def author_classes(source):
    from torch_geometric.nn.conv import GATv2Conv
    from torch_geometric.utils import is_undirected
    source = Path(source)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == TXPERT_SHA
    tree = ast.parse(source.read_text(), filename=str(source))
    names = {'ExphormerModel', 'ExphormerLayer', 'generate_random_graph_with_hamiltonian_cycles'}
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    assert {node.name for node in nodes} == names
    namespace = dict(torch=torch, nn=nn, np=np, F=F, scatter=native_scatter,
                     GSPGraph=SimpleNamespace, GATv2Conv=GATv2Conv,
                     is_undirected=is_undirected, Union=Union, Literal=Literal, Tuple=Tuple)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['ExphormerModel']


class FeatureTable(nn.Module):
    """Replace the node-ID lookup with the one already-ingested feature trunk."""
    def forward(self, indices):
        return self.current[indices]


class FitBatchNorm(nn.BatchNorm1d):
    def __init__(self, original, fit_count):
        super().__init__(original.num_features, eps=original.eps, momentum=original.momentum,
                         affine=original.affine, track_running_stats=True)
        self.load_state_dict(original.state_dict())
        self.fit_count = fit_count

    def forward(self, values):
        if not self.training:
            return F.batch_norm(values, self.running_mean, self.running_var,
                                self.weight, self.bias, False, 0., self.eps)
        fit = values[:self.fit_count]
        mean, variance = fit.mean(0), fit.var(0, unbiased=False)
        with torch.no_grad():
            self.num_batches_tracked.add_(1)
            momentum = self.momentum if self.momentum is not None else 1. / float(self.num_batches_tracked)
            self.running_mean.lerp_(mean.detach(), momentum)
            self.running_var.lerp_(variance.detach() * len(fit) / (len(fit) - 1), momentum)
        return (values - mean) * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class NonGraphFusion(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.projectors = nn.ModuleDict({name: nn.Sequential(nn.LayerNorm(dims[name]),
            nn.Linear(dims[name], 128), nn.GELU(), nn.Linear(128, 128)) for name in MODALITIES})
        self.score = nn.Linear(128, 1)
        self.fusion = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))

    def forward(self, features, masks):
        available = torch.stack([masks[k] for k in MODALITIES], 1)
        tokens = torch.stack([self.projectors[k](features[k]) for k in MODALITIES], 1)
        score = self.score(F.gelu(tokens)).squeeze(-1).masked_fill(~available, -torch.inf)
        score = score.masked_fill(~available.any(1)[:, None], 0.)
        weights = torch.softmax(score, 1) * available
        mixed = (weights[:, :, None] * tokens).sum(1)
        return mixed + self.fusion(mixed)


class BiologicalIdentity(nn.Module):
    def __init__(self, dims, relations, mode, source, node_count=2057, fit_count=1427):
        super().__init__()
        assert mode in ('nongraph', 'graph')
        self.mode = mode
        self.nongraph = NonGraphFusion(dims)
        self.direct = nn.Linear(128, WIDTH)
        self.output_norm = nn.LayerNorm(WIDTH)
        self.reconstruction = nn.Linear(WIDTH, 210)
        if mode == 'graph':
            core_type = author_classes(source)
            graph = SimpleNamespace(graph_dict={name: (edge, torch.ones(edge.shape[1], device=edge.device), node_count)
                                               for name, edge in relations.items()})
            self.graph = core_type(graph=graph, layer_type='exphormer_w_mpnn', num_layers=4,
                hidden_dim=128, in_dim=128, out_dim=WIDTH, dropout=.1, num_heads=2,
                add_self_loops=True, expander_degree=3, add_reverse_edges=True,
                use_edge_weight=False, union_edge_type='multihot', edge_feat_map_type='linear', device='cuda')
            self.graph.pert_embeddings = FeatureTable()
            for layer in self.graph.layers:
                layer.norm1_attn = FitBatchNorm(layer.norm1_attn, fit_count)
                layer.norm2 = FitBatchNorm(layer.norm2, fit_count)
            self.gate = nn.Linear(2 * WIDTH, WIDTH)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        # This auxiliary head is used only for encoder fitting. Retrieval values
        # remain the unchanged observed FIT coefficients; no value head is deployed.

    def forward(self, features, masks):
        trunk = self.nongraph(features, masks)
        n = self.direct(trunk)
        if self.mode == 'graph':
            self.graph.pert_embeddings.current = trunk
            g = self.graph()
            gate = torch.sigmoid(self.gate(torch.cat((n, g), 1)))
            mixed = gate * n + (1 - gate) * g
        else:
            mixed = n
        identity = F.normalize(self.output_norm(mixed), dim=1) * math.sqrt(WIDTH)
        return identity, self.reconstruction(identity)


def parity_checks(source):
    """Check the author graph interface, feature gradients and FIT normalization."""
    core_type = author_classes(source)
    torch.manual_seed(811)
    edges = torch.tensor([[0, 1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7]])
    graph = SimpleNamespace(graph_dict={'ppi': (edges, torch.ones(7), 8),
                                        'regulation': (edges.flip(0), torch.ones(7), 8)})
    original = core_type(graph=graph, layer_type='exphormer_w_mpnn', num_layers=2,
        hidden_dim=8, in_dim=8, out_dim=8, dropout=0., num_heads=2, expander_degree=3,
        union_edge_type='multihot', edge_feat_map_type='linear', device='cpu').double().eval()
    original.edge_type_multihot = original.edge_type_multihot.double()
    adapted = copy.deepcopy(original)
    x = original.pert_embeddings.weight.detach().clone().requires_grad_()
    adapted.pert_embeddings = FeatureTable()
    adapted.pert_embeddings.current = x
    expected, actual = original(), adapted()
    torch.testing.assert_close(expected, actual, atol=0., rtol=0.)
    probe = torch.randn_like(actual)
    (expected * probe).sum().backward(); (actual * probe).sum().backward()
    torch.testing.assert_close(original.pert_embeddings.weight.grad, x.grad, atol=0., rtol=0.)
    original_params = dict(original.named_parameters())
    for name, value in adapted.named_parameters():
        torch.testing.assert_close(original_params[name].grad, value.grad, atol=0., rtol=0.)
    # Independently validate scatter against a dense incidence matrix.
    ix = torch.tensor([0, 1, 0, 2, 1, 0])
    src = torch.randn(6, 3, 2, dtype=torch.double, requires_grad=True)
    dense = F.one_hot(ix, 3).T.double()
    actual_sum = native_scatter(src, ix, out=torch.zeros(3, 3, 2, dtype=torch.double))
    expected_sum = torch.einsum('ne,ehd->nhd', dense, src)
    torch.testing.assert_close(actual_sum, expected_sum, atol=1e-12, rtol=1e-12)
    grad1 = torch.autograd.grad(actual_sum.square().sum(), src, retain_graph=True)[0]
    grad2 = torch.autograd.grad(expected_sum.square().sum(), src)[0]
    torch.testing.assert_close(grad1, grad2, atol=1e-12, rtol=1e-12)
    bn = FitBatchNorm(nn.BatchNorm1d(4), 8).double().train()
    alt = copy.deepcopy(bn)
    values = torch.randn(11, 4, dtype=torch.double)
    changed = values.clone(); changed[8:] += 10000.
    a, b = bn(values), alt(changed)
    torch.testing.assert_close(a[:8], b[:8], atol=0., rtol=0.)
    torch.testing.assert_close(bn.running_mean, alt.running_mean, atol=0., rtol=0.)
    torch.testing.assert_close(bn.running_var, alt.running_var, atol=0., rtol=0.)
    return {'author_commit': TXPERT_COMMIT, 'author_source_sha256': TXPERT_SHA,
        'author_forward_interface_max_error': float((expected - actual).abs().max().detach()),
        'author_parameter_and_input_gradient_parity': True, 'native_scatter_dense_oracle': True,
        'FIT_only_batch_statistics': True, 'local_GATv2_present': True, 'expander_degree': 3,
        'qualification': 'Author class bodies unchanged; native torch scatter dependency adapter. External feature-table and FIT-only BN adaptations are explicit.'}
