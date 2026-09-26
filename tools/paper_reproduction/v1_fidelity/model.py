"""Implement the attached AdaPert v1 equations, with unresolved choices explicit.

Source: arXiv:2602.18885v1, equations 3, 5–21. No teacher, donor memory,
response basis, semantic decoder bypass, attention or skip concatenation is
silently added to the equation-6 encoder. The threshold derivative and numerical
zero-vector convention are reconstruction choices, not recovered author code.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    """Persist architectural and loss choices separately from source assertions."""
    latent_dim: int = 64
    graph_layers: int = 4
    hidden_dim: int = 512
    dropout: float = 0.2
    temperature: float = 1.0
    threshold_multiple: float = 1.0
    lambda_non: float = 0.01
    lambda_align: float = 0.1
    encoder: str = 'equation6_mean'
    reconstruction_reduction: str = 'sum_genes_mean_cells'

    def as_dict(self) -> dict:
        """Return the complete configuration for checkpoints and resume guards."""
        return asdict(self)


def categorical_threshold(scores: torch.Tensor, temperature: float,
                          threshold: float, stochastic: bool,
                          noise: torch.Tensor | None = None):
    """Equations 11–13 forward; use categorical probabilities as an explicit STE.

    A binary threshold has no useful ordinary derivative. The paper does not
    specify its backward implementation. This choice differentiates equation 12
    rather than introducing the previous unreported sigmoid-of-log-probability.
    Empty sets are returned unchanged; no top-k fallback or count normalization.
    """
    if temperature <= 0 or not 0 < threshold < 1:
        raise ValueError('Positive temperature and a threshold in (0, 1) required')
    logits = F.log_softmax(scores, dim=-1)
    if stochastic:
        if noise is None:
            u = torch.rand_like(logits).clamp(1e-7, 1 - 1e-7)
            noise = -torch.log(-torch.log(u))
        logits = logits + noise
    probability = F.softmax(logits / temperature, dim=-1)
    hard = (probability > threshold).to(scores.dtype)
    gates = hard + (probability - probability.detach())
    return gates, hard.sum(-1), probability


def normalized_square_distance(left: torch.Tensor, right: torch.Tensor):
    """Equation 20, not 2(1−cos), with zero vectors mapped to zero explicitly.

    The equality with 2(1−cos) applies only to two nonzero vectors. The written
    paper does not define division by zero; F.normalize's zero extension is
    documented and its occurrence is measured rather than called author behavior.
    """
    return (F.normalize(left, dim=-1) - F.normalize(right, dim=-1)).square().sum(-1)


class Equation6Encoder(nn.Module):
    """Literal shared linear neighbor averaging from one-hot node identities."""

    def __init__(self, edge_index: torch.Tensor, nodes: int, width: int, layers: int):
        super().__init__()
        if layers < 1 or edge_index.shape[0] != 2:
            raise ValueError('Invalid graph or layer count')
        edges = torch.unique(edge_index.long(), dim=1)
        if edges.numel() and (edges.min() < 0 or edges.max() >= nodes):
            raise ValueError('Out-of-range graph node')
        source, destination = edges
        degree = torch.bincount(destination, minlength=nodes).clamp_min(1)
        values = 1.0 / degree[destination].float()
        operator = torch.sparse_coo_tensor(torch.stack((destination, source)),
                                           values, (nodes, nodes), check_invariants=True).coalesce()
        self.register_buffer('operator', operator)
        # This table is W^(0).T; it avoids materializing the N×N identity input.
        self.first_projection = nn.Embedding(nodes, width)
        nn.init.uniform_(self.first_projection.weight, -1 / math.sqrt(nodes), 1 / math.sqrt(nodes))
        self.layers = nn.ModuleList(nn.Linear(width, width, bias=False)
                                    for _ in range(layers - 1))

    def forward(self):
        """Apply exactly A_mean @ H @ W.T, with no extra nonlinearities or loops."""
        h = torch.sparse.mm(self.operator, self.first_projection.weight)
        for layer in self.layers:
            h = layer(torch.sparse.mm(self.operator, h))
        return h


class AdaPertV1(nn.Module):
    """Predict expression from basal state and a semantic-conditioned sparse context."""

    def __init__(self, edge_index: torch.Tensor, nodes: int, semantics: torch.Tensor,
                 genes: int, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        self.node_count = nodes
        self.threshold = config.threshold_multiple / nodes
        self.register_buffer('semantics', semantics)
        d = config.latent_dim
        if config.encoder == 'equation6_mean':
            self.structural = Equation6Encoder(edge_index, nodes, d, config.graph_layers)
        elif config.encoder == 'v2_gat_control':
            # Separately named cross-version control; not a v1 equation-6 claim.
            from gspp.models.pert_models.basic_gnn import GNN
            self.structural = GNN(graph=(edge_index, None, nodes), out_dim=d,
                hidden_dim=128, num_layers=4, num_heads=2, concat=True,
                skip='skip_cat', dropout=.2, add_self_loops=True,
                layer_type='gat_v2', device=str(semantics.device))
            self.register_buffer('edge_index', edge_index)
        else:
            raise ValueError('Unknown source interpretation')
        self.semantic_projection = nn.Linear(semantics.shape[1], d, bias=False)
        self.score_node = nn.Linear(d, d, bias=False)
        self.score_query = nn.Linear(d, d, bias=False)
        self.score_output = nn.Linear(d, 1, bias=False)
        self.basal = nn.Sequential(nn.Linear(genes, config.hidden_dim),
            nn.BatchNorm1d(config.hidden_dim), nn.LeakyReLU(),
            nn.Dropout(config.dropout), nn.Linear(config.hidden_dim, d))
        self.decoder = nn.Sequential(nn.Linear(2*d, config.hidden_dim),
            nn.BatchNorm1d(config.hidden_dim), nn.LeakyReLU(),
            nn.Dropout(config.dropout), nn.Linear(config.hidden_dim, genes))
        self.response_projection = nn.Sequential(nn.Linear(genes, 128),
                                                 nn.SiLU(), nn.Linear(128, d))

    def node_states(self):
        """Produce structural vectors without using perturbation responses."""
        if self.config.encoder == 'v2_gat_control':
            return self.structural(self.edge_index, None)
        return self.structural()

    def forward(self, control, perturbations, nodes=None):
        """Equations 9–13 and 3; semantics affect selection, not a decoder bypass."""
        nodes = self.node_states() if nodes is None else nodes
        semantic = self.semantic_projection(self.semantics[perturbations])
        scores = self.score_output(torch.tanh(self.score_node(nodes)[None]
                     + self.score_query(semantic)[:, None])).squeeze(-1)
        gates, count, probability = categorical_threshold(scores, self.config.temperature,
                                                           self.threshold, self.training)
        perturbed = perturbations != len(self.semantics)-1
        context = (gates @ nodes) * perturbed[:, None]
        prediction = self.decoder(torch.cat((self.basal(control), context), dim=-1))
        return prediction, {'context': context, 'perturbed': perturbed,
            'selected_nodes': count * perturbed,
            'probability_entropy': -(probability * probability.clamp_min(1e-30).log()).sum(-1)}

    def loss(self, prediction, truth, control, deg, extra, huber_delta):
        """Equations 15–21: gene sums for reconstruction and non-DEG suppression."""
        reconstruction = (prediction-truth).square().sum(-1).mean()
        if self.config.reconstruction_reduction == 'mean_genes_mean_cells':
            reconstruction = reconstruction / truth.shape[1]
        elif self.config.reconstruction_reduction != 'sum_genes_mean_cells':
            raise ValueError('Unknown reconstruction reduction')
        nondeg = (F.huber_loss(prediction-control, torch.zeros_like(prediction),
                  delta=huber_delta, reduction='none') * (~deg)).sum(-1).mean()
        target = self.response_projection((truth-control)*deg)
        valid = extra['perturbed'] & deg.any(-1)
        align = (normalized_square_distance(extra['context'], target)*valid).sum() / valid.sum().clamp_min(1)
        total = reconstruction + self.config.lambda_non*nondeg + self.config.lambda_align*align
        return total, {'reconstruction': reconstruction,
            'reconstruction_per_gene_MSE': (prediction-truth).square().mean(),
            'nonDEG_Huber_sum': nondeg, 'response_alignment': align,
            'selected_nodes_mean': extra['selected_nodes'].float().mean(),
            'empty_perturbed_fraction': ((extra['selected_nodes']==0)*extra['perturbed']).sum()/extra['perturbed'].sum().clamp_min(1)}
