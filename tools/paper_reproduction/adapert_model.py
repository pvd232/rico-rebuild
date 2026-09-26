"""AdaPert equation reconstruction and the separate heterogeneous extension.

No teacher, donor-response memory, or fixed response basis is imposed. The hard
threshold's straight-through derivative is an explicit reconstruction assumption;
it is not an author-provided implementation of the unspecified gradient estimator.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def sparse_selection(scores: torch.Tensor, temperature: float, threshold: float,
                     stochastic: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Threshold categorical Gumbel probabilities; preserve binary sum-pool forward.

    The surrogate differentiates a smooth log-probability threshold. Empty sets
    remain empty, as in the written equation; no undocumented top-one fallback.
    """
    logits = scores
    if stochastic:
        uniform = torch.rand_like(logits).clamp_(1e-7, 1 - 1e-7)
        logits = logits - torch.log(-torch.log(uniform))
    log_probability = F.log_softmax(logits / temperature, dim=-1)
    hard = (log_probability > math.log(threshold)).to(scores.dtype)
    relaxed = torch.sigmoid((log_probability - math.log(threshold)) / 0.5)
    gates = hard + (relaxed - relaxed.detach()) if torch.is_grad_enabled() else hard
    return gates, hard.sum(-1)


class AdaptiveContext(nn.Module):
    """Learn basal state, sparse perturbation context and gene expression jointly."""

    def __init__(self, graph, semantics: torch.Tensor, expression_dim: int,
                 heterogeneous: bool = False, temperature: float = 1.0,
                 threshold: float | None = None, device: str = 'cuda') -> None:
        super().__init__()
        from gspp.models.pert_models.basic_gnn import GNN
        from gspp.models.basal_state_models.mlp import BasalMLP
        self.temperature = temperature
        self.node_count = next(iter(graph.graph_dict.values()))[-1]
        self.threshold = 1.0 / self.node_count if threshold is None else threshold
        self.register_buffer('semantics', semantics)
        # Appendix B.3 specifies four GATv2 skip-cat layers. Hidden dimensions,
        # dropout and basal architecture use the released TxPert GAT defaults.
        self.encoders = nn.ModuleDict()
        for name, edge in graph.graph_dict.items():
            if not heterogeneous and name != 'string':
                continue
            self.encoders[name] = GNN(graph=edge, out_dim=64, hidden_dim=128,
                num_layers=4, num_heads=2, concat=True, skip='skip_cat',
                dropout=0.2, add_self_loops=True, layer_type='gat_v2', device=device)
            self.register_buffer('edge_' + name, edge[0].long().to(device))
        self.channel_score = nn.Linear(64, 1, bias=False) if heterogeneous else None
        self.semantic_projection = nn.Linear(semantics.shape[1], 64, bias=False)
        self.score_node = nn.Linear(64, 64, bias=False)
        self.score_query = nn.Linear(64, 64, bias=False)
        self.score_output = nn.Linear(64, 1, bias=False)
        self.basal = BasalMLP(expression_dim, latent_dim=64, hidden_dim=512,
                              dropout=0.2, use_batch_norm=True)
        self.decoder = nn.Sequential(nn.Linear(192, 512), nn.BatchNorm1d(512),
            nn.LeakyReLU(), nn.Dropout(0.2), nn.Linear(512, expression_dim))
        self.response_projection = nn.Sequential(nn.Linear(expression_dim, 128),
                                                 nn.SiLU(), nn.Linear(128, 64))

    def node_states(self) -> torch.Tensor:
        """Encode the fixed graph; fusion keeps relation channels distinct until attention."""
        channels = [net(getattr(self, 'edge_' + name), None)
                    for name, net in self.encoders.items()]
        if self.channel_score is None:
            return channels[0]
        stacked = torch.stack(channels, 1)
        return (stacked * self.channel_score(stacked).softmax(1)).sum(1)

    def forward(self, control: torch.Tensor, perturbations: torch.Tensor,
                nodes: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
        """Predict cells; a zero semantic control row creates no perturbation context."""
        nodes = self.node_states() if nodes is None else nodes
        semantic = self.semantic_projection(self.semantics[perturbations])
        relevance = self.score_output(torch.tanh(
            self.score_node(nodes)[None] + self.score_query(semantic)[:, None])).squeeze(-1)
        gates, count = sparse_selection(relevance, self.temperature, self.threshold, self.training)
        is_perturbed = (perturbations != len(self.semantics) - 1).to(control.dtype)
        context = (gates @ nodes) * is_perturbed[:, None]
        count = count * is_perturbed
        basal, _, _ = self.basal(control)
        prediction = self.decoder(torch.cat((basal, context, semantic), -1))
        return prediction, {'context': context, 'selected_nodes': count,
                            'perturbed': is_perturbed}

    def loss(self, prediction: torch.Tensor, truth: torch.Tensor, control: torch.Tensor,
             deg: torch.Tensor, extra: dict, huber_delta: float) -> tuple[torch.Tensor, dict]:
        """Written reconstruction, non-DEG Huber sum, and signed-response alignment."""
        mse = F.mse_loss(prediction, truth)
        nondeg = (F.huber_loss(prediction - control, torch.zeros_like(prediction),
                  reduction='none', delta=huber_delta) * (~deg)).sum(-1).mean()
        target = self.response_projection((truth - control) * deg)
        valid = extra['perturbed'] * deg.any(-1)
        align = (2 * (1 - F.cosine_similarity(extra['context'], target, dim=-1))
                 * valid).sum() / valid.sum().clamp_min(1)
        total = mse + 0.01 * nondeg + 0.1 * align
        return total, {'reconstruction_MSE': mse, 'nonDEG_Huber_sum': nondeg,
                       'response_alignment': align,
                       'selected_nodes_mean': extra['selected_nodes'].mean(),
                       'empty_fraction': (extra['selected_nodes'] == 0).float().mean()}
