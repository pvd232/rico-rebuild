"""Full-graph, raw-semantic, attention-weighted AdaPert source interpretation.

Weighted pooling and GenePertESM come from the author's rebuttal caption; raw
semantic decoder input is additionally visible in the author-associated public
TxPert fork. Global versus rooted candidate normalization remains unresolved and
is labelled, not silently called recovered author behavior.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from tools.paper_reproduction.selector_experiment.model import (
    SelectorModel,
    draw_gumbel,
)
from tools.paper_reproduction.v1_fidelity.model import ModelConfig


class SemanticNodeEmbedding(nn.Module):
    """Add the continuously projected Model3 channel to learned node identities."""

    def __init__(self, learned: nn.Embedding, semantic: torch.Tensor):
        """Retain learned parameters and add a finite, zero-missing semantic channel."""
        super().__init__()
        if (
            semantic.ndim != 2
            or len(semantic) != learned.num_embeddings
            or not torch.isfinite(semantic).all()
        ):
            raise ValueError("Invalid node semantic tensor")
        self.learned = learned
        self.register_buffer("semantic", semantic)
        self.register_buffer("available", semantic.norm(dim=1) > 0)
        self.projection = nn.Linear(
            semantic.shape[1], learned.embedding_dim, bias=False, device=semantic.device
        )

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """Missing semantic vectors contribute exactly zero, not a fabricated fallback."""
        projected = self.projection(self.semantic[indices])
        return self.learned(indices) + projected * self.available[indices, None]


class RebuttalModel(SelectorModel):
    """Predict from basal state, weighted selected context, and raw Model3 text features."""

    def __init__(self, data: dict, scope: str, device: str = "cuda"):
        """Use the author GAT with live semantic injection on the specified device."""
        if scope not in ("global", "rooted"):
            raise ValueError("Unknown candidate scope")
        n = data["metadata"]["graph_nodes"]
        config = ModelConfig(
            encoder="v2_gat_control",
            reconstruction_reduction="mean_genes_mean_cells",
            temperature=1.0,
            threshold_multiple=0.1 * n,
        )
        super().__init__(
            data["edge"].to(device),
            n,
            data["semantics"].to(device),
            len(data["metadata"]["genes"]),
            config,
            "hard_gumbel",
            1,
        )
        self.structural.pert_embeddings = SemanticNodeEmbedding(
            self.structural.pert_embeddings, data["node_semantics"].to(device)
        )
        self.to(device)
        self.scope = scope
        self.register_buffer("candidates", data["candidates"].to(device))
        self.register_buffer("candidate_mask", data["candidate_mask"].to(device))
        # Use the uncompressed semantic vector as in the author's p_emb decoder path.
        self.decoder[0] = nn.Linear(
            2 * config.latent_dim + data["semantics"].shape[1],
            config.hidden_dim,
            device=device,
        )

    def components(self, ids, nodes, noise=None, force_noise=False, pooling=None):
        """Select globally or within a documented rooted alternative; retain probability mass."""
        del pooling
        raw = self.semantics[ids]
        query = self.score_query(self.semantic_projection(raw))
        projected = self.score_node(nodes)
        if self.scope == "rooted":
            indices = self.candidates[ids]
            mask = self.candidate_mask[ids]
            scores = self.score_output(
                torch.tanh(projected[indices] + query[:, None])
            ).squeeze(-1)
            # A numerical dummy prevents an all-minus-infinity softmax; it never contributes a node.
            safe = mask.clone()
            safe[~safe.any(-1), 0] = True
            scores = scores.masked_fill(~safe, -float("inf"))
        else:
            scores = self.score_output(
                torch.tanh(projected[None] + query[:, None])
            ).squeeze(-1)
            indices = None
            mask = None
        stochastic = force_noise or (self.training and self.training_noise)
        if stochastic:
            if noise is None:
                noise = draw_gumbel((len(ids), len(nodes)), nodes, self.selector_rng)
            if indices is not None:
                noise = noise.expand(len(ids), -1).gather(1, indices)
            scores = scores + noise
        probability = F.softmax(scores / self.config.temperature, dim=-1)
        hard = (probability > self.threshold).to(probability.dtype)
        gates = hard + (probability - probability.detach())
        weights = gates * probability
        if mask is not None:
            hard = hard * mask
            weights = weights * mask
            context = (weights[:, :, None] * nodes[indices]).sum(1)
        else:
            context = weights @ nodes
        perturbed = ids != len(self.semantics) - 1
        context = context * perturbed[:, None]
        count = hard.sum(-1) * perturbed
        return {
            "context": torch.cat((context, raw), dim=-1),
            "alignment_context": context,
            "selected_nodes": count,
            "perturbed": perturbed,
            "probability": probability,
            "pool_mass": weights.sum(-1) * perturbed,
        }

    def loss(self, prediction, truth, control, deg, extra, huber_delta):
        """Keep cell reconstruction and published auxiliary forms, exposing undefined empty alignment."""
        mse = F.mse_loss(prediction, truth)
        non = (
            (
                F.huber_loss(
                    prediction - control,
                    torch.zeros_like(prediction),
                    delta=huber_delta,
                    reduction="none",
                )
                * (~deg)
            )
            .sum(-1)
            .mean()
        )
        target = self.response_projection((truth - control) * deg)
        context = extra["alignment_context"]
        valid = extra["perturbed"] & deg.any(-1) & (extra["selected_nodes"] > 0)
        distance = (
            (F.normalize(context, dim=-1) - F.normalize(target, dim=-1))
            .square()
            .sum(-1)
        )
        align = (distance * valid).sum() / valid.sum().clamp_min(1)
        total = mse + self.config.lambda_non * non + self.config.lambda_align * align
        return total, {
            "reconstruction_MSE": mse,
            "nonDEG_Huber_sum": non,
            "response_alignment": align,
            "selected_nodes": extra["selected_nodes"].float().mean(),
            "empty_perturbed_fraction": (
                (extra["selected_nodes"] == 0) * extra["perturbed"]
            ).sum()
            / extra["perturbed"].sum().clamp_min(1),
            "attention_pool_mass": extra["pool_mass"].mean(),
        }
