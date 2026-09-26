"""Matched selector interventions; weighted pooling is NOT paper equation 13.

All trainable tensors, expression losses and structural encoding are inherited
unchanged. Noise has a separate generator so it cannot alter minibatch ordering
or dropout RNG. Only the two registered selector factors vary between arms.
"""

from __future__ import annotations

import torch

from tools.paper_reproduction.v1_fidelity.model import (
    AdaPertV1,
    ModelConfig,
    categorical_threshold,
)

ARMS = {
    "hard_gumbel": ("binary", True),
    "hard_deterministic": ("binary", False),
    "weighted_gumbel": ("weighted", True),
    "weighted_deterministic": ("weighted", False),
}


def pooling_weights(
    gates: torch.Tensor, probability: torch.Tensor, counts: torch.Tensor, mode: str
) -> torch.Tensor:
    """Keep the selected support and total mass; optionally retain relevance weights.

    Binary pooling is the existing straight-through hard sum. Weighted pooling
    normalizes probabilities within the SAME selected support to total mass k.
    Empty sets stay empty. Counts are nondifferentiable support sizes. The gate
    surrogate remains categorical; no new learnable tensor is introduced.
    """
    if mode == "binary":
        return gates
    if mode != "weighted":
        raise ValueError("Unknown pooling mode")
    selected = gates * probability
    mass = selected.sum(-1, keepdim=True)
    return counts.detach()[:, None] * selected / mass.clamp_min(1e-12)


def draw_gumbel(
    shape: tuple[int, ...], reference: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """Draw bounded uniforms using only the supplied selector RNG stream."""
    u = torch.rand(
        shape, dtype=reference.dtype, device=reference.device, generator=generator
    ).clamp(1e-7, 1 - 1e-7)
    return -torch.log(-torch.log(u))


class SelectorModel(AdaPertV1):
    """The unchanged v1 predictor with explicit sampling and pooling interventions."""

    semantics: torch.Tensor

    def __init__(
        self,
        edge: torch.Tensor,
        nodes: int,
        semantics: torch.Tensor,
        genes: int,
        config: ModelConfig,
        arm: str,
        seed: int,
    ) -> None:
        """Build the parent first to preserve initialization, then configure factors."""
        super().__init__(edge, nodes, semantics, genes, config)
        self.pooling, self.training_noise = ARMS[arm]
        self.arm = arm
        self.selector_rng = torch.Generator(device=semantics.device)
        self.selector_rng.manual_seed(seed + 100003)

    def scores(self, ids: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        """Return exactly the parent semantic-conditioned nonlinear node scores."""
        semantic = self.semantic_projection(self.semantics[ids])
        return self.score_output(
            torch.tanh(
                self.score_node(nodes)[None] + self.score_query(semantic)[:, None]
            )
        ).squeeze(-1)

    def components(
        self,
        ids: torch.Tensor,
        nodes: torch.Tensor,
        noise: torch.Tensor | None = None,
        force_noise: bool = False,
        pooling: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Expose scores, gates and context without changing normalization layers."""
        scores = self.scores(ids, nodes)
        stochastic = force_noise or (self.training and self.training_noise)
        if stochastic and noise is None:
            noise = draw_gumbel(scores.shape, scores, self.selector_rng)
        gates, counts, probability = categorical_threshold(
            scores, self.config.temperature, self.threshold, stochastic, noise
        )
        mode = self.pooling if pooling is None else pooling
        weights = pooling_weights(gates, probability, counts, mode)
        perturbed = ids != len(self.semantics) - 1
        context = (weights @ nodes) * perturbed[:, None]
        return {
            "scores": scores,
            "probability": probability,
            "gates": gates,
            "weights": weights,
            "context": context,
            "perturbed": perturbed,
            "selected_nodes": counts * perturbed,
        }

    def decode(self, control: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Use the existing decoder on basal state and context, with no bypass."""
        return self.decoder(torch.cat((self.basal(control), context), -1))

    def forward(
        self,
        control: torch.Tensor,
        perturbations: torch.Tensor,
        nodes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Training follows the declared noise factor; validation is deterministic."""
        nodes = self.node_states() if nodes is None else nodes
        if not isinstance(nodes, torch.Tensor):
            raise TypeError("Structural encoder must return a tensor")
        extra = self.components(perturbations, nodes)
        prediction = self.decode(control, extra["context"])
        return prediction, extra
