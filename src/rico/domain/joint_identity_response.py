"""Prior-only identity and response-memory propagation have separate contracts.

The graph acts on predicted Response64, not on perturbation identity. An episode
passes only its support responses into all seeds, before any graph propagation.
Top-k membership is discrete; gradients flow through selected cosine scores and
softmax weights. No straight-through or differentiable subset claim is made.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

SOURCES = ('gene_family', 'ppi_spectral', 'grn_ppr_src', 'corum')


class ResidualPriorIdentity(nn.Module):
    """Emit prior-only, standardized Family64 + zero-initialized residual."""

    def __init__(self, widths: dict[str, int], dimension: int = 64) -> None:
        super().__init__()
        self.sources = nn.ModuleDict({s: nn.Sequential(
            nn.Linear(widths[s], 64), nn.GELU(), nn.LayerNorm(64),
            nn.Linear(64, 32), nn.GELU(),
        ) for s in SOURCES})
        self.fusion = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.LayerNorm(128))
        self.output = nn.Linear(128, dimension)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, views: dict[str, torch.Tensor], ridge: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.sources[s](views[s]) for s in SOURCES], dim=1)
        return ridge + self.output(self.fusion(h))


def knn_response_seed(
    identity: torch.Tensor,
    fit_response: torch.Tensor,
    support: torch.Tensor,
    *,
    k: int = 16,
    temperature: float = 0.18,
) -> torch.Tensor:
    """All queries retrieve exclusively from the explicitly supplied support.

    FIT rows occupy identity[:len(fit_response)]. Other rows are prior-only
    TUNE/HOLD proxy identities. The caller must clamp observed support rows.
    """
    if identity.ndim != 2 or fit_response.ndim != 2:
        raise ValueError('identity and response must be matrices')
    if support.ndim != 1 or support.dtype != torch.long or support.numel() == 0:
        raise ValueError('support must be a nonempty int64 vector')
    if k < 1 or temperature <= 0:
        raise ValueError('invalid retrieval configuration')
    normalized = F.normalize(identity, dim=1, eps=1e-8)
    similarity = normalized @ normalized[support].T
    selected = torch.topk(similarity, k=min(k, support.numel()), dim=1)
    weights = F.softmax(selected.values / temperature, dim=1)
    # Index only SUPPORT responses: held-out episode labels cannot enter a seed.
    selected_response = fit_response[support][selected.indices]
    return torch.sum(weights[..., None] * selected_response, dim=1)


class SpectralResponseRefiner(nn.Module):
    """Historical two-step residual operator on a frozen PPI-spectral kNN graph."""

    def __init__(self, dimension: int = 64, alpha: float = 0.38) -> None:
        super().__init__()
        if not 0 < alpha < 1:
            raise ValueError('alpha must be strictly between zero and one')
        self.message = nn.Linear(dimension, dimension, bias=False)
        nn.init.eye_(self.message.weight)
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(alpha / (1 - alpha))))

    def forward(
        self, seed: torch.Tensor, known: torch.Tensor,
        neighbors: torch.Tensor, weights: torch.Tensor, *, steps: int = 2,
    ) -> torch.Tensor:
        if steps < 1:
            raise ValueError('steps must be positive')
        state = seed
        alpha = torch.sigmoid(self.alpha_logit)
        for _ in range(steps):
            message = torch.sum(weights[..., None] * state[neighbors], dim=1)
            state = torch.where(
                known[:, None], seed,
                seed + alpha * self.message(message - seed),
            )
        return state


def response_episode(
    identity: torch.Tensor, fit_response: torch.Tensor, support: torch.Tensor,
    node_rows: torch.Tensor, neighbors: torch.Tensor, weights: torch.Tensor,
    refiner: SpectralResponseRefiner | None, *, steps: int = 2,
) -> torch.Tensor:
    """Recompute every seed from support; scatter, clamp, then propagate.

    Non-target graph context rows start at zero, matching the historical operator.
    Split order is FIT, TUNE, HOLD proxy; only FIT support has observed responses.
    """
    inferred = knn_response_seed(identity, fit_response, support)
    seed = inferred.new_zeros((neighbors.shape[0], fit_response.shape[1]))
    seed = seed.index_copy(0, node_rows, inferred)
    support_nodes = node_rows[support]
    seed = seed.index_copy(0, support_nodes, fit_response[support])
    known = torch.zeros(neighbors.shape[0], dtype=torch.bool, device=seed.device)
    known[support_nodes] = True
    if refiner is None:
        return seed[node_rows]
    return refiner(seed, known, neighbors, weights, steps=steps)[node_rows]


def unit_checks(device: torch.device) -> dict[str, bool]:
    """Poison-label, gradient, clamping, exact ridge initialization and parity tests."""
    torch.manual_seed(713)
    identity = torch.randn(9, 64, device=device)
    response = torch.randn(6, 64, device=device, requires_grad=True)
    support = torch.tensor([0, 2, 4, 5], device=device)
    hidden = torch.tensor([1, 3], device=device)
    rows = torch.arange(9, device=device)
    neighbors = torch.stack([(rows + 1) % 9, (rows + 2) % 9], dim=1)
    weights = torch.full((9, 2), 0.5, device=device)
    refiner = SpectralResponseRefiner().to(device)
    predicted = response_episode(identity, response, support, rows, neighbors, weights, refiner)
    poisoned = response.detach().clone()
    poisoned[hidden] += 10000
    repeated = response_episode(identity, poisoned, support, rows, neighbors, weights, refiner)
    torch.testing.assert_close(predicted, repeated, rtol=0, atol=0)
    gradient = torch.autograd.grad(predicted[hidden].square().sum(), response)[0]
    assert torch.count_nonzero(gradient[hidden]).item() == 0
    torch.testing.assert_close(predicted[support], response[support], rtol=0, atol=0)
    widths = dict.fromkeys(SOURCES, 5)
    views = {s: torch.randn(9, 5, device=device) for s in SOURCES}
    encoder = ResidualPriorIdentity(widths).to(device)
    torch.testing.assert_close(encoder(views, identity), identity, rtol=0, atol=0)
    seed = torch.randn(9, 64, device=device)
    known = torch.zeros(9, dtype=torch.bool, device=device)
    actual = refiner(seed, known, neighbors, weights, steps=1)
    expected = seed + 0.38 * ((weights[..., None] * seed[neighbors]).sum(1) - seed)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    identity2 = identity.clone().requires_grad_(True)
    estimate = response_episode(identity2, response.detach(), support, rows, neighbors, weights, refiner)
    ig = torch.autograd.grad(estimate[hidden].square().sum(), identity2)[0]
    assert torch.isfinite(ig).all() and ig.abs().sum() > 0
    return dict(masked_label_poison_invariant=True, masked_response_gradient_zero=True,
                support_exactly_clamped=True, ridge_initialization_exact=True,
                historical_fixed_update_parity=True, identity_retrieval_gradient=True)
