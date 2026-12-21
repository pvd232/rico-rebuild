"""Training equations and TUNE policy selection for the frozen asymmetric architecture."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.loss.hopfield.objective import LossWeights, loss_terms, weighted_loss
from rico.metrics.correlation import row_correlation

from .retrieval import REGIMES, TOPKS, calibrated_weights, views

if TYPE_CHECKING:
    from rico.stages.hopfield.config import (
        HopfieldCalibrationConfig,
        HopfieldTrainConfig,
    )


def similarity(model: HopfieldEncoder, family: Tensor, key: Tensor) -> Tensor:
    """Compare Family64 queries with response-only FIT donor embeddings."""
    query = model(views(family).detach().requires_grad_(True))
    donor = model(views(torch.zeros_like(key), key).detach().requires_grad_(True))
    return query @ donor.T


@torch.no_grad()
def select_policy(
    sim: Tensor,
    values: Tensor,
    shift: Tensor,
    target: Tensor,
    epoch: int,
    *,
    counts: tuple[int, ...] = TOPKS,
    scores: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], Tensor]:
    """Select retrieval settings by mean TUNE row correlation."""
    best: dict[str, Any] = {"tune_PD": -float("inf")}
    prediction = None
    best_score = -float("inf")
    for k in counts:
        for regime in REGIMES:
            policy = dict(epoch=epoch, topk=k, regime=regime[0])
            candidate = calibrated_weights(sim, policy) @ values + shift
            score = float(row_correlation(candidate, target).mean())
            if scores is not None:
                scores.append(dict(policy, tune_PD=score))
            if score > best_score:
                best_score = score
                best, prediction = dict(policy, tune_PD=score), candidate
    if prediction is None:
        raise ValueError("No finite TUNE policy selected")
    return best, prediction


def calibrate_loss(
    data: dict[str, Any],
    key: Tensor,
    reference: Tensor,
    settings: HopfieldCalibrationConfig | HopfieldTrainConfig,
) -> tuple[LossWeights, dict[str, float]]:
    """Scale the FIT response-MSE gradient norm to one tenth of the KL norm."""
    configure_reproducible_torch(123457, key.device, fast_cuda=False)
    model = HopfieldEncoder(192, settings.hidden_dim, settings.latent_dim).to(
        key.device
    )
    sim = similarity(model, data["family_fit"], key)
    terms = loss_terms(
        sim,
        reference,
        data["values"],
        data["matched_fit"],
        settings.training_temperature,
    )
    norms: dict[str, float] = {}
    for name in ("donor_kl", "matched_gene_mse"):
        derivatives = torch.autograd.grad(
            terms[name], tuple(model.parameters()), retain_graph=True
        )
        norms[name] = float(torch.cat([v.flatten() for v in derivatives]).norm())
        if not 0 < norms[name] < float("inf"):
            raise ValueError("Invalid FIT gradient norm")
    weights = LossWeights(
        donor_kl=1.0,
        matched_gene_mse=0.1 * norms["donor_kl"] / norms["matched_gene_mse"],
    )
    return weights, norms


def fit_encoder(
    data: dict[str, Any],
    key: Tensor,
    reference: Tensor,
    weights: LossWeights,
    queries: dict[str, Any],
    tune_truth: Tensor,
    config: HopfieldTrainConfig,
    *,
    measure_loss: Callable[
        [Tensor, Tensor, Tensor, Tensor, float, LossWeights, int], None
    ]
    | None = None,
    measure_selection: Callable[[Tensor, Tensor, int], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], Tensor, list[dict[str, Any]]]:
    """Optimize FIT losses and retain the checkpoint with the highest TUNE score."""
    configure_reproducible_torch(config.seed, key.device, fast_cuda=False)
    model = HopfieldEncoder(192, config.hidden_dim, config.latent_dim).to(key.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        fused=key.is_cuda,
    )
    best: dict[str, Any] = {"tune_PD": -float("inf")}
    best_state: dict[str, Tensor] | None = None
    selected_prediction: Tensor | None = None
    history: list[dict[str, Any]] = []
    # Epoch e observes the model after exactly e updates, preserving the original schedule.
    for epoch in range(config.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        sim = similarity(model, data["family_fit"], key)
        terms = loss_terms(
            sim,
            reference,
            data["values"],
            data["matched_fit"],
            config.training_temperature,
        )
        loss = weighted_loss(terms, weights)
        if measure_loss is not None:
            measure_loss(
                sim.detach(),
                reference,
                data["values"],
                data["matched_fit"],
                config.training_temperature,
                weights,
                epoch,
            )
        if epoch == 1 or (epoch > 0 and epoch % 10 == 0):
            with torch.no_grad():
                tune_sim = similarity(model, queries["family_tune"], key)
                scores: list[dict[str, Any]] = []
                candidate, prediction = select_policy(
                    tune_sim,
                    data["values"],
                    queries["shift_tune"],
                    tune_truth,
                    epoch,
                    counts=(10, 25, 50, 100)
                    if config.donor_grid == "restricted"
                    else TOPKS,
                    scores=scores,
                )
            if measure_selection is not None:
                measure_selection(prediction, tune_truth, epoch)
            history.append(dict(candidate, grid=scores))
            print("HOPFIELD_TUNE", epoch, candidate["tune_PD"], flush=True)
            if candidate["tune_PD"] > best["tune_PD"]:
                best = candidate
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                selected_prediction = prediction.detach().cpu().clone()
        if epoch < config.epochs:
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not bool(torch.isfinite(norm)) or not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite Hopfield update")
            optimizer.step()
    if best_state is None or selected_prediction is None:
        raise ValueError("No TUNE checkpoint selected")
    checkpoint = dict(
        state_dict=best_state,
        policy=best,
        seed=config.seed,
        hidden_dim=config.hidden_dim,
        latent_dim=config.latent_dim,
        loss_weights=weights.model_dump(),
    )
    terminal: dict[str, Any] = dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        completed_epoch=config.epochs,
    )
    return checkpoint, terminal, selected_prediction, history
