"""Train the Hopfield encoder on FIT perturbations and select retrieval settings on TUNE."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.loss.hopfield.objective import LossWeights, loss_terms, weighted_loss
from rico.metrics.pearson import pearson_delta_torch
from rico.metrics.training import LogScalar

from .retrieval import (
    REGIMES,
    RESTRICTED_TOPKS,
    TOPKS,
    EncoderLayout,
    calibrated_weights,
)

if TYPE_CHECKING:
    from rico.stages.hopfield.config import (
        HopfieldCalibrationConfig,
        HopfieldTrainConfig,
    )


def similarity(model: HopfieldEncoder, family: Tensor, key: Tensor) -> Tensor:
    """Score each query perturbation against every training perturbation.

    The shared encoder maps annotation-derived features in ``family`` and response
    coordinates in ``key`` to unit vectors. Entry (i, j) is the cosine similarity
    between the query for perturbation i and the response key for training
    perturbation j. Each column corresponds to the same FIT row in ``values``
    when the model retrieves expression profiles.
    """
    layout = EncoderLayout(family.shape[1], key.shape[1])
    query = model(layout.query(family).detach().requires_grad_(True))
    donor = model(layout.response(key).detach().requires_grad_(True))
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
    regimes: dict[str, dict[str, float]] | None = None,
    scores: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], Tensor]:
    """Choose how many training responses to combine and how to weight them.

    Each row of ``sim`` scores one validation perturbation (TUNE) against
    the training perturbations (FIT). Column j indexes row j of ``values``,
    the measured change in gene expression for FIT perturbation j.

    For each k, select up to k FIT perturbations with the highest scores.
    The temperature rule controls how strongly the softmax favors the
    closest matches. Use those weights to average the selected expression
    profiles, then add the gene expression adjustment in ``shift``.

    Compare each prediction with the corresponding row of ``target`` across
    genes. Return the settings and predictions with the highest mean Pearson
    correlation at this epoch. The first combination wins an exact tie.
    If supplied, ``scores`` collects every combination and its TUNE score.
    """
    best: dict[str, Any] = {"tune_PD": -float("inf")}
    prediction = None

    if target.ndim != 2 or min(target.shape) == 0:
        raise ValueError("TUNE requires nonempty perturbation and gene axes")

    # Reuse one float64 target for every retrieval setting at this epoch.
    tune_target = target.detach().to(device=values.device, dtype=torch.float64)

    policies = REGIMES if regimes is None else regimes
    for k in counts:
        for regime, rule in policies.items():
            policy = dict(
                epoch=epoch,
                topk=k,
                regime=regime,
                temperature=rule.copy(),
            )

            # Retrieval remains in the model's native dtype.
            # Each row is a weighted combination of FIT responses.
            candidate = calibrated_weights(sim, policy) @ values + shift

            score = pearson_delta_torch(candidate, tune_target)

            # Keep each TUNE score so the choice can be reconstructed.
            if scores is not None:
                scores.append(dict(policy, tune_PD=score))

            if score > best["tune_PD"]:
                best = dict(policy, tune_PD=score)
                prediction = candidate

    if prediction is None:
        raise ValueError("No finite TUNE policy selected")

    return best, prediction


def calibrate_loss(
    data: dict[str, Any],
    key: Tensor,
    reference: Tensor,
    settings: HopfieldCalibrationConfig | HopfieldTrainConfig,
) -> tuple[LossWeights, dict[str, float]]:
    """Scale the FIT response-MSE gradient relative to KL at a fixed initialization."""
    layout = EncoderLayout.from_fit(data["family_fit"], key)
    configure_reproducible_torch(settings.calibration_seed, key.device, fast_cuda=False)
    model = HopfieldEncoder(
        layout.input_width, settings.hidden_dim, settings.latent_dim
    ).to(key.device)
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
    return LossWeights.from_norms(norms, settings.mse_gradient_ratio), norms


def fit_encoder(
    data: dict[str, Any],
    key: Tensor,
    reference: Tensor,
    weights: LossWeights,
    queries: dict[str, Any],
    tune_truth: Tensor,
    config: HopfieldTrainConfig,
    *,
    log_loss: LogScalar | None = None,
    log_selection: LogScalar | None = None,
) -> tuple[dict[str, Any], dict[str, Any], Tensor, list[dict[str, Any]]]:
    """Train on FIT perturbations and retain the epoch with the highest TUNE score.

    At each evaluation epoch, ``select_policy`` compares retrieval settings on
    the same validation perturbations. Save the encoder weights and settings
    together when their mean Pearson correlation improves. Return the selected
    checkpoint, the final optimizer and model state, the selected predictions
    and the scores for every setting tried.
    """
    layout = EncoderLayout.from_fit(data["family_fit"], key)
    if queries["family_tune"].shape[1] != layout.family_width:
        raise ValueError("TUNE and FIT Family widths differ")
    counts = config.candidate_counts or (
        RESTRICTED_TOPKS if config.donor_grid == "restricted" else TOPKS
    )
    regimes = dict(config.temperature_rules) if config.temperature_rules else REGIMES
    configure_reproducible_torch(config.seed, key.device, fast_cuda=False)
    model = HopfieldEncoder(
        layout.input_width, config.hidden_dim, config.latent_dim
    ).to(key.device)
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
        if log_loss is not None:
            log_loss(loss.detach(), epoch=epoch, step=epoch)
        if epoch == 1 or (epoch > 0 and epoch % config.tune_interval == 0):
            with torch.no_grad():
                tune_sim = similarity(model, queries["family_tune"], key)
                scores: list[dict[str, Any]] = []
                candidate, prediction = select_policy(
                    tune_sim,
                    data["values"],
                    queries["shift_tune"],
                    tune_truth,
                    epoch,
                    counts=counts,
                    regimes=regimes,
                    scores=scores,
                )
            if log_selection is not None:
                log_selection(candidate["tune_PD"], epoch=epoch, step=epoch)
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
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.gradient_clip
            )
            if not bool(torch.isfinite(norm)) or not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite Hopfield update")
            optimizer.step()
    if best_state is None or selected_prediction is None:
        raise ValueError("No TUNE checkpoint selected")
    checkpoint = dict(
        state_dict=best_state,
        layout=asdict(layout),
        policy=best,
        search=dict(
            counts=counts,
            temperatures=[
                dict(regime=name, temperature=rule.copy())
                for name, rule in regimes.items()
            ],
            first_epoch=1,
            interval=config.tune_interval,
        ),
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
